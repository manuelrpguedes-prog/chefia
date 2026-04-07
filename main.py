import asyncio
import base64
import io
import os
import time
from typing import List, Literal

import anthropic
import uvicorn
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Modelos Pydantic para structured output do Claude
# ---------------------------------------------------------------------------

class IngredienteIdentificado(BaseModel):
    nome: str
    quantidade_estimada: str


class IngredienteReceita(BaseModel):
    nome: str
    quantidade: str


class Receita(BaseModel):
    nome: str
    suficiente: Literal["sim", "nao", "parcialmente"]
    ingredientes_usados: List[IngredienteReceita]
    ingredientes_extras_necessarios: List[str]
    passos: List[str]
    tempo_total: str
    calorias_por_pessoa: str
    proteina_por_pessoa: str


class ResultadoAnalise(BaseModel):
    ingredientes_identificados: List[IngredienteIdentificado]
    receitas: List[Receita]


# ---------------------------------------------------------------------------
# Utilitário: compressão de imagem
# ---------------------------------------------------------------------------

def _compress_image(image_bytes: bytes, max_bytes: int = 300_000) -> bytes:
    """Redimensiona e comprime a imagem até ficar abaixo de max_bytes."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    # Limita dimensões a 1024px para reduzir tokens de visão
    max_dim = 1024
    w, h = img.size
    if w > max_dim or h > max_dim:
        ratio = min(max_dim / w, max_dim / h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    quality = 85
    while True:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        data = buf.getvalue()
        if len(data) <= max_bytes or quality <= 20:
            return data
        # Reduz qualidade ou dimensões
        if quality > 40:
            quality -= 15
        else:
            w, h = img.size
            img = img.resize((int(w * 0.75), int(h * 0.75)), Image.LANCZOS)
            quality = 60


# ---------------------------------------------------------------------------
# App FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(title="ChefIA")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/ping")
async def ping():
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/analyze")
async def analyze_ingredients(
    image: UploadFile = File(...),
    pessoas: int = Form(default=2),
):
    if pessoas < 1 or pessoas > 20:
        raise HTTPException(status_code=400, detail="Número de pessoas inválido.")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    base_url = os.environ.get("ANTHROPIC_BASE_URL")
    if not api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY não configurada.")

    client = anthropic.Anthropic(api_key=api_key, base_url=base_url)

    image_bytes = await image.read()
    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Imagem demasiado grande (máx. 20MB).")

    # Comprime a imagem para caber no limite do proxy (~300KB → ~400KB após base64)
    image_bytes = _compress_image(image_bytes)
    image_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
    media_type = "image/jpeg"

    prompt = f"""Analisa esta fotografia de ingredientes/alimentos que estão em casa.

Faz o seguinte:
1. Identifica todos os ingredientes visíveis e estima as quantidades aproximadas (ex: "2 cebolas médias", "200g de massa", "1 frango cozido de sobras").
2. Sugere exatamente 3 receitas possíveis com esses ingredientes, adequadas para {pessoas} pessoa(s).
3. Para cada receita indica:
   - Se as quantidades disponíveis são suficientes para {pessoas} pessoa(s): "sim", "nao", ou "parcialmente"
   - Os ingredientes da imagem que vais usar e as quantidades necessárias para {pessoas} pessoa(s)
   - Ingredientes extra que sejam necessários e não estão visíveis na imagem (deixa lista vazia se não precisar de nada extra)
   - Passos de preparação (máximo 5 passos, concisos e práticos)
   - Tempo total de preparação + cozinha (ex: "30 minutos")
   - Estimativa de calorias por pessoa (ex: "450 kcal")
   - Estimativa de proteína por pessoa (ex: "28g")

Responde em português de Portugal. Sê prático e objetivo."""

    params = dict(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        tools=[
            {
                "name": "devolver_analise",
                "description": "Devolve a análise de ingredientes e sugestões de receitas.",
                "input_schema": ResultadoAnalise.model_json_schema(),
            }
        ],
        tool_choice={"type": "tool", "name": "devolver_analise"},
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_b64,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )

    response = None
    for attempt in range(3):
        try:
            response = await asyncio.to_thread(client.messages.create, **params)
            break
        except Exception as e:
            resp_obj = getattr(e, 'response', None)
            status = getattr(resp_obj, 'status_code', None)
            body = getattr(resp_obj, 'text', None)
            print(f"ERRO tentativa={attempt+1} status={status}", flush=True)
            if status == 429 and attempt < 2:
                wait = 15 * (attempt + 1)
                print(f"Rate limit — aguarda {wait}s...", flush=True)
                time.sleep(wait)
            else:
                raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e} | body={body}")

    tool_block = next((b for b in response.content if b.type == "tool_use"), None)
    if tool_block is None:
        raise HTTPException(status_code=500, detail="Não foi possível analisar a imagem.")

    return ResultadoAnalise.model_validate(tool_block.input)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)
