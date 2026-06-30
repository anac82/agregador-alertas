"""
scripts/buscar_pesquisas.py
----------------------------
Varre sites de imprensa em busca de pesquisas eleitorais para presidente 2026
divulgadas recentemente. Usa OpenAI gpt-4o-mini-search-preview (Bing search nativo).

Compara com data/pesquisas_vistas.json para não repetir.
Gera/atualiza posts/YYYY-MM-DD.md e README.md.

Requer OPENAI_API_KEY no ambiente.
"""

import json
import logging
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

log = logging.getLogger(__name__)

ROOT          = Path(__file__).parent.parent
DATA_DIR      = ROOT / "data"
POSTS_DIR     = ROOT / "posts"
VISTAS_PATH   = DATA_DIR / "pesquisas_vistas.json"
README_PATH   = ROOT / "README.md"

TZ_BR = ZoneInfo("America/Sao_Paulo")
HOJE  = datetime.now(TZ_BR).date()

OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini-search-preview")
OPENAI_URL   = "https://api.openai.com/v1/chat/completions"

SITES_RELEVANTES = [
    "poder360.com.br", "g1.globo.com", "uol.com.br", "folha.uol.com.br",
    "cnnbrasil.com.br", "oglobo.globo.com", "estadao.com.br", "veja.abril.com.br",
    "gazetadopovo.com.br", "cartacapital.com.br", "metropoles.com",
    "valor.globo.com", "exame.com", "jb.com.br", "jota.info",
    "terra.com.br", "midiamax.com.br", "correiobraziliense.com.br",
    "timesbrasil.com.br", "infomoney.com.br", "jornaldebrasilia.com.br",
    "diariodocentrodomundo.com.br", "agendadopoder.com.br", "brasil247.com",
    "esbrasil.com.br", "noticiasagricolas.com.br", "congressoemfoco.com.br",
]


# ── Helpers ─────────────────────────────────────────────────────────────────

def carregar_vistas():
    if VISTAS_PATH.exists():
        try:
            return set(json.loads(VISTAS_PATH.read_text(encoding="utf-8")))
        except Exception:
            return set()
    return set()


def salvar_vistas(urls_vistas: set):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VISTAS_PATH.write_text(
        json.dumps(sorted(urls_vistas), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ── OpenAI ──────────────────────────────────────────────────────────────────

def chamar_openai(prompt: str, api_key: str) -> str | None:
    headers = {
        "Content-Type":  "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Você é um assistente que busca pesquisas eleitorais brasileiras "
                    "publicadas em sites de imprensa. Retorne APENAS JSON estruturado, "
                    "sem markdown, sem comentários, sem texto antes ou depois."
                )
            },
            {"role": "user", "content": prompt}
        ],
        "web_search_options": {
            "search_context_size": "medium",
            "user_location": {
                "type": "approximate",
                "approximate": {
                    "country": "BR",
                }
            }
        }
    }
    try:
        r = requests.post(OPENAI_URL, headers=headers, json=payload, timeout=180)
        r.raise_for_status()
        data = r.json()
        choices = data.get("choices", [])
        if not choices:
            log.error(f"OpenAI sem choices: {json.dumps(data)[:500]}")
            return None
        content = choices[0].get("message", {}).get("content", "")
        return content.strip() if content else None
    except requests.exceptions.HTTPError as e:
        log.error(f"Erro HTTP OpenAI: {e} — {e.response.text[:500] if e.response is not None else ''}")
        return None
    except Exception as e:
        log.error(f"Erro OpenAI: {e}")
        return None


def parsear_resposta(texto: str) -> list | None:
    if not texto:
        return None
    texto = texto.strip()

    if "```" in texto:
        for parte in texto.split("```"):
            parte = parte.strip()
            if parte.lower().startswith("json"):
                parte = parte[4:].strip()
            try:
                return json.loads(parte)
            except Exception:
                continue

    try:
        return json.loads(texto)
    except Exception:
        m = re.search(r"\[.*\]", texto, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except Exception:
                pass
    return None


def montar_prompt() -> str:
    sites_str = ", ".join(SITES_RELEVANTES[:15])
    return f"""Busque na web pesquisas eleitorais NACIONAIS para PRESIDENTE DO BRASIL EM 2026 publicadas nos ÚLTIMOS 3 DIAS em sites de imprensa.

DATA DE HOJE: {HOJE.isoformat()}

SITES DE INTERESSE (priorize estes nas buscas):
{sites_str}

CRITÉRIOS:
- Apenas pesquisas NACIONAIS (descarte estaduais de governador, senador, prefeito)
- Apenas pesquisas para PRESIDENTE 2026
- Apenas matérias publicadas nos últimos 3 dias
- Aceite tanto reportagens novas quanto análises de pesquisas recém-divulgadas
- Procure por institutos como: Datafolha, Quaest, AtlasIntel, PoderData, Nexus/FSB, MDA, Real Time Big Data, Paraná Pesquisas, Futura, Vox Brasil, Indexa, Meio/Ideia, Gerp, Alfa Inteligência

FORMATO DE RESPOSTA — APENAS um array JSON, sem texto antes ou depois, sem markdown.

Cada objeto do array deve conter:
- "instituto": nome do instituto que fez a pesquisa
- "data_publicacao": data em que a matéria foi publicada (YYYY-MM-DD)
- "data_campo": período de campo da pesquisa (ex: "2026-06-26 a 2026-06-28")
- "url": URL completa da matéria
- "veiculo": site/veículo que publicou
- "resumo": uma frase curta com o destaque (ex: "Lula 42% × Flávio 34% no 1º turno")

Exemplo:
[
  {{
    "instituto": "Nexus/FSB",
    "data_publicacao": "2026-06-29",
    "data_campo": "2026-06-26 a 2026-06-28",
    "url": "https://exemplo.com.br/noticia",
    "veiculo": "Congresso em Foco",
    "resumo": "Lula 42% × Flávio 34% no 1º turno; empate técnico no 2º"
  }}
]

Se NÃO encontrar nenhuma pesquisa nova, retorne array vazio: []
"""


# ── Geração de posts/README ─────────────────────────────────────────────────

def gerar_post_do_dia(novas: list, ja_existia: bool):
    POSTS_DIR.mkdir(parents=True, exist_ok=True)
    agora    = datetime.now(TZ_BR)
    post_path = POSTS_DIR / f"{HOJE.isoformat()}.md"

    secao_nova = f"\n## Atualização {agora.strftime('%H:%M')}\n\n"
    if novas:
        secao_nova += f"**{len(novas)} pesquisa(s) nova(s) detectada(s):**\n\n"
        for p in novas:
            inst = p.get("instituto", "—")
            data = p.get("data_publicacao", "—")
            url  = p.get("url", "")
            veic = p.get("veiculo", "—")
            res  = p.get("resumo", "")
            campo = p.get("data_campo", "")
            secao_nova += f"### {inst}\n"
            if campo:
                secao_nova += f"- **Período de campo:** {campo}\n"
            secao_nova += f"- **Publicação:** {data} ({veic})\n"
            if res:
                secao_nova += f"- **Destaque:** {res}\n"
            if url:
                secao_nova += f"- **Link:** [{url}]({url})\n"
            secao_nova += "\n"
    else:
        secao_nova += "_Nenhuma pesquisa nova encontrada nesta varredura._\n\n"

    if ja_existia and post_path.exists():
        conteudo_anterior = post_path.read_text(encoding="utf-8")
        post_path.write_text(conteudo_anterior + secao_nova, encoding="utf-8")
    else:
        cabecalho = f"# Pesquisas eleitorais — {HOJE.strftime('%d/%m/%Y')}\n\n"
        post_path.write_text(cabecalho + secao_nova, encoding="utf-8")

    log.info(f"Post atualizado: {post_path}")


def atualizar_readme():
    agora    = datetime.now(TZ_BR)
    posts = sorted(POSTS_DIR.glob("*.md"), reverse=True)[:7]
    linhas_posts = []
    for p in posts:
        data_str = p.stem
        try:
            data_obj = date.fromisoformat(data_str)
            data_fmt = data_obj.strftime("%d/%m/%Y")
        except Exception:
            data_fmt = data_str
        linhas_posts.append(f"- **{data_fmt}** — [{data_str}.md]({p.relative_to(ROOT)})")

    post_hoje = POSTS_DIR / f"{HOJE.isoformat()}.md"
    resumo_hoje = ""
    if post_hoje.exists():
        resumo_hoje = post_hoje.read_text(encoding="utf-8")

    historico_str = "\n".join(linhas_posts) if linhas_posts else "_Sem posts ainda._"

    README_PATH.write_text(f"""# Pesquisas Eleitorais 2026 — Alertas Diários

Monitoramento automático de **pesquisas para presidente do Brasil em 2026** publicadas em sites de imprensa.

**Última varredura:** {agora.strftime('%d/%m/%Y às %H:%M')} (Brasília)

---

## Alerta de hoje

{resumo_hoje if resumo_hoje else "_Sem post de hoje ainda._"}

---

## Histórico recente

{historico_str}

[Ver histórico completo →](posts/)

---

## Como funciona

Este repositório é alimentado por um robô que varre sites de imprensa brasileira três vezes ao dia (08h, 12h e 18h, horário de Brasília) em busca de novas pesquisas de intenção de voto para presidente 2026.

_Pesquisas estaduais (governador, senador) não são monitoradas._

---

_Atualizado automaticamente 3x ao dia._
""", encoding="utf-8")
    log.info("README atualizado")


# ── Pipeline ────────────────────────────────────────────────────────────────

def run():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        log.error("OPENAI_API_KEY não definida.")
        sys.exit(1)

    log.info(f"=== Varredura {HOJE} — modelo {OPENAI_MODEL} ===")

    vistas = carregar_vistas()
    log.info(f"Pesquisas já vistas (URLs): {len(vistas)}")

    prompt   = montar_prompt()
    resposta = chamar_openai(prompt, api_key)
    if not resposta:
        log.error("Sem resposta da OpenAI")
        sys.exit(1)

    encontradas = parsear_resposta(resposta) or []
    log.info(f"Pesquisas retornadas pela OpenAI: {len(encontradas)}")

    novas = []
    for p in encontradas:
        url = (p.get("url") or "").strip().rstrip("/")
        if not url or url in vistas:
            continue
        novas.append(p)
        vistas.add(url)

    log.info(f"Pesquisas novas (não vistas antes): {len(novas)}")

    if novas:
        salvar_vistas(vistas)

    post_path = POSTS_DIR / f"{HOJE.isoformat()}.md"
    gerar_post_do_dia(novas, ja_existia=post_path.exists())
    atualizar_readme()


if __name__ == "__main__":
    run()
