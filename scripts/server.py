"""RAG 질문 서버. 실행: .venv/bin/python scripts/server.py  (http://127.0.0.1:8000)

POST /api/ask         {"question": "..."}  (단건 JSON 응답)
POST /api/ask/stream  {"question": "..."}  (SSE 스트리밍: 근거 즉시 전송 → 답변 토큰 실시간 스트리밍)
  위키 소제목 top-3(페이지마다 1개) + 1위 위키 페이지의 [[링크]]를 따라간 개념 최대 3개
"""
import asyncio
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ingest_pdf import (  # noqa: E402
    commit_wiki_page,
    extract_pdf_text,
    find_related_concepts,
    generate_query_wiki_markdown_async,
    generate_wiki_markdown_async,
)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # OPENAI_API_KEY, OPENAI_MODEL — 키는 이 서버만 읽고 웹 화면으로 보내지 않는다


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = select_device()
model = SentenceTransformer("intfloat/multilingual-e5-small", device=DEVICE)
emb = np.ascontiguousarray(np.load(ROOT / "index/embeddings.npy"), dtype=np.float32)
chunks = json.loads((ROOT / "index/chunks.json").read_text(encoding="utf-8"))
assert len(chunks) == len(emb), "색인이 맞지 않습니다. scripts/build_index.py를 다시 실행하세요"

FIRST_CHUNK: dict[str, int] = {}  # 위키 페이지 → 첫 조각(한 줄 정의가 들어 있음)
for i, c in enumerate(chunks):
    FIRST_CHUNK.setdefault(c["page"], i)

data = json.loads((ROOT / "public/data.json").read_text(encoding="utf-8"))
NBR: dict[str, set[str]] = {n["id"]: set() for n in data["nodes"]}
for e in data["edges"]:
    NBR[e["source"]].add(e["target"])
    NBR[e["target"]].add(e["source"])
KIND = {n["id"]: n["kind"] for n in data["nodes"]}

SYSTEM = """너는 컴퓨터공학 학습 도우미다. 아래 [근거]에 있는 내용만 사용해 한국어로 답한다.
- 근거에 없는 내용은 "자료에 없음"이라고 쓴다. 지어내지 않는다.
- 문장 끝에 사용한 근거 번호를 [1], [2]처럼 붙인다.
- 용어가 여러 분야에서 다른 뜻으로 쓰이면, 질문 맥락에 맞는 분야를 먼저 판단하고 다른 분야의 뜻을 따로 적는다.
- 다른 과목에서 같은 원리가 쓰이는 근거가 있으면 과목 이름과 함께 적는다.
출력 형식(Markdown):
**질문 분야**: …
**답**: …
**분야별 뜻**: (해당할 때만)
**연결된 곳**: (해당할 때만)"""

_openai_client: Any = None
_openai_key_loaded: str | None = None


def get_openai_client():
    """HTTP 커넥션 풀을 재사용하기 위해 AsyncOpenAI 클라이언트를 싱글턴으로 관리한다."""
    global _openai_client, _openai_key_loaded
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    if _openai_client is None or _openai_key_loaded != key:
        from openai import AsyncOpenAI
        _openai_client = AsyncOpenAI(api_key=key)
        _openai_key_loaded = key
    return _openai_client


@lru_cache(maxsize=256)
def encode_query(question: str) -> bytes:
    """반복 질문의 임베딩 재계산을 피하기 위해 LRU 캐싱한다."""
    with torch.inference_mode():
        vec = model.encode(["query: " + question], normalize_embeddings=True)[0].astype(np.float32)
    return vec.tobytes()


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class IngestQuery(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    title: str = Field(default="", max_length=120)
    subject: str = Field(default="", max_length=120)
    kind: str = Field(default="concepts")


class ClusterRename(BaseModel):
    level: str = Field(pattern="^(macro|mid)$")
    id: str = Field(min_length=1, max_length=40)
    label: str = Field(default="", max_length=80)  # 빈 문자열이면 autoLabel로 복원


MISSING_SCORE_THRESHOLD = 0.83
STOPWORDS = {"뭐야", "무엇", "무엇인가", "어디에", "어떻게", "왜", "알려줘", "설명해줘", "설명", "차이", "비교", "정의", "예시", "실제로", "쓰여", "사용"}


def is_missing_in_wiki(question: str, sources: list[dict], answer: str | None) -> bool:
    top_score = sources[0]["score"] if sources else 0.0
    if top_score < MISSING_SCORE_THRESHOLD:
        return True
    if answer and "자료에 없음" in answer:
        return True
    # 질문의 핵심 토큰(영문/숫자 2자+ 또는 한글 2자+, 조사 제거)이 상위 3개 위키 근거에 없으면 미수록 주제로 판단
    import re
    raw_tokens = re.findall(r"[A-Za-z][A-Za-z0-9_-]{1,}|[가-힣]{2,}", question)
    tokens: list[str] = []
    for t in raw_tokens:
        low = t.lower()
        if not low[0].isascii():
            low = re.sub(r"(이란|에서|으로|은|는|이|가|을|를|의|에|로|와|과|도|만)$", "", low)
        if len(low) >= 2 and low not in STOPWORDS:
            tokens.append(low)
    if tokens:
        top_blob = " ".join(f"{s['title']} {s['text']}" for s in sources[:3]).lower()
        en_tokens = [t for t in tokens if t[0].isascii()]
        if en_tokens and not any(t in top_blob for t in en_tokens):
            return True
        if not any(t in top_blob for t in tokens):
            return True
    return False


def source(i: int, scores: np.ndarray, via: str) -> dict:
    c = chunks[i]
    keep = {k: c[k] for k in ("id", "title", "page", "section")}
    return {**keep, "score": round(float(scores[i]), 3), "via": via, "text": c["text"][:400]}


def retrieve(question: str) -> tuple[list[dict], str]:
    """O(N) argpartition으로 후보를 추린 뒤 top-3 + 1위 페이지 링크 확장을 수행한다."""
    q = np.frombuffer(encode_query(question.strip()), dtype=np.float32)
    scores = emb @ q  # 정규화된 벡터의 내적 = 코사인 유사도

    n = len(scores)
    cand_k = min(60, n)
    if cand_k < n:
        cand_idx = np.argpartition(-scores, cand_k - 1)[:cand_k]
        cand_idx = cand_idx[np.argsort(-scores[cand_idx])]
    else:
        cand_idx = np.argsort(-scores)

    # 위키 top-3: 한 페이지의 소제목이 독차지하지 않도록 페이지마다 가장 비슷한 조각 하나만 쓴다 (출처 섹션 제외)
    wiki_top, seen_pages = [], set()
    for i in cand_idx:
        sec = chunks[i].get("section", "")
        if "출처" in sec or "참고" in sec:
            continue
        page = chunks[i]["page"]
        if page not in seen_pages:
            seen_pages.add(page)
            wiki_top.append(int(i))
            if len(wiki_top) == 3:
                break

    picked = [(i, "위키 검색") for i in wiki_top]
    # 링크 확장: 1위 위키 페이지가 [[링크]]로 가리키는 개념 중 질문과 가장 비슷한 것 최대 3개
    if wiki_top:
        first_page = chunks[wiki_top[0]]["page"]
        linked = sorted(
            (p for p in NBR.get(first_page, ()) if KIND.get(p) == "concepts" and p not in seen_pages and p in FIRST_CHUNK),
            key=lambda p: -scores[FIRST_CHUNK[p]],
        )[:3]
        picked += [(FIRST_CHUNK[p], f"링크 확장 ({first_page} →)") for p in linked]

    sources = [source(i, scores, via) for i, via in picked]
    context = "\n\n".join(
        f"[{idx}] ({s['title']}) {chunks[i]['text']}"
        for idx, ((i, _), s) in enumerate(zip(picked, sources), 1)
    )
    return sources, context


def sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


app = FastAPI()


@app.get("/api/health")
def health():
    return {"chunks": len(chunks), "device": DEVICE, "llm": bool(os.getenv("OPENAI_API_KEY"))}


@app.post("/api/ask")
async def ask(req: Ask):
    sources, context = await asyncio.to_thread(retrieve, req.question)
    client = get_openai_client()
    if client is None:
        return {
            "answer": None,
            "note": ".env에 OPENAI_API_KEY가 없어 근거 검색 결과만 보여 줍니다.",
            "sources": sources,
            "missingInWiki": is_missing_in_wiki(req.question, sources, None),
        }

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    try:
        res = await client.chat.completions.create(
            model=model_name,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"[근거]\n{context}\n\n[질문] {req.question}"},
            ],
        )
        answer = res.choices[0].message.content
    except Exception as e:  # 모델 이름 오류·한도 초과 등은 화면에 그대로 알린다
        return {
            "answer": None,
            "note": f"LLM 호출 실패: {e}",
            "sources": sources,
            "missingInWiki": is_missing_in_wiki(req.question, sources, None),
        }
    return {
        "answer": answer,
        "sources": sources,
        "model": model_name,
        "missingInWiki": is_missing_in_wiki(req.question, sources, answer),
    }


@app.post("/api/ask/stream")
async def ask_stream(req: Ask):
    sources, context = await asyncio.to_thread(retrieve, req.question)
    client = get_openai_client()
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    async def gen():
        yield sse_event("sources", {"sources": sources, "model": model_name if client else None})
        if client is None:
            yield sse_event("done", {
                "note": ".env에 OPENAI_API_KEY가 없어 근거 검색 결과만 보여 줍니다.",
                "missingInWiki": is_missing_in_wiki(req.question, sources, None),
            })
            return
        full_answer = ""
        try:
            stream = await client.chat.completions.create(
                model=model_name,
                temperature=0.2,
                stream=True,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"[근거]\n{context}\n\n[질문] {req.question}"},
                ],
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    full_answer += delta
                    yield sse_event("delta", {"text": delta})
            yield sse_event("done", {"missingInWiki": is_missing_in_wiki(req.question, sources, full_answer)})
        except Exception as e:
            yield sse_event("error", {
                "note": f"LLM 호출 실패: {e}",
                "missingInWiki": is_missing_in_wiki(req.question, sources, full_answer or None),
            })

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


_ingest_lock = asyncio.Lock()
MAX_PDF_BYTES = 25 * 1024 * 1024


def _rebuild_graph_index(new_data: dict, new_chunks: list[dict], new_emb: np.ndarray) -> None:
    """새 PDF 반영 직후 서버의 인메모리 색인과 그래프 인접 리스트를 즉시 갱신한다."""
    global data, chunks, emb, FIRST_CHUNK, NBR, KIND
    data = new_data
    chunks = new_chunks
    emb = new_emb
    FIRST_CHUNK = {}
    for idx, c in enumerate(chunks):
        FIRST_CHUNK.setdefault(c["page"], idx)
    NBR = {n["id"]: set() for n in data["nodes"]}
    for e in data["edges"]:
        if e["source"] in NBR and e["target"] in NBR:
            NBR[e["source"]].add(e["target"])
            NBR[e["target"]].add(e["source"])
    KIND = {n["id"]: n["kind"] for n in data["nodes"]}
    encode_query.cache_clear()


@app.post("/api/ingest/pdf")
async def ingest_pdf(
    request: Request,
    filename: str = "upload.pdf",
    subject: str = "",
    kind: str = "concepts",
    title: str = "",
):
    if kind not in ("concepts", "courses"):
        raise HTTPException(status_code=400, detail="kind는 'concepts' 또는 'courses'만 허용됩니다.")
    pdf_bytes = await request.body()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="PDF 파일 데이터가 비어 있습니다.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF 파일은 25MB 이하만 업로드할 수 있습니다.")

    try:
        pdf_text, page_count = await asyncio.to_thread(extract_pdf_text, pdf_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"PDF 읽기 실패: {e}")

    title_hint = title.strip() or Path(filename).stem
    async with _ingest_lock:
        related, inferred_subjects = await asyncio.to_thread(
            find_related_concepts, pdf_text, title_hint, model, emb, chunks, data
        )
        subjects = [subject] if subject else inferred_subjects
        md, used_llm, note = await generate_wiki_markdown_async(
            title_hint, filename, pdf_text, related, get_openai_client()
        )
        resolved_title = next((l[2:].strip() for l in md.splitlines() if l.startswith("# ")), title_hint)
        page_id = title.strip() or resolved_title

        new_data, new_emb, new_chunks, summary = await asyncio.to_thread(
            commit_wiki_page,
            page_id=page_id,
            title=resolved_title,
            kind=kind,
            subjects=subjects,
            markdown=md,
            related=related,
            model=model,
            data=data,
            chunks=chunks,
            emb=emb,
        )
        _rebuild_graph_index(new_data, new_chunks, new_emb)

    return {
        **summary,
        "pageCount": page_count,
        "markdown": md,
        "related": [{k: r[k] for k in ("id", "title", "score", "via")} for r in related[:6]],
        "usedLlm": used_llm,
        "note": note,
    }


@app.post("/api/ingest/query")
async def ingest_query(req: IngestQuery):
    if req.kind not in ("concepts", "courses"):
        raise HTTPException(status_code=400, detail="kind는 'concepts' 또는 'courses'만 허용됩니다.")

    question = req.question.strip()
    # 질문에서 간단한 제목 힌트 추출 (사용자 지정 제목이 있으면 우선)
    title_hint = req.title.strip() or question.rstrip("?!. ").strip()[:40]

    async with _ingest_lock:
        related, inferred_subjects = await asyncio.to_thread(
            find_related_concepts, question, title_hint, model, emb, chunks, data
        )
        subjects = [req.subject] if req.subject else inferred_subjects
        md, used_llm, note = await generate_query_wiki_markdown_async(
            question, title_hint, related, get_openai_client()
        )
        resolved_title = next((l[2:].strip() for l in md.splitlines() if l.startswith("# ")), title_hint)
        page_id = req.title.strip() or resolved_title

        new_data, new_emb, new_chunks, summary = await asyncio.to_thread(
            commit_wiki_page,
            page_id=page_id,
            title=resolved_title,
            kind=req.kind,
            subjects=subjects,
            markdown=md,
            related=related,
            model=model,
            data=data,
            chunks=chunks,
            emb=emb,
        )
        _rebuild_graph_index(new_data, new_chunks, new_emb)

    return {
        **summary,
        "markdown": md,
        "related": [{k: r[k] for k in ("id", "title", "score", "via")} for r in related[:6]],
        "usedLlm": used_llm,
        "note": note,
    }


@app.post("/api/clusters/rename")
async def rename_cluster(req: ClusterRename):
    """대분류(macro) 또는 중분류(mid) 군집 이름을 수정하거나 자동 이름으로 복원해 public/data.json에 저장한다."""
    async with _ingest_lock:
        data_path = ROOT / "public" / "data.json"
        disk_data = json.loads(data_path.read_text(encoding="utf-8"))
        hierarchy = disk_data.get("hierarchy") or {}
        items = hierarchy.get(req.level, [])
        target = next((c for c in items if c["id"] == req.id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"군집을 찾을 수 없습니다: {req.level}/{req.id}")

        new_label = req.label.strip()
        if new_label:
            target["label"] = new_label
            target["custom"] = True
        else:
            target["label"] = target.get("autoLabel", target["label"])
            target["custom"] = False

        data_path.write_text(json.dumps(disk_data, ensure_ascii=False), encoding="utf-8")
        data["hierarchy"] = hierarchy
        return {"id": target["id"], "level": req.level, "label": target["label"], "custom": target["custom"]}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
