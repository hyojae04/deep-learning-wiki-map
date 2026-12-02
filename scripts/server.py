"""RAG 질문 서버. 실행: .venv/bin/python scripts/server.py  (http://127.0.0.1:8000)

POST /api/ask         {"question": "..."}  (단건 JSON 응답)
POST /api/ask/stream  {"question": "..."}  (SSE 스트리밍: 근거 즉시 전송 → 답변 토큰 실시간 스트리밍)
  위키 소제목 top-3(페이지마다 1개) + 1위 위키 페이지의 [[링크]]를 따라간 개념 최대 3개
"""
import asyncio
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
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
    DEFAULT_WIKI_DIR,
    commit_wiki_page,
    delete_wiki_page,
    ensure_subject,
    extract_pdf_text,
    find_related_concepts,
    generate_query_wiki_markdown_async,
    ingest_pdf_concepts_async,
    generate_wiki_markdown_async,
    get_active_wiki_dir,
    make_subject_id,
    set_active_wiki_dir,
    supports_temperature,
)

from workspace_util import NOINDEX_PAGES, SIMILARITY_THRESHOLD, format_query, get_embedding_model_name  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # OPENAI_API_KEY, OPENAI_MODEL — 키는 이 서버만 읽고 웹 화면으로 보내지 않는다


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = select_device()
EMBEDDING_MODEL = get_embedding_model_name()
model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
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

_openai_clients: dict[str, Any] = {}


def get_openai_client(api_key_override: str | None = None):
    """요청 헤더의 개인 API 키를 우선 사용하고, 없으면 .env의 OPENAI_API_KEY를 사용한다.
    HTTP 커넥션 풀 재사용을 위해 키 해시별로 AsyncOpenAI 클라이언트를 캐싱한다."""
    key = (api_key_override or "").strip() or (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key:
        return None
    cache_key = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    client = _openai_clients.get(cache_key)
    if client is None:
        from openai import AsyncOpenAI
        if len(_openai_clients) >= 8:
            _openai_clients.pop(next(iter(_openai_clients)))
        client = AsyncOpenAI(api_key=key)
        _openai_clients[cache_key] = client
    return client


def resolve_llm_config(request: Request) -> tuple[Any, str]:
    """요청 헤더(X-OpenAI-API-Key, X-OpenAI-Model)에서 개인 API 키/모델을 읽어 클라이언트와 모델명을 반환한다."""
    user_key = request.headers.get("x-openai-api-key", "").strip()
    user_model = request.headers.get("x-openai-model", "").strip()
    client = get_openai_client(user_key or None)
    model_name = user_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return client, model_name


@lru_cache(maxsize=256)
def encode_query(question: str) -> bytes:
    """반복 질문의 임베딩 재계산을 피하기 위해 LRU 캐싱한다."""
    with torch.inference_mode():
        vec = model.encode([format_query(question, EMBEDDING_MODEL)], normalize_embeddings=True)[0].astype(np.float32)
    return vec.tobytes()


class HistoryMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=4000)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)


FOLLOWUP_HINTS = ("그거", "이거", "저거", "그럼", "그러면", "아까", "방금", "위에서", "앞에서", "더 자세히", "예시", "차이", "비교")


def build_retrieval_query(question: str, history: list[HistoryMessage]) -> str:
    """짧은 후속 질문이나 지시어가 포함된 경우 직전 사용자 질문 맥락을 보강해 검색한다."""
    q = question.strip()
    prev_users = [m.content.strip() for m in history if m.role == "user" and m.content.strip()]
    if not prev_users:
        return q
    if len(q) <= 14 or any(h in q for h in FOLLOWUP_HINTS):
        return f"{prev_users[-1]} {q}"
    return q


def build_chat_messages(question: str, context: str, history: list[HistoryMessage]) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM}]
    for m in history[-8:]:
        if m.role in ("user", "assistant") and m.content.strip():
            msgs.append({"role": m.role, "content": m.content.strip()[:1500]})
    msgs.append({"role": "user", "content": f"[근거]\n{context}\n\n[질문] {question}"})
    return msgs


class IngestQuery(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    title: str = Field(default="", max_length=120)
    subject: str = Field(default="", max_length=120)
    kind: str = Field(default="concepts")


# 이 점수(코사인 유사도) 미만인 문서는 근거로 쓰지도 보여 주지도 않는다.
# 30문항 평가셋에서 정답 문서 최저 0.501, 무관한 질문의 1위 문서 0.41~0.48로 0.50이 경계가 된다.
MISSING_SCORE_THRESHOLD = SIMILARITY_THRESHOLD
# LLM 컨텍스트에 문서당 전달할 최대 글자 수 (위키 95% 분위 ~2,150토큰 ≈ 4,500자 수용, 최대 6문서 × 5,000자)
CONTEXT_CHAR_LIMIT = 5000
STOPWORDS = {"뭐야", "무엇", "무엇인가", "어디에", "어떻게", "왜", "알려줘", "설명해줘", "설명", "차이", "비교", "정의", "예시", "실제로", "쓰여", "사용"}


def is_missing_in_wiki(question: str, sources: list[dict], answer: str | None) -> bool:
    top_score = sources[0]["score"] if sources else 0.0
    return top_score < MISSING_SCORE_THRESHOLD


def source(i: int, scores: np.ndarray, via: str) -> dict:
    c = chunks[i]
    keep = {k: c[k] for k in ("id", "title", "page", "section")}
    return {**keep, "score": round(float(scores[i]), 3), "via": via, "text": c["text"][:400]}


def retrieve(question: str) -> tuple[list[dict], str]:
    """O(N) argpartition으로 후보를 추린 뒤 top-3 + 1위 페이지 링크 확장을 수행한다."""
    if len(chunks) == 0 or emb.shape[0] == 0:
        return [], ""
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
        if scores[i] < MISSING_SCORE_THRESHOLD:
            break  # 후보는 점수 내림차순이라 이후는 모두 임계값 미만
        page = chunks[i]["page"]
        if page in NOINDEX_PAGES:
            continue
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
            (p for p in NBR.get(first_page, ())
             if KIND.get(p) == "concepts" and p not in seen_pages and p in FIRST_CHUNK
             and scores[FIRST_CHUNK[p]] >= MISSING_SCORE_THRESHOLD),
            key=lambda p: -scores[FIRST_CHUNK[p]],
        )[:3]
        picked += [(FIRST_CHUNK[p], f"링크 확장 ({first_page} →)") for p in linked]

    sources = [source(i, scores, via) for i, via in picked]
    context = "\n\n".join(
        f"[{idx}] ({s['title']}) {chunks[i]['text'][:CONTEXT_CHAR_LIMIT]}"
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
async def ask(req: Ask, request: Request):
    retrieval_q = build_retrieval_query(req.question, req.history)
    sources, context = await asyncio.to_thread(retrieve, retrieval_q)
    client, model_name = resolve_llm_config(request)
    if client is None:
        return {
            "answer": None,
            "note": "API 키가 없어 근거 검색 결과만 보여 줍니다. 사이드바의 'API 키 설정'에서 개인 키를 입력하거나 .env에 설정하세요.",
            "sources": sources,
            "missingInWiki": is_missing_in_wiki(req.question, sources, None),
        }

    try:
        ask_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": build_chat_messages(req.question, context, req.history),
        }
        if supports_temperature(model_name):
            ask_kwargs["temperature"] = 0.2
        res = await client.chat.completions.create(**ask_kwargs)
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
async def ask_stream(req: Ask, request: Request):
    retrieval_q = build_retrieval_query(req.question, req.history)
    sources, context = await asyncio.to_thread(retrieve, retrieval_q)
    client, model_name = resolve_llm_config(request)

    async def gen():
        yield sse_event("sources", {"sources": sources, "model": model_name if client else None})
        if client is None:
            yield sse_event("done", {
                "note": "API 키가 없어 근거 검색 결과만 보여 줍니다. 사이드바의 'API 키 설정'에서 개인 키를 입력하거나 .env에 설정하세요.",
                "missingInWiki": is_missing_in_wiki(req.question, sources, None),
            })
            return
        full_answer = ""
        try:
            stream_kwargs: dict[str, Any] = {
                "model": model_name,
                "stream": True,
                "messages": build_chat_messages(req.question, context, req.history),
            }
            if supports_temperature(model_name):
                stream_kwargs["temperature"] = 0.2
            stream = await client.chat.completions.create(**stream_kwargs)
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


class CreateSubject(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    semester: str = Field(default="기타", max_length=20)


@app.post("/api/subjects")
async def create_subject(req: CreateSubject):
    label = req.label.strip()
    semester = req.semester.strip() or "기타"
    if not label:
        raise HTTPException(status_code=400, detail="과목명을 입력해 주세요.")
    sid = make_subject_id(label, semester)
    if not sid:
        raise HTTPException(status_code=400, detail="유효한 과목명을 입력해 주세요.")
    async with _ingest_lock:
        entry = ensure_subject(data, sid, label=label, semester=semester)
        (ROOT / "public" / "data.json").write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
    return {"subject": entry, "subjects": data["subjects"]}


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
    subject = subject.strip()
    if not subject:
        raise HTTPException(status_code=400, detail="과목을 반드시 선택하거나 새 과목을 추가해 주세요.")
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
        ensure_subject(data, subject)
        client, model_name = resolve_llm_config(request)
        # 개념 문서 + LLM 사용 가능: 사서 매뉴얼 방식(전체 읽기 → 개념 분해 → 기존 개념 보강/새 개념 생성)
        if kind == "concepts" and client is not None:
            new_data, new_emb, new_chunks, pages, notes = await ingest_pdf_concepts_async(
                filename=filename, pdf_text=pdf_text, subject=subject, model=model,
                data=data, chunks=chunks, emb=emb, client=client, model_name=model_name,
            )
            if pages:
                _rebuild_graph_index(new_data, new_chunks, new_emb)
                first = pages[0]
                return {
                    **{k: first[k] for k in ("node", "linkedIds", "edgesAdded", "chunksAdded", "savedPath", "markdown", "related")},
                    "pageCount": page_count,
                    "usedLlm": True,
                    "note": " / ".join(notes) or None,
                    "pages": [
                        {k: p[k] for k in ("node", "savedPath", "edgesAdded", "chunksAdded", "augmented")}
                        for p in pages
                    ],
                }
            # 개념을 하나도 못 뽑았으면 아래 단일 자료요약 방식으로 진행

        related, _ = await asyncio.to_thread(
            find_related_concepts, pdf_text, title_hint, model, emb, chunks, data
        )
        subjects = [subject]
        md, used_llm, note = await generate_wiki_markdown_async(
            title_hint, filename, pdf_text, related, client, model_name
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
            source="pdf",
            source_file=filename,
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
async def ingest_query(req: IngestQuery, request: Request):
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
        client, model_name = resolve_llm_config(request)
        md, used_llm, note = await generate_query_wiki_markdown_async(
            question, title_hint, related, client, model_name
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
            source="query",
            source_file=question[:60],
        )
        _rebuild_graph_index(new_data, new_chunks, new_emb)

    return {
        **summary,
        "markdown": md,
        "related": [{k: r[k] for k in ("id", "title", "score", "via")} for r in related[:6]],
        "usedLlm": used_llm,
        "note": note,
    }


class DeleteWikiReq(BaseModel):
    id: str = Field(..., min_length=1, max_length=200)


@app.post("/api/wiki/delete")
async def delete_wiki_endpoint(req: DeleteWikiReq):
    page_id = req.id.strip()
    async with _ingest_lock:
        try:
            new_data, new_emb, new_chunks, summary = await asyncio.to_thread(
                delete_wiki_page,
                page_id=page_id,
                data=data,
                chunks=chunks,
                emb=emb,
            )
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"문서 삭제 실패: {e}")
        _rebuild_graph_index(new_data, new_chunks, new_emb)

    return summary


class WorkspaceSelectReq(BaseModel):
    wikiDir: str = Field(..., min_length=1, max_length=500)


def _workspace_status(wiki_dir: Path) -> dict:
    exists = wiki_dir.is_dir()
    md_count = sum(1 for p in wiki_dir.rglob("*.md") if p.stem not in {"index", "log", "용어사전"}) if exists else 0
    return {
        "wikiDir": str(wiki_dir),
        "defaultDir": str(DEFAULT_WIKI_DIR),
        "exists": exists,
        "mdCount": md_count,
    }


@app.get("/api/workspace")
async def get_workspace():
    return await asyncio.to_thread(_workspace_status, get_active_wiki_dir())


@app.post("/api/workspace/pick")
async def pick_workspace_folder():
    """사용자 OS(macOS / Windows / Linux)에 맞는 네이티브 폴더 선택 창을 연다."""
    system = platform.system()

    def _pick() -> str | None:
        if system == "Darwin":
            script = 'POSIX path of (choose folder with prompt "관리할 위키 마크다운 폴더를 선택하세요")'
            proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
            if proc.returncode == 0:
                return proc.stdout.strip().rstrip("/") or None
            return None

        if system == "Windows":
            ps = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                "$f.Description = '관리할 위키 마크다운 폴더를 선택하세요'; "
                "if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $f.SelectedPath }"
            )
            proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
            if proc.returncode == 0:
                return proc.stdout.strip() or None
            return None

        # Linux: zenity → kdialog → tkinter 순서로 시도
        if shutil.which("zenity"):
            proc = subprocess.run(
                ["zenity", "--file-selection", "--directory", "--title=관리할 위키 마크다운 폴더를 선택하세요"],
                capture_output=True, text=True,
            )
            if proc.returncode == 0:
                return proc.stdout.strip() or None
            return None
        if shutil.which("kdialog"):
            proc = subprocess.run(
                ["kdialog", "--getexistingdirectory", str(Path.home())],
                capture_output=True, text=True,
            )
            if proc.returncode == 0:
                return proc.stdout.strip() or None
            return None
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            chosen = filedialog.askdirectory(title="관리할 위키 마크다운 폴더를 선택하세요")
            root.destroy()
            return chosen.strip() or None
        except Exception:
            return None

    picked = await asyncio.to_thread(_pick)
    if not picked:
        return {"cancelled": True}
    return {"cancelled": False, **_workspace_status(Path(picked))}


def _rebuild_workspace_pipeline(wiki_dir: Path) -> tuple[dict, list[dict], np.ndarray]:
    """선택된 위키 폴더로부터 data.json + bodies + RAG 색인 + 2D/3D 임베딩을 일괄 갱신한다."""
    py = sys.executable
    for script_name, extra in (
        ("build_data.py", [str(wiki_dir)]),
        ("build_index.py", [str(wiki_dir)]),
        ("project_embeddings.py", []),
    ):
        proc = subprocess.run(
            [py, str(SCRIPT_DIR / script_name), *extra],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"{script_name} 실행 실패: {err[-400:]}")

    new_data = json.loads((ROOT / "public/data.json").read_text(encoding="utf-8"))
    new_chunks = json.loads((ROOT / "index/chunks.json").read_text(encoding="utf-8"))
    new_emb = np.ascontiguousarray(np.load(ROOT / "index/embeddings.npy"), dtype=np.float32)
    return new_data, new_chunks, new_emb


@app.post("/api/workspace/select")
async def select_workspace(req: WorkspaceSelectReq):
    target = Path(req.wikiDir).expanduser().resolve()
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=400, detail=f"폴더를 찾을 수 없습니다: {target}")

    async with _ingest_lock:
        try:
            saved = set_active_wiki_dir(str(target))
            new_data, new_chunks, new_emb = await asyncio.to_thread(_rebuild_workspace_pipeline, saved)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        _rebuild_graph_index(new_data, new_chunks, new_emb)

    status = await asyncio.to_thread(_workspace_status, target)
    return {
        **status,
        "nodes": len(new_data["nodes"]),
        "edges": len(new_data["edges"]),
        "chunks": len(new_chunks),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
