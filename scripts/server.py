"""RAG 질문 서버. 실행: .venv/bin/python scripts/server.py  (http://127.0.0.1:8000)

POST /api/ask         {"question": "..."}  (단건 JSON 응답)
POST /api/ask/stream  {"question": "..."}  (SSE 스트리밍: 근거 즉시 전송 → 답변 토큰 실시간 스트리밍)
  위키 소제목 top-3(페이지마다 1개) + 1위 위키 페이지의 [[링크]]를 따라간 개념 최대 3개
"""
import asyncio
import difflib
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, StreamingResponse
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

from workspace_util import (  # noqa: E402
    NOINDEX_PAGES,
    SIMILARITY_THRESHOLD,
    compute_workspace_fingerprint,
    format_passage,
    format_query,
    get_embedding_model_name,
    get_workspace_id,
    get_workspace_store_dir,
    list_registered_workspaces,
    remove_registered_workspace,
    resolve_wiki_root,
    strip_frontmatter,
)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # OPENAI_API_KEY, OPENAI_MODEL — 키는 이 서버만 읽고 웹 화면으로 보내지 않는다


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_store_files(wiki_dir: Path) -> tuple[dict, list[dict], np.ndarray] | None:
    """워크스페이스 독립 저장소(index/workspaces/<hash>/)에서 data·chunks·embeddings를 읽는다."""
    store = get_workspace_store_dir(wiki_dir)
    dp, cp, ep = store / "data.json", store / "chunks.json", store / "embeddings.npy"
    if not (dp.is_file() and cp.is_file() and ep.is_file()):
        return None
    try:
        loaded_data = json.loads(dp.read_text(encoding="utf-8"))
        loaded_chunks = json.loads(cp.read_text(encoding="utf-8"))
        loaded_emb = np.ascontiguousarray(np.load(ep), dtype=np.float32)
        if len(loaded_chunks) != len(loaded_emb):
            return None
        return loaded_data, loaded_chunks, loaded_emb
    except Exception:
        return None


def _rebuild_workspace_pipeline(wiki_dir: Path, force: bool = False) -> tuple[dict, list[dict], np.ndarray]:
    """선택된 위키 폴더의 파일·하위 폴더 전체를 스캔해 워크스페이스 독립 저장소(index/workspaces/<hash>/)를 갱신한다."""
    py = sys.executable
    index_args = [str(wiki_dir), "--force"] if force else [str(wiki_dir)]
    for script_name, extra in (
        ("build_data.py", [str(wiki_dir)]),
        ("build_index.py", index_args),
        ("project_embeddings.py", [str(wiki_dir)]),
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

    loaded = _load_store_files(wiki_dir)
    if loaded is None:
        raise RuntimeError("워크스페이스 색인 결과 파일을 읽지 못했습니다.")
    return loaded


def _load_initial_workspace() -> tuple[dict, list[dict], np.ndarray]:
    active = get_active_wiki_dir()
    loaded = _load_store_files(active)
    if loaded is not None:
        return loaded
    if active.is_dir():
        try:
            return _rebuild_workspace_pipeline(active, force=False)
        except Exception as e:
            print(f"[warn] 활성 워크스페이스 자동 초기화 실패({e}), 기존 색인으로 폴백합니다.", file=sys.stderr)
    # 오프라인 데모/기존 단일 색인 폴백
    emb_path = ROOT / "index/embeddings.npy"
    chunks_path = ROOT / "index/chunks.json"
    data_path = ROOT / "public/data.json"
    fallback_data = json.loads(data_path.read_text(encoding="utf-8")) if data_path.is_file() else {
        "nodes": [], "edges": [], "homonyms": [], "bridges": [], "words": [], "subjects": [], "subjectLinks": [],
    }
    if emb_path.is_file() and chunks_path.is_file():
        fallback_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        fallback_emb = np.ascontiguousarray(np.load(emb_path), dtype=np.float32)
    else:
        fallback_chunks = []
        fallback_emb = np.empty((0, 1024), dtype=np.float32)
    return fallback_data, fallback_chunks, fallback_emb


DEVICE = select_device()
EMBEDDING_MODEL = get_embedding_model_name()
model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
data, chunks, emb = _load_initial_workspace()
assert len(chunks) == len(emb), "색인이 맞지 않습니다. scripts/build_index.py를 다시 실행하세요"

FIRST_CHUNK: dict[str, int] = {}  # 위키 페이지 → 첫 조각(한 줄 정의가 들어 있음)
for i, c in enumerate(chunks):
    FIRST_CHUNK.setdefault(c["page"], i)

NBR: dict[str, set[str]] = {n["id"]: set() for n in data["nodes"]}
for e in data["edges"]:
    if e["source"] in NBR and e["target"] in NBR:
        NBR[e["source"]].add(e["target"])
        NBR[e["target"]].add(e["source"])
KIND = {n["id"]: n["kind"] for n in data["nodes"]}
PAGE_SUBJECTS: dict[str, set[str]] = {n["id"]: set(n.get("subjects", [])) for n in data["nodes"]}
SUBJECT_LABELS: dict[str, str] = {s["id"]: s["label"] for s in data.get("subjects", [])}

SYSTEM = """너는 컴퓨터공학 학습 도우미다. 아래 [근거]에 있는 내용만 사용해 한국어로 답한다.
- 근거에 없는 내용은 "자료에 없음"이라고 쓴다. 지어내지 않는다.
- 문장 끝에 사용한 근거 번호를 [1], [2]처럼 붙인다.
- 용어가 여러 분야에서 다른 뜻으로 쓰이면, 질문 맥락에 맞는 분야를 먼저 판단하고 다른 분야의 뜻을 따로 적는다.
- 다른 과목에서 같은 원리가 쓰이는 근거가 있으면 과목 이름과 함께 적는다.
- "왜" 질문에는 동작을 다시 풀어 쓰지 말고, 근거에서 그 동작을 만드는 구조·원리(자료구조, 메커니즘)를 찾아 그것을 이유로 먼저 답한다.
- 쉽게·비유로 설명해 달라고 하면 일상 비유를 써도 된다. 단 동작·원리 같은 사실은 근거에서만 가져오고, "비유 → 실제 개념"을 짝지어 보여 준다.
- [비유 재료] 근거가 있으면 그 개념(예: C의 배열·포인터·구조체·함수)과 설명할 개념을 1:1 대응표(Markdown 표)로 짝지어 설명한다.
- [위키 데이터] 블록(과목 공통 개념, 과목을 잇는 다리 개념, 비슷한 강의 쌍, 용어 언급 횟수)이 있으면 그 목록과 숫자를 그대로 근거로 쓴다.
출력 형식(Markdown):
**질문 분야**: …
**답**: …
용어가 분야마다 다른 뜻이면 **분야별 뜻**: … 줄을, 다른 과목과 이어지는 근거가 있으면 **연결된 곳**: … 줄을 덧붙인다.
덧붙일 내용이 없으면 그 줄은 쓰지 않는다. 빈 항목이나 자리표시 문구를 출력하지 않는다."""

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


@lru_cache(maxsize=256)
def encode_passage(passage: str) -> bytes:
    """HyDE(가상 문서 임베딩) 문서를 문서 공간(passage) 벡터로 인코딩한다."""
    with torch.inference_mode():
        vec = model.encode([format_passage(passage, EMBEDDING_MODEL)], normalize_embeddings=True)[0].astype(np.float32)
    return vec.tobytes()


class HistoryMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=4000)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)
    subjects: list[str] = Field(default_factory=list, max_length=30)


FOLLOWUP_HINTS = ("그거", "그것", "이거", "이것", "저거", "저것", "그럼", "그러면", "아까", "방금", "위에서", "앞에서", "더 자세히", "좀 더", "이어서")


def build_retrieval_query(question: str, history: list[HistoryMessage]) -> str:
    """명시적 지시어/후속 표현이 있거나 초단문(5자 이하)일 때만 직전 질문 맥락을 보강한다."""
    q = question.strip()
    prev_users = [m.content.strip() for m in history if m.role == "user" and m.content.strip()]
    if not prev_users:
        return q
    if len(q) <= 5 or any(h in q for h in FOLLOWUP_HINTS):
        return f"{prev_users[-1]} {q}"
    return q


def build_chat_messages(
    question: str,
    context: str,
    history: list[HistoryMessage],
    subjects: list[str] | None = None,
) -> list[dict[str, str]]:
    system_prompt = SYSTEM
    scope_prefix = ""
    if subjects:
        labels = [SUBJECT_LABELS.get(s, s) for s in subjects]
        scope_str = ", ".join(labels)
        system_prompt = (
            SYSTEM
            + f"\n\n[중요 제약 — 과목 범위 제한: {scope_str}]\n"
            + f"- 사용자는 오직 [{scope_str}] 과목 범위에서만 답을 원한다.\n"
            + f"- [근거] 문서에 다른 과목의 설명이 함께 적혀 있더라도 [{scope_str}]에 해당하는 내용만 발췌해 답하고, 선택하지 않은 다른 과목 내용은 언급하지 않는다.\n"
            + f"- [{scope_str}] 과목과 직접 관련된 근거가 없으면 '선택한 과목({scope_str}) 자료에 없음'이라고 답한다.\n"
            + "- 이전 대화(history)에 다른 주제나 다른 과목의 답이 있더라도 복사하지 말고 반드시 이번 [근거]만 기준으로 새로 답한다."
        )
        scope_prefix = f"[검색 범위 과목] {scope_str}\n\n"

    msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for m in history[-6:]:
        if m.role in ("user", "assistant") and m.content.strip():
            msgs.append({"role": m.role, "content": m.content.strip()[:1500]})
    msgs.append({"role": "user", "content": f"{scope_prefix}[근거]\n{context}\n\n[질문] {question}"})
    return msgs


class IngestQuery(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    title: str = Field(default="", max_length=120)
    subject: str = Field(default="", max_length=120)
    kind: str = Field(default="concepts")


# 이 점수(코사인 유사도) 미만인 문서는 근거로 쓰지도 보여 주지도 않는다.
# 30문항 평가셋에서 정답 문서 최저 0.501, 무관한 질문의 1위 문서 0.41~0.48로 0.50이 경계가 된다.
MISSING_SCORE_THRESHOLD = SIMILARITY_THRESHOLD
# HyDE(가상 문서 ↔ 실제 위키 문서)는 passage-to-passage 분포(비연결 평균 0.510, 연결 평균 0.646)를 고려해 더 높은 임계값 적용
HYDE_SIMILARITY_THRESHOLD = 0.58
RRF_K = 60
MAX_RETRIEVED_SOURCES = 6
# LLM 컨텍스트에 문서당 전달할 최대 글자 수 (위키 95% 분위 ~2,150토큰 ≈ 4,500자 수용, 최대 6문서 × 5,000자)
CONTEXT_CHAR_LIMIT = 5000
STOPWORDS = {"뭐야", "무엇", "무엇인가", "어디에", "어떻게", "왜", "알려줘", "설명해줘", "설명", "차이", "비교", "정의", "예시", "실제로", "쓰여", "사용"}


def is_missing_in_wiki(question: str, sources: list[dict], answer: str | None) -> bool:
    top_score = sources[0]["score"] if sources else 0.0
    return top_score < MISSING_SCORE_THRESHOLD


def source_from_score(i: int, score: float, via: str) -> dict:
    c = chunks[i]
    keep = {k: c[k] for k in ("id", "title", "page", "section")}
    return {
        **keep,
        "subjects": sorted(PAGE_SUBJECTS.get(c["page"], ())),
        "score": round(float(score), 3),
        "via": via,
        "text": c["text"][:400],
    }


def _top_pages_from_scores(
    scores: np.ndarray,
    eligible_idx: np.ndarray | None,
    threshold: float,
    limit: int,
) -> list[tuple[int, str, float]]:
    """정규화 코사인 유사도 배열에서 임계값 이상 상위 문서를 페이지 중복 없이 추출한다."""
    if eligible_idx is not None:
        if eligible_idx.size == 0:
            return []
        cand_idx = eligible_idx[np.argsort(-scores[eligible_idx])]
    else:
        n = len(scores)
        cand_k = min(60, n)
        if cand_k < n:
            cand_idx = np.argpartition(-scores, cand_k - 1)[:cand_k]
            cand_idx = cand_idx[np.argsort(-scores[cand_idx])]
        else:
            cand_idx = np.argsort(-scores)

    out: list[tuple[int, str, float]] = []
    seen_pages: set[str] = set()
    for raw_i in cand_idx:
        i = int(raw_i)
        sc = float(scores[i])
        if sc < threshold:
            break
        sec = chunks[i].get("section", "")
        if "출처" in sec or "참고" in sec:
            continue
        page = chunks[i]["page"]
        if page in NOINDEX_PAGES or page in seen_pages:
            continue
        seen_pages.add(page)
        out.append((i, page, sc))
        if len(out) >= limit:
            break
    return out


def retrieve(
    question: str,
    subjects: list[str] | None = None,
    transform: dict[str, Any] | None = None,
) -> tuple[list[dict], str]:
    """원본 질의 + 다중 쿼리(Multi-Query) + 상위 개념 확장(Step-Back) + 가상 문서 임베딩(HyDE) + 1-hop 링크 확장을
    Reciprocal Rank Fusion(RRF)으로 통합해 최종 근거 최대 6건을 선정한다.
    subjects가 지정되면 전 채널을 해당 과목/카테고리 문서 범위로 엄격 제한한다."""
    if len(chunks) == 0 or emb.shape[0] == 0:
        return [], ""

    allowed_subjects = {s.strip() for s in (subjects or []) if s and s.strip()}
    eligible_idx: np.ndarray | None = None
    if allowed_subjects:
        eligible_idx = np.array(
            [i for i, c in enumerate(chunks) if PAGE_SUBJECTS.get(c["page"], set()) & allowed_subjects],
            dtype=np.int64,
        )
        if eligible_idx.size == 0:
            return [], ""

    # 채널별 RRF 누적 상태: page -> {idx, best_score, rrf, tags}
    fused: dict[str, dict[str, Any]] = {}

    def _add_channel(hits: list[tuple[int, str, float]], weight: float, tag: str) -> None:
        for rank, (ci, page, sc) in enumerate(hits, 1):
            entry = fused.get(page)
            if entry is None:
                entry = {"idx": ci, "best_score": sc, "rrf": 0.0, "tags": []}
                fused[page] = entry
            elif sc > entry["best_score"]:
                entry["best_score"] = sc
                entry["idx"] = ci
            entry["rrf"] += weight / (RRF_K + rank)
            if tag not in entry["tags"]:
                entry["tags"].append(tag)

    # 1. 원본 질문 직접 검색 (가장 높은 가중치)
    q_orig = np.frombuffer(encode_query(question.strip()), dtype=np.float32)
    orig_scores = emb @ q_orig
    orig_pool = orig_scores[eligible_idx] if eligible_idx is not None else orig_scores
    orig_max = float(np.max(orig_pool)) if orig_pool.size > 0 else 0.0
    orig_hits = _top_pages_from_scores(orig_scores, eligible_idx, MISSING_SCORE_THRESHOLD, limit=5)
    _add_channel(orig_hits, weight=2.0, tag="위키 검색")

    # 2. 1-hop [[링크]] 확장 (원본 1위 페이지의 연결 개념 중 질문 유사도 >= 0.50)
    if orig_hits:
        first_page = orig_hits[0][1]
        linked_pages = sorted(
            (
                p for p in NBR.get(first_page, ())
                if KIND.get(p) == "concepts"
                and p != first_page
                and p in FIRST_CHUNK
                and p not in NOINDEX_PAGES
                and (not allowed_subjects or bool(PAGE_SUBJECTS.get(p, set()) & allowed_subjects))
                and float(orig_scores[FIRST_CHUNK[p]]) >= MISSING_SCORE_THRESHOLD
            ),
            key=lambda p: -float(orig_scores[FIRST_CHUNK[p]]),
        )[:3]
        link_hits = [(FIRST_CHUNK[p], p, float(orig_scores[FIRST_CHUNK[p]])) for p in linked_pages]
        _add_channel(link_hits, weight=0.9, tag=f"링크 확장 ({first_page} →)")

    # 3~5. 단일 LLM 변환 결과 활용: 다중 쿼리 · 상위 개념 확장 · HyDE 가상 문서 임베딩
    # 원본 질문이 위키 전체 문서와 완전히 무관(최대 유사도 < 0.46)하면 확장을 건너뛰어 잡담/무관 질의 오검출을 차단한다
    tx = (transform or {}) if orig_max >= 0.46 else {}
    multi_queries = [str(mq).strip() for mq in (tx.get("queries") or []) if str(mq).strip()][:2]
    concepts_str = str(tx.get("concepts") or "").strip()
    hyde_doc = str(tx.get("hyde") or "").strip()

    for mq in multi_queries:
        sc_mq = emb @ np.frombuffer(encode_query(mq), dtype=np.float32)
        mq_hits = _top_pages_from_scores(sc_mq, eligible_idx, MISSING_SCORE_THRESHOLD, limit=4)
        _add_channel(mq_hits, weight=1.0, tag="다중 쿼리")

    if concepts_str:
        sc_c = emb @ np.frombuffer(encode_query(concepts_str), dtype=np.float32)
        c_hits = _top_pages_from_scores(sc_c, eligible_idx, MISSING_SCORE_THRESHOLD, limit=5)

        # 추출된 상위 개념 용어가 실제 위키 개념 페이지 제목과 직접 일치하면 혼합 벡터에 묻히지 않도록 보강
        raw_terms = [
            re.sub(r"\([^)]*\)", "", part).strip().lower()
            for part in re.split(r"[,;/]", concepts_str)
        ]
        ordered_terms = [t for t in raw_terms if len(t) >= 2]
        term_rank = {t: r for r, t in enumerate(ordered_terms)}
        primary_concept_hits: list[tuple[int, str, float]] = []
        if ordered_terms:
            seen_c = {p for _, p, _ in c_hits}
            q_low = question.lower()
            for page_id, idx_c in FIRST_CHUNK.items():
                if page_id in NOINDEX_PAGES or KIND.get(page_id) != "concepts":
                    continue
                if allowed_subjects and not (PAGE_SUBJECTS.get(page_id, set()) & allowed_subjects):
                    continue
                title_clean = re.sub(r"\([^)]*\)", "", chunks[idx_c].get("title", page_id)).strip().lower()
                matched_term = page_id.lower() if page_id.lower() in term_rank else (title_clean if title_clean in term_rank else None)
                if matched_term is None:
                    continue
                sc_val = float(sc_c[idx_c])
                if sc_val < 0.45:
                    continue
                # 1순위 상위 원리 개념(질문에 직접 안 나온 숨은 원리 문서, 예: 스택·활성화 함수)은 별도 최상위 승격
                if term_rank[matched_term] == 0 and matched_term not in q_low:
                    primary_concept_hits.append((idx_c, page_id, max(sc_val, float(orig_scores[idx_c]))))
                if page_id not in seen_c:
                    c_hits.insert(0, (idx_c, page_id, sc_val))
                    seen_c.add(page_id)
            c_hits = c_hits[:5]

        _add_channel(c_hits, weight=1.35, tag="질의 확장")
        if primary_concept_hits:
            _add_channel(primary_concept_hits[:1], weight=4.5, tag="핵심 원리")

    if hyde_doc:
        sc_h = emb @ np.frombuffer(encode_passage(hyde_doc), dtype=np.float32)
        h_hits = _top_pages_from_scores(sc_h, eligible_idx, HYDE_SIMILARITY_THRESHOLD, limit=5)
        _add_channel(h_hits, weight=1.4, tag="HyDE 가상문서")

    # 과목 범위 최종 안전 가드
    if allowed_subjects:
        fused = {
            page: info for page, info in fused.items()
            if PAGE_SUBJECTS.get(page, set()) & allowed_subjects
        }
    if not fused:
        return [], ""

    # RRF 점수(+과목 전용 문서 소폭 우선) 기준 정렬 → 최대 6개 근거 선정
    def _sort_key(item: tuple[str, dict[str, Any]]) -> tuple[float, float]:
        page, info = item
        exclusive_bonus = (
            0.004 if (allowed_subjects and PAGE_SUBJECTS.get(page, set()).issubset(allowed_subjects)) else 0.0
        )
        return (info["rrf"] + exclusive_bonus, info["best_score"])

    ranked = sorted(fused.items(), key=_sort_key, reverse=True)[:MAX_RETRIEVED_SOURCES]
    sources = [
        source_from_score(info["idx"], info["best_score"], " · ".join(info["tags"]))
        for _, info in ranked
    ]
    context = "\n\n".join(
        f"[{idx}] ({s['title']}) {chunks[info['idx']]['text'][:CONTEXT_CHAR_LIMIT]}"
        for idx, ((_, info), s) in enumerate(zip(ranked, sources), 1)
    )
    return sources, context


QUERY_TRANSFORM_PROMPT = """너는 한국어 컴퓨터공학/학습 위키 RAG 검색 최적화 모듈이다.
이 위키는 사용자가 들은 컴퓨터공학·AI 강의(C·파이썬·자료구조·웹·모바일·데이터분석·딥러닝·컴퓨터비전·Git 등)를 정리한 것이다.
구어체·비유로 물어도 먼저 이 강의들의 개념으로 해석한다(예: "한 걸음 크기" = 학습률, "테두리" = 에지, "화면 전환" = 인텐트·라우팅).
사용자 질문(과 이전 대화)을 분석해 검색 신호를 JSON 객체 하나로 출력한다:
{
  "standalone": "이전 대화를 반영해, 대화 없이도 뜻이 통하도록 다시 쓴 질문 (이미 독립적이면 원 질문 그대로)",
  "intent": "explain | analogy | compare | related | overlap | frequent 중 하나",
  "subjects": ["질문에 이름이 나온 과목명 (없으면 빈 배열)"],
  "analogy_from": "intent가 analogy일 때 비유 재료로 쓸 이미 배운 개념 3~4개 (쉼표 구분, 아니면 빈 문자열)",
  "concepts": "질문에 직접 나오지 않은 근본 원리·자료구조·알고리즘·메커니즘 이름 3~5개 (한국어(영어) 쉼표 구분)",
  "queries": ["원리·메커니즘 관점으로 재작성한 검색 질의 1", "영문 전문 용어와 핵심 개념 중심 검색 질의 2"],
  "hyde": "위 concepts의 핵심 자료구조·원리가 왜 이 현상을 일으키는지 설명하는 위키 백과 문단 초안 (2~3문장, 140~280자)"
}
규칙:
- 반드시 위 키만 포함한 유효한 JSON만 출력한다. concepts·queries·hyde는 standalone 질문을 기준으로 쓴다.
- standalone: [이전 대화]가 없으면 원 질문을 글자 그대로 복사한다. "그거", "같이 학습할 내용", "예전에 배운 내용으로 대입해서 설명해줘"처럼 이전 대화의 주제를 가리키면 그 주제 이름을 넣어 다시 쓴다.
  여기서 "대입"은 대입 연산자가 아니라 "비유해서 설명"이라는 뜻이다.
- intent:
  - analogy: "A(과목·이미 배운 것)로 B를 설명해줘", "예전에 배운 내용으로 대입해서", "13살도 알아듣게 비유로" 같은 비유·쉬운 설명 요청
  - compare: 두 과목 이상을 비교하거나 과목 사이의 비슷한 내용을 묻는 질문
  - related: 어떤 주제와 같이 학습할 만한 내용, 연결된 개념 추천
  - overlap: 특정 주제 없이 "내 자료에서 겹치는/비슷한 설명"을 찾는 질문
  - frequent: 강의·자료에서 가장 많이 나오는 단어·개념을 묻는 질문
  - explain: 그 밖의 일반 개념·원리 질문
- analogy_from: 비유에 쓸 "이미 배운" 개념이다. 설명할 대상(예: 트랜스포머, 드롭아웃)이나 그 분야 용어를 넣지 않는다.
  과목이 지정되면(예: C언어) 그 과목의 기초 개념(예: 배열, 포인터, 구조체, 함수)을 넣는다.
  "예전에 배운 내용으로"처럼 과목 없이 이미 배운 것을 원하면 기초 과목(C프로그래밍·파이썬·자료구조) 개념 중 잘 맞는 것을 넣는다.
  "13살도 알게", "초등학생한테"처럼 일상 비유만 원하면 빈 문자열로 둔다.
- 질문이 학습·기술·전공 지식과 무관한 일상 잡담(예: 점심 메뉴 추천, 날씨, 인사 등)이면 억지로 개념을 만들지 말고 {"concepts": "", "queries": [], "hyde": ""}를 출력한다.
- concepts에는 질문에 이미 적힌 표면 단어(예: 함수 호출, 배열, 신경망 등)를 반복하지 말고, 정답이 되는 핵심 개념명(예: 스택, 활성화 함수, 이벤트 전파와 위임, 클로저, 해시 테이블)을 맨 앞에 적는다.
- queries는 정확히 2개, 원 질문과 다른 어휘와 핵심 원리 용어를 포함해 작성한다.
- hyde는 질문 문장을 그대로 되풀이하지 말고, 위 concepts의 구조적 원리(예: LIFO와 복귀 주소 push/pop, 비선형성 부여 등)를 중심으로 교과서처럼 서술한다."""


# 답변 문장 온도: 0.2에서는 같은 질문에 글자까지 거의 같은 답(유사도 0.89, 직전 답이 대화에 있으면 0.98)이 나왔다.
# 근거 검색(질의 변환)은 온도 0으로 두어 근거 문서는 그대로 유지하고 문장 표현만 다양하게 한다.
ANSWER_TEMPERATURE = 0.7
REPEAT_HINT = ("앞에서 같은 질문을 이미 했다. 앞 답변을 그대로 반복하지 말고, 다른 비유·예시·설명 순서로 다시 설명하고 "
               "앞에서 쓰지 않은 [근거]가 있으면 그것을 우선 활용한다.")


def _same_question(a: str, b: str) -> bool:
    norm = lambda t: re.sub(r"[\s?!.,~]+", "", t).lower()
    return bool(norm(a)) and norm(a) == norm(b)


INTENT_HINTS = {
    "analogy": "비유 요청이다. [비유 재료] 근거가 있으면 먼저 Markdown 표(이미 배운 개념 | 설명할 개념 | 왜 비슷한가)로 1:1 대응을 보여 준 뒤 설명한다. "
               "[비유 재료]가 없으면 13살도 알아듣게 일상 비유로 쉽게 설명하고, 비유마다 실제 개념 이름을 괄호로 붙인다.",
    "compare": "[위키 데이터]의 공통 개념과 내용이 비슷한 강의 쌍을 먼저 목록으로 보여 준 뒤, 근거 문서로 핵심 공통점을 설명한다.",
    "overlap": "[위키 데이터]에서 여러 과목에 함께 나오는 원리를 과목 이름과 함께 목록으로 정리한다.",
    "related": "같이 학습하면 좋은 개념을 3~5개 추천하고, 각각 왜 같이 보면 좋은지 한 줄씩 적는다.",
    "frequent": "[위키 데이터]의 언급 횟수 순위를 표(순위 | 용어 | 언급 횟수 | 과목)로 보여 주고, 이 수치는 위키 용어사전 용어의 언급 횟수 기준임을 밝힌다.",
}


def with_concept_hint(question: str, transform: dict[str, Any] | None) -> str:
    """질의 확장 용어와 질문 의도별 답변 방식을 답변 모델에 알려, 원리·비유·비교에 맞는 형태로 답하게 한다."""
    tx = transform or {}
    concepts = str(tx.get("concepts") or "").strip()
    notes = []
    if tx.get("standalone") and tx["standalone"] != question:
        notes.append(f"이전 대화를 반영한 질문: {tx['standalone']}")
    if concepts:
        notes.append(f"이 현상을 설명할 수 있는 상위 개념 후보: {concepts}. 이 중 [근거]에 있는 개념만 골라, 그 구조·원리를 이유로 먼저 답한다.")
    if tx.get("intent") in INTENT_HINTS:
        notes.append(INTENT_HINTS[tx["intent"]])
    if tx.get("repeat"):
        notes.append(REPEAT_HINT)
    return question + "".join(f"\n({n})" for n in notes)


INTENTS = {"explain", "analogy", "compare", "related", "overlap", "frequent"}


def _history_brief(history: list[HistoryMessage] | None) -> str:
    """변환 LLM이 후속 질문을 독립 질문으로 바꿀 수 있도록 최근 대화 2턴만 짧게 넘긴다."""
    recent = [m for m in (history or []) if m.content.strip()][-4:]
    if not recent:
        return ""
    lines = [f"{'사용자' if m.role == 'user' else '도우미'}: {m.content.strip()[:300]}" for m in recent]
    return "[이전 대화]\n" + "\n".join(lines) + "\n\n"


def resolve_subject_ids(names: list[str], question: str) -> list[str]:
    """과목 이름(표기가 조금 달라도, 예: 딥러닝응용프로그래밍 → 딥러닝프로그래밍)을 과목 id로 바꾼다."""
    labels = {re.sub(r"\s+", "", lab): sid for sid, lab in SUBJECT_LABELS.items()}
    found: list[str] = []
    q = re.sub(r"\s+", "", question)
    for key, sid in labels.items():
        if key in q and sid not in found:
            found.append(sid)
    for name in names:
        key = re.sub(r"\s+", "", name)
        # "프론트엔드"처럼 줄여 부른 이름은 포함 관계로, "딥러닝응용프로그래밍"처럼 조금 다른 이름은 유사도로 찾는다
        match = [k for k in labels if len(key) >= 2 and key in k][:1] or difflib.get_close_matches(key, list(labels), n=1, cutoff=0.7)
        if match and labels[match[0]] not in found:
            found.append(labels[match[0]])
    return found


def _similar_lecture_pairs(a: str, b: str, limit: int = 4) -> list[str]:
    pa = [p for p, sub in PAGE_SUBJECTS.items() if a in sub and KIND.get(p) == "courses" and p in FIRST_CHUNK]
    pb = [p for p, sub in PAGE_SUBJECTS.items() if b in sub and KIND.get(p) == "courses" and p in FIRST_CHUNK]
    if not pa or not pb:
        return []
    sim = emb[[FIRST_CHUNK[p] for p in pa]] @ emb[[FIRST_CHUNK[p] for p in pb]].T
    out = []
    for k in np.argsort(-sim, axis=None)[:limit]:
        i, j = np.unravel_index(k, sim.shape)
        out.append(f"{chunks[FIRST_CHUNK[pa[i]]]['title']} ↔ {chunks[FIRST_CHUNK[pb[j]]]['title']} (유사도 {sim[i, j]:.3f})")
    return out


def wiki_facts(intent: str, transform: dict[str, Any], question: str, sources: list[dict]) -> str:
    """비교·추천·겹침·빈도 질문은 임베딩 검색 대신 위키 구조 데이터(과목 연결, 다리 개념, 링크, 언급 횟수)로 답 재료를 만든다."""
    lines: list[str] = []
    bridges = data.get("bridges") or []
    if intent == "compare":
        sids = resolve_subject_ids(transform.get("subjects") or [], question)
        for x in range(len(sids)):
            for y in range(x + 1, len(sids)):
                a, b = sids[x], sids[y]
                la, lb = SUBJECT_LABELS.get(a, a), SUBJECT_LABELS.get(b, b)
                shared = sorted(
                    chunks[FIRST_CHUNK[p]]["title"] for p, sub in PAGE_SUBJECTS.items()
                    if KIND.get(p) == "concepts" and a in sub and b in sub and p in FIRST_CHUNK
                )
                lines.append(f"- {la} ∩ {lb} 공통 개념 {len(shared)}개: {', '.join(shared) or '없음'}")
                for br in bridges:
                    subs = set().union(*(PAGE_SUBJECTS.get(pg, set()) for pg in (br.get("fromPages") or []) + (br.get("toPages") or [])))
                    if a in subs and b in subs:
                        lines.append(f"- {la}·{lb}를 잇는 다리 개념: {br['from']} → {br['to']}: {br['why']}")
                pairs = _similar_lecture_pairs(a, b)
                if pairs:
                    lines.append(f"- {la} ↔ {lb} 내용이 가장 비슷한 강의 쌍: " + " / ".join(pairs))
    elif intent == "related" and sources:
        anchor = sources[0]["page"]
        near = sorted(chunks[FIRST_CHUNK[p]]["title"] for p in NBR.get(anchor, ()) if KIND.get(p) == "concepts" and p in FIRST_CHUNK)
        lines.append(f"- '{sources[0]['title']}'와 위키 링크로 이어진 개념: {', '.join(near[:12]) or '없음'}")
        for br in bridges:
            if anchor in (br.get("fromPages") or []) + (br.get("toPages") or []):
                lines.append(f"- 과목 사이 다리: {br['from']} → {br['to']}: {br['why']}")
    elif intent == "overlap":
        for br in bridges[:10]:
            lines.append(f"- 같은 원리가 여러 과목에 나옴: {br['from']} → {br['to']}: {br['why']}")
        top = sorted((l for l in data.get("subjectLinks") or [] if l.get("concepts")), key=lambda l: -len(l["concepts"]))[:6]
        for l in top:
            lines.append(f"- {SUBJECT_LABELS.get(l['source'], l['source'])} ↔ {SUBJECT_LABELS.get(l['target'], l['target'])} 공통 개념: {', '.join(l['concepts'])}")
    elif intent == "frequent":
        words = sorted(data.get("words") or [], key=lambda w: -int(w.get("mentions") or 0))[:15]
        for w in words:
            lines.append(f"- {w['id']}: 위키 전체 언급 {w.get('mentions', 0)}회, 등장 문서 {w.get('pageHits', 0)}개 ({w.get('courses', '')})")
    return ("[위키 데이터]\n" + "\n".join(lines)) if lines else ""


def analogy_material(transform: dict[str, Any], taken: set[str], limit: int = 3) -> list[tuple[int, float]]:
    """비유 재료 개념(예: C의 배열·포인터·구조체·함수)마다 가장 가까운 개념 문서를 하나씩 고른다."""
    out: list[tuple[int, float]] = []
    for term in re.split(r"[,;/]", str(transform.get("analogy_from") or "")):
        term = re.sub(r"\([^)]*\)", "", term).strip()
        if len(term) < 2:
            continue
        sc = emb @ np.frombuffer(encode_query(term), dtype=np.float32)
        hits = _top_pages_from_scores(sc, None, MISSING_SCORE_THRESHOLD, limit=1)
        if hits and hits[0][1] not in taken and KIND.get(hits[0][1]) == "concepts":
            taken.add(hits[0][1])
            out.append((hits[0][0], hits[0][2]))
        if len(out) >= limit:
            break
    return out


def suggest_topics(question: str, limit: int = 3) -> list[str]:
    sc = emb @ np.frombuffer(encode_query(question.strip()), dtype=np.float32)
    cands = [(float(sc[i]), chunks[i]["title"]) for p, i in FIRST_CHUNK.items() if KIND.get(p) == "concepts" and p not in NOINDEX_PAGES]
    return [t for s, t in sorted(cands, reverse=True)[:limit] if s >= 0.45]


async def prepare_answer(req: "Ask", request: Request) -> tuple[Any, str, dict[str, Any], list[dict], str]:
    """질의 변환 → (의도별) 검색 · 위키 데이터 · 비유 재료를 모아 답변 근거를 만든다. /api/ask와 스트리밍이 함께 쓴다."""
    client, model_name = resolve_llm_config(request)
    transform = await transform_query(client, model_name, req.question, req.subjects, req.history)
    # 독립 질문 재작성은 이전 대화가 있을 때만 쓴다 (이력 없는 질문을 바꿔 쓰면 원래 검색어가 약해진다: 0.573 → 0.488)
    retrieval_q = (req.history and transform.get("standalone")) or build_retrieval_query(req.question, req.history)
    intent = transform.get("intent", "explain")
    transform["repeat"] = any(m.role == "user" and _same_question(m.content, req.question) for m in req.history)
    if intent == "overlap" and len(resolve_subject_ids(transform.get("subjects") or [], req.question)) >= 2:
        intent = transform["intent"] = "compare"  # 과목을 둘 이상 짚은 "겹치는 내용" 질문은 과목 비교로 답한다
    sources: list[dict] = []
    context = ""
    if intent not in ("overlap", "frequent"):  # 주제 없는 메타 질문은 문서 검색이 엉뚱한 문서만 끌어온다
        sources, context = await asyncio.to_thread(retrieve, retrieval_q, req.subjects, transform)
    if intent == "analogy":
        extra = await asyncio.to_thread(analogy_material, transform, {s["page"] for s in sources})
        for i, sc in extra:
            src = source_from_score(i, sc, "비유 재료")
            sources.append(src)
            context += f"\n\n[{len(sources)}] [비유 재료] ({src['title']}) {chunks[i]['text'][:CONTEXT_CHAR_LIMIT]}"
    facts = await asyncio.to_thread(wiki_facts, intent, transform, retrieval_q, sources)
    if facts:
        context = f"{facts}\n\n{context}".strip()
    return client, model_name, transform, sources, context


async def transform_query(
    client: Any,
    model_name: str,
    question: str,
    subjects: list[str] | None = None,
    history: list[HistoryMessage] | None = None,
) -> dict[str, Any]:
    """단일 LLM 호출로 상위 개념 확장(Step-Back) + 다중 쿼리(Multi-Query) + HyDE 가상 문서를 한 번에 생성한다.
    API 키 미설정이나 호출 실패 시 빈 변환 결과를 반환해 원본 검색으로 안전하게 폴백한다."""
    empty: dict[str, Any] = {"concepts": "", "queries": [], "hyde": "", "standalone": "", "intent": "explain", "subjects": [], "analogy_from": ""}
    if client is None:
        return empty
    scope_hint = ""
    if subjects:
        labels = ", ".join(SUBJECT_LABELS.get(s, s) for s in subjects)
        scope_hint = f"[검색 범위 과목: {labels}] — 반드시 이 과목 범위의 개념과 용어로만 작성하세요.\n\n"
    try:
        kwargs: dict[str, Any] = {
            "model": model_name,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": QUERY_TRANSFORM_PROMPT},
                {"role": "user", "content": f"{scope_hint}{_history_brief(history)}질문: {question}"},
            ],
        }
        if supports_temperature(model_name):
            kwargs["temperature"] = 0
        res = await client.chat.completions.create(**kwargs)
        raw = (res.choices[0].message.content or "").strip()
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return empty
        concepts = str(parsed.get("concepts") or "").strip()[:300]
        raw_qs = parsed.get("queries")
        queries = [str(q).strip()[:200] for q in raw_qs if str(q).strip()][:2] if isinstance(raw_qs, list) else []
        hyde = str(parsed.get("hyde") or "").strip()[:500]
        intent = str(parsed.get("intent") or "explain").strip().lower()
        raw_subj = parsed.get("subjects")
        return {
            "concepts": concepts,
            "queries": queries,
            "hyde": hyde,
            "standalone": str(parsed.get("standalone") or "").strip()[:300],
            "intent": intent if intent in INTENTS else "explain",
            "subjects": [str(x).strip()[:40] for x in raw_subj if str(x).strip()][:4] if isinstance(raw_subj, list) else [],
            "analogy_from": str(parsed.get("analogy_from") or "").strip()[:200],
        }
    except Exception:
        return empty


def sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


app = FastAPI()


@app.get("/api/health")
def health():
    return {"chunks": len(chunks), "device": DEVICE, "llm": bool(os.getenv("OPENAI_API_KEY"))}


@app.get("/api/wiki/data")
async def get_wiki_data():
    """현재 활성 워크스페이스의 그래프·용어사전·임베딩 좌표 JSON을 반환한다 (public/에 의존하지 않음)."""
    active = get_active_wiki_dir()
    status = await asyncio.to_thread(_workspace_status, active)
    meta = {
        **(data.get("workspaceMeta") or {}),
        "wikiDir": status["wikiDir"],
        "workspaceId": status["workspaceId"],
        "name": status["name"],
        "mdCount": status["mdCount"],
        "folderCount": status["folderCount"],
        "folders": status["folders"],
        "isStale": status["isStale"],
    }
    return {**data, "workspaceMeta": meta}


@app.get("/api/wiki/body")
async def get_wiki_body(id: str):
    """원본 위키 마크다운 파일에서 frontmatter를 제거한 본문을 직접 읽어 반환한다."""
    node = next((n for n in data["nodes"] if n["id"] == id), None)
    if node is None:
        raise HTTPException(status_code=404, detail=f"문서를 찾을 수 없습니다: {id}")

    def _read_body() -> str | None:
        active = get_active_wiki_dir().expanduser().resolve()
        rel_p = node.get("relPath")
        if rel_p and active.is_dir():
            exact = (active / rel_p).resolve()
            if exact.is_relative_to(active) and exact.is_file():
                _, body = strip_frontmatter(exact.read_text(encoding="utf-8", errors="replace"))
                return body
        if active.is_dir():
            candidate = next(active.rglob(f"{Path(id).name}.md"), None)
            if candidate and candidate.is_file():
                _, body = strip_frontmatter(candidate.read_text(encoding="utf-8", errors="replace"))
                return body
        body_idx = node.get("bodyIdx")
        if body_idx is not None:
            fallback = ROOT / "public" / "bodies" / f"{body_idx}.md"
            if fallback.is_file():
                return fallback.read_text(encoding="utf-8", errors="replace")
        return None

    text = await asyncio.to_thread(_read_body)
    if text is None:
        raise HTTPException(status_code=404, detail=f"본문 파일을 찾을 수 없습니다: {id}")
    return PlainTextResponse(text, media_type="text/markdown; charset=utf-8")


def _empty_sources_message(subjects: list[str] | None, question: str = "") -> str:
    if subjects:
        labels = ", ".join(SUBJECT_LABELS.get(s, s) for s in subjects)
        return (
            f"**질문 분야**: {labels}\n\n"
            f"**답**: 선택한 과목 범위(**{labels}**)에서 질문과 관련된 위키 근거 문서를 찾지 못했습니다. "
            "다른 과목을 선택하거나 질문 범위를 '전체 과목'으로 변경해 다시 질문해 보세요."
        )
    topics = suggest_topics(question) if question else []
    if topics:
        return ("**답**: 현재 위키에서 질문과 딱 맞는 근거 문서를 찾지 못했습니다.\n\n"
                f"이런 주제로 물어보면 찾을 수 있어요: {', '.join(topics)}. 과목 이름이나 개념 이름을 넣어 다시 물어봐 주세요.")
    return "**답**: 현재 위키에서 질문과 유사한 근거 문서를 찾지 못했습니다. 과목 이름이나 개념 이름을 넣어 다시 물어봐 주세요."


@app.post("/api/ask")
async def ask(req: Ask, request: Request):
    client, model_name, transform, sources, context = await prepare_answer(req, request)
    if not context:
        return {
            "answer": _empty_sources_message(req.subjects, req.question),
            "sources": [],
            "model": model_name if client else None,
            "missingInWiki": True,
        }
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
            "messages": build_chat_messages(with_concept_hint(req.question, transform), context, req.history, req.subjects),
        }
        if supports_temperature(model_name):
            ask_kwargs["temperature"] = ANSWER_TEMPERATURE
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
        "missingInWiki": not context.startswith("[위키 데이터]") and is_missing_in_wiki(req.question, sources, answer),
    }


@app.post("/api/ask/stream")
async def ask_stream(req: Ask, request: Request):
    client, model_name, transform, sources, context = await prepare_answer(req, request)

    async def gen():
        yield sse_event("sources", {"sources": sources, "model": model_name if client else None})
        if not context:
            yield sse_event("delta", {"text": _empty_sources_message(req.subjects, req.question)})
            yield sse_event("done", {"missingInWiki": True})
            return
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
                "messages": build_chat_messages(with_concept_hint(req.question, transform), context, req.history, req.subjects),
            }
            if supports_temperature(model_name):
                stream_kwargs["temperature"] = ANSWER_TEMPERATURE
            stream = await client.chat.completions.create(**stream_kwargs)
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    full_answer += delta
                    yield sse_event("delta", {"text": delta})
            yield sse_event("done", {"missingInWiki": not context.startswith("[위키 데이터]") and is_missing_in_wiki(req.question, sources, full_answer)})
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
    global data, chunks, emb, FIRST_CHUNK, NBR, KIND, PAGE_SUBJECTS, SUBJECT_LABELS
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
    PAGE_SUBJECTS = {n["id"]: set(n.get("subjects", [])) for n in data["nodes"]}
    SUBJECT_LABELS = {s["id"]: s["label"] for s in data.get("subjects", [])}
    encode_query.cache_clear()
    encode_passage.cache_clear()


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
        store_dir = get_workspace_store_dir(get_active_wiki_dir())
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / "data.json").write_text(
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
    force: bool = False


class WorkspaceReindexReq(BaseModel):
    force: bool = False


class WorkspaceRemoveReq(BaseModel):
    wikiDir: str = Field(..., min_length=1, max_length=500)


def _workspace_status(wiki_dir: Path, include_list: bool = False) -> dict:
    resolved = wiki_dir.expanduser().resolve()
    exists = resolved.is_dir()
    fp = compute_workspace_fingerprint(resolved) if exists else {
        "fingerprint": "",
        "mdCount": 0,
        "folderCount": 0,
        "folders": [],
    }
    indexed_fp = ""
    meta = data.get("workspaceMeta") if isinstance(data, dict) else None
    if isinstance(meta, dict) and meta.get("workspaceId") == get_workspace_id(resolved):
        indexed_fp = str(meta.get("fingerprint") or "")
    else:
        store_dp = get_workspace_store_dir(resolved) / "data.json"
        if store_dp.is_file():
            try:
                stored_meta = json.loads(store_dp.read_text(encoding="utf-8")).get("workspaceMeta") or {}
                indexed_fp = str(stored_meta.get("fingerprint") or "")
            except Exception:
                indexed_fp = ""

    out = {
        "wikiDir": str(resolved),
        "workspaceId": get_workspace_id(resolved),
        "name": resolved.name or str(resolved),
        "defaultDir": str(DEFAULT_WIKI_DIR),
        "exists": exists,
        "mdCount": fp["mdCount"],
        "folderCount": fp["folderCount"],
        "folders": fp["folders"],
        "fingerprint": fp["fingerprint"],
        "indexedFingerprint": indexed_fp,
        "isStale": bool(exists and fp["fingerprint"] != indexed_fp),
    }
    if include_list:
        out["workspaces"] = list_registered_workspaces()
    return out


@app.get("/api/workspace")
async def get_workspace():
    return await asyncio.to_thread(_workspace_status, get_active_wiki_dir(), True)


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


def _activate_workspace_sync(target: Path, force: bool = False) -> tuple[dict, list[dict], np.ndarray, bool]:
    """워크스페이스 전환 시 파일·폴더 지문이 캐시와 같으면 즉시 로드하고, 변경되었으면 증분 재색인한다."""
    saved = set_active_wiki_dir(str(target))
    if not force:
        live = compute_workspace_fingerprint(saved)
        cached = _load_store_files(saved)
        if cached is not None:
            c_data, c_chunks, c_emb = cached
            c_fp = str((c_data.get("workspaceMeta") or {}).get("fingerprint") or "")
            if c_fp and c_fp == live["fingerprint"]:
                # 활성 index/ 미러도 함께 동기화
                idx_dir = ROOT / "index"
                idx_dir.mkdir(exist_ok=True)
                np.save(idx_dir / "embeddings.npy", c_emb)
                (idx_dir / "chunks.json").write_text(json.dumps(c_chunks, ensure_ascii=False), encoding="utf-8")
                return c_data, c_chunks, c_emb, True

    new_data, new_chunks, new_emb = _rebuild_workspace_pipeline(saved, force=force)
    return new_data, new_chunks, new_emb, False


@app.post("/api/workspace/select")
async def select_workspace(req: WorkspaceSelectReq):
    target = resolve_wiki_root(Path(req.wikiDir))
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=400, detail=f"폴더를 찾을 수 없습니다: {target}")

    async with _ingest_lock:
        try:
            new_data, new_chunks, new_emb, from_cache = await asyncio.to_thread(
                _activate_workspace_sync, target, req.force
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        _rebuild_graph_index(new_data, new_chunks, new_emb)

    status = await asyncio.to_thread(_workspace_status, target, True)
    return {
        **status,
        "fromCache": from_cache,
        "nodes": len(new_data["nodes"]),
        "edges": len(new_data["edges"]),
        "chunks": len(new_chunks),
    }


@app.post("/api/workspace/reindex")
async def reindex_workspace(req: WorkspaceReindexReq):
    """현재 활성 위키 폴더의 파일·하위 폴더 변경 사항을 즉시 재색인한다."""
    target = get_active_wiki_dir().expanduser().resolve()
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=400, detail=f"활성 폴더를 찾을 수 없습니다: {target}")

    async with _ingest_lock:
        try:
            new_data, new_chunks, new_emb = await asyncio.to_thread(
                _rebuild_workspace_pipeline, target, req.force
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        _rebuild_graph_index(new_data, new_chunks, new_emb)

    status = await asyncio.to_thread(_workspace_status, target, True)
    return {
        **status,
        "fromCache": False,
        "nodes": len(new_data["nodes"]),
        "edges": len(new_data["edges"]),
        "chunks": len(new_chunks),
    }


@app.post("/api/workspace/remove")
async def remove_workspace(req: WorkspaceRemoveReq):
    """등록된 워크스페이스 목록에서 항목을 제거한다 (로컬 폴더는 유지)."""
    workspaces = await asyncio.to_thread(remove_registered_workspace, req.wikiDir)
    return {"workspaces": workspaces}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
