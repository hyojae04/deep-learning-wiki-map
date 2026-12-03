"""새 PDF 파일을 읽어 위키 마크다운으로 정리하고, 기존 위키 개념과의 연관성을 찾아
그래프(public/data.json + public/bodies/)와 RAG 색인(index/)에 즉시 반영한다.

CLI 실행:
  .venv/bin/python scripts/ingest_pdf.py <PDF 경로> [--subject 2-2_딥러닝프로그래밍] [--kind concepts] [--title 제목]
"""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from dotenv import load_dotenv
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import torch

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from workspace_util import (  # noqa: E402
    SIMILARITY_THRESHOLD,
    WORKSPACE_CONFIG,
    compute_workspace_fingerprint,
    format_passage,
    format_query,
    get_active_wiki_dir,
    get_default_wiki_dir,
    get_embedding_model_name,
    get_workspace_cache_dir,
    get_workspace_id,
    get_workspace_store_dir,
    set_active_wiki_dir,
)

load_dotenv(ROOT / ".env")

DEFAULT_WIKI_DIR = get_default_wiki_dir()

MODEL_NAME = get_embedding_model_name()
LINK_RE = re.compile(r"\[\[([^\]|#]*)(?:#[^\]|]*)?(?:\\?\|[^\]]*)?\]\]")
WIKILINK_TEXT_RE = re.compile(r"\[\[([^\]|#]*)(?:#[^\]|]*)?(?:\\?\|([^\]]*))?\]\]")


def supports_temperature(model_name: str) -> bool:
    """o1/o3/o4/gpt-5 계열 추론 모델은 temperature 파라미터를 제한하므로 제외한다."""
    low = (model_name or "").strip().lower()
    return not low.startswith(("o1", "o3", "o4", "gpt-5"))


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def extract_pdf_text(pdf_bytes: bytes) -> tuple[str, int]:
    """PDF 바이트에서 페이지별 텍스트를 추출한다."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, 1):
        raw = page.extract_text() or ""
        cleaned = re.sub(r"[ \t]+", " ", raw)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if cleaned:
            pages.append(f"[p.{idx}]\n{cleaned}")
    full_text = "\n\n".join(pages).strip()
    if not full_text:
        raise ValueError("PDF에서 추출 가능한 텍스트가 없습니다 (스캔 이미지 PDF일 수 있습니다).")
    return full_text, len(reader.pages)


def sample_text(text: str, max_len: int = 12000) -> str:
    """긴 PDF 텍스트를 앞·중간·끝에서 균형 있게 샘플링한다."""
    if len(text) <= max_len:
        return text
    part = max_len // 3
    mid_start = max(part, (len(text) - part) // 2)
    return (
        text[:part]
        + "\n\n...(중략)...\n\n"
        + text[mid_start : mid_start + part]
        + "\n\n...(중략)...\n\n"
        + text[-part:]
    )


def find_related_concepts(
    pdf_text: str,
    title_hint: str,
    model: SentenceTransformer,
    emb: np.ndarray,
    chunks: list[dict],
    data: dict,
    top_k: int = 8,
) -> tuple[list[dict], list[str]]:
    """새 PDF 내용과 기존 위키 청크를 임베딩 유사도 + 키워드 매칭으로 비교해 연관 개념과 추천 과목을 찾는다."""
    # 문서 전체를 대표하는 최대 5개 구간을 균등 샘플링해 평균 쿼리 벡터 생성
    excerpts: list[str] = []
    n_chars = len(pdf_text)
    if n_chars <= 1000:
        excerpts.append(f"{title_hint}\n{pdf_text}")
    else:
        n_samples = min(5, max(2, n_chars // 1500))
        step = max(1, (n_chars - 800) // max(1, n_samples - 1))
        for i in range(n_samples):
            s = min(i * step, max(0, n_chars - 800))
            excerpts.append(f"{title_hint}\n{pdf_text[s:s + 800]}")

    with torch.inference_mode():
        vecs = model.encode([format_query(ex, MODEL_NAME) for ex in excerpts], normalize_embeddings=True).astype(np.float32)
    q = vecs.mean(axis=0)
    norm = float(np.linalg.norm(q))
    if norm > 0:
        q = q / norm

    if len(chunks) == 0 or emb.shape[0] == 0:
        return [], []
    scores = emb @ q
    by_id = {n["id"]: n for n in data["nodes"]}
    first_snippet: dict[str, str] = {}
    best_score_by_page: dict[str, float] = {}

    for i, c in enumerate(chunks):
        page = c["page"]
        sec = c.get("section", "")
        if page not in first_snippet:
            first_snippet[page] = c["text"][:220].replace("\n", " ")
        # 출처/참고 섹션은 연관성 비교에서 제외
        if "출처" in sec or "참고" in sec:
            continue
        sc = float(scores[i])
        if sc > best_score_by_page.get(page, -1.0):
            best_score_by_page[page] = sc

    # 본문에 직접 등장하는 기존 개념명에도 가산점 부여 (RAG와 동일한 유사도 임계값 0.50 미만은 제외)
    lower_pdf = pdf_text.lower()
    candidates: list[dict] = []
    for page_id, sc in best_score_by_page.items():
        if sc < SIMILARITY_THRESHOLD:
            continue
        node = by_id.get(page_id)
        if not node:
            continue
        title = node["title"]
        keyword_hit = len(page_id) >= 2 and (page_id.lower() in lower_pdf or title.lower() in lower_pdf)
        bonus = 0.04 if keyword_hit else 0.0
        kind_bonus = 0.02 if node["kind"] == "concepts" else 0.0
        candidates.append({
            "id": page_id,
            "title": title,
            "kind": node["kind"],
            "subjects": node.get("subjects", []),
            "score": round(sc, 3),
            "rank_score": sc + bonus + kind_bonus,
            "via": "임베딩 + 키워드" if keyword_hit else "임베딩 유사도",
            "snippet": first_snippet.get(page_id, ""),
        })

    candidates.sort(key=lambda x: -x["rank_score"])
    top_related = candidates[:top_k]

    # 상위 연관 개념들이 속한 과목 빈도로 과목 자동 추론
    subj_counter: Counter[str] = Counter()
    for item in top_related[:6]:
        for s in item["subjects"]:
            subj_counter[s] += item["rank_score"]
    inferred_subjects = [s for s, _ in subj_counter.most_common(2)]
    return top_related, inferred_subjects


WIKI_SYSTEM_PROMPT = """너는 컴퓨터공학 개인 위키(LLM Wiki) 편집자다.
사용자가 새로 올린 PDF 텍스트를 읽고, 기존 위키 스타일에 맞는 한국어 마크다운 위키 문서로 정리한다.

규칙:
1. 반드시 아래 8개 목차 구조를 모두 빠짐없이 따른다:
# <핵심 제목>

## 1. 한 줄 정의
(핵심 개념을 한두 문장으로 명확히 요약)

## 2. 쉬운 비유
(일상적·직관적인 비유로 개념을 쉽게 설명)

## 3. 원리
(PDF의 핵심 개념과 동작 원리를 계층 불릿으로 구조화)

## 4. 왜 필요한가
(이 개념·기술이 등장한 배경과 해결하는 문제)

## 5. 한계
(단점·트레이드오프, 그래서 다음에 무엇이 나왔나)

## 6. 코드에서는
(PDF의 실습 코드에서 이 개념에 해당하는 부분. 코드가 없으면 "- PDF에 관련 코드 없음")

## 7. 관련 개념
(아래 [기존 연관 위키 후보] 중 실제로 의미 있게 연결되는 항목만 골라 반드시 `[[페이지ID]]` 형식으로 링크하고, 어떤 원리나 맥락으로 이어지는지 1문장씩 설명한다)

## 8. 출처
- 업로드 PDF: <파일명>

2. PDF에 없는 사실을 지어내지 않되, 비유나 한계처럼 PDF에 직접 적히지 않은 항목은 본문 맥락에 맞게 간결히 보완한다.
3. `[[페이지ID]]`는 반드시 [기존 연관 위키 후보]에 제시된 정확한 ID만 사용한다."""


# 사서 매뉴얼(study-wiki/CLAUDE.md) 방식: PDF → 핵심 개념 분해 → 기존 개념 보강 / 새 개념 생성
MAX_CONCEPTS_PER_PDF = 10

CONCEPT_EXTRACT_PROMPT = """너는 컴퓨터공학 개인 위키 사서다. 강의 PDF의 한 구간을 읽고 이 구간의 핵심 개념을 뽑는다.
JSON 객체 하나만 출력한다: {"concepts": [{"name": "개념명", "tags": ["과목명", "분야"], "notes": "이 구간에서 이 개념에 대해 말하는 핵심 내용(정의·원리·수식과 기호 의미·코드)을 불릿으로"}]}
규칙:
- 개념은 최대 6개. 강의 목차·인사말·과제 안내는 개념이 아니다.
- [기존 개념 목록]에 같은 개념이 있으면 name은 그 이름을 글자 그대로 쓴다.
- notes에는 PDF에 적힌 사실만 쓴다."""

CONCEPT_AUGMENT_PROMPT = """너는 컴퓨터공학 개인 위키 사서다. [기존 문서]를 새 PDF 내용으로 보강한다.
기존 내용은 다시 쓰지 않는다. 새로 덧붙일 내용만, 덧붙일 섹션의 제목(기존 문서의 `## ` 제목과 글자 그대로 같게)과 함께 출력한다.
출력 형식 (마크다운만, 덧붙일 것이 없는 섹션은 생략):
## <기존 섹션 제목>
- 새 내용
규칙:
1. 기존 문서에 이미 있는 내용은 반복하지 않는다.
2. 기존 설명과 충돌하면 "⚠️ 충돌: <무엇이 어떻게 다른지>" 줄을 남긴다.
3. 출처 섹션에는 "- 업로드 PDF: <파일명>" 한 줄을 덧붙인다.
4. `[[페이지ID]]`는 [기존 연관 위키 후보]에 제시된 정확한 ID만 사용한다."""


QUERY_WIKI_SYSTEM_PROMPT = """너는 컴퓨터공학 개인 위키(LLM Wiki) 편집자다.
기존 위키에 없는 개념이나 질의에 대해, 학습용 위키 문서를 한국어 마크다운으로 새로 작성한다.

규칙:
1. 반드시 아래 8개 목차 구조를 모두 빠짐없이 따른다:
# <핵심 개념 제목>

## 1. 한 줄 정의
(핵심 개념을 한두 문장으로 명확히 요약)

## 2. 쉬운 비유
(일상적·직관적인 비유로 초보자도 이해하기 쉽게 설명)

## 3. 원리
(핵심 동작 원리·구조·수식이나 단계를 계층 불릿으로 정리)

## 4. 왜 필요한가
(이 개념이 해결하는 문제와 등장 배경)

## 5. 활용
(실무·학문·알고리즘에서의 구체적 활용 사례)

## 6. 한계
(단점, 트레이드오프, 적용 시 주의할 점)

## 7. 관련 개념
(아래 [기존 연관 위키 후보] 중 실제로 의미 있게 연결되는 항목만 골라 반드시 `[[페이지ID]]` 형식으로 링크하고, 어떤 원리나 맥락으로 이어지는지 1문장씩 설명한다)

## 8. 출처
- 사용자 질의 기반 생성: <질문>

2. 정확하고 검증된 컴퓨터공학 지식을 바탕으로 작성한다.
3. `[[페이지ID]]`는 반드시 [기존 연관 위키 후보]에 제시된 정확한 ID만 사용한다."""


def fallback_markdown(title: str, filename: str, pdf_text: str, related: list[dict]) -> str:
    """OPENAI_API_KEY가 없거나 LLM 호출이 실패했을 때 8개 목차로 규칙 기반 위키 마크다운을 구성한다."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", pdf_text) if len(p.strip()) > 20]
    first_def = paragraphs[0].replace("\n", " ")[:240] if paragraphs else f"{title}에 대한 PDF 정리 문서다."
    body_bullets = "\n".join(f"- {p.replace(chr(10), ' ')[:300]}" for p in paragraphs[:10]) or f"- {first_def}"
    rel_lines = "\n".join(
        f"- [[{r['id']}]] ({r['title']}, 유사도 {r['score']} · {r['via']}): {r['snippet'][:120]}"
        for r in related[:6]
    ) or "- 연관된 기존 개념이 아직 없습니다."
    return (
        f"# {title}\n\n"
        f"## 1. 한 줄 정의\n{first_def}\n\n"
        f"## 2. 쉬운 비유\n(LLM 미연결로 자동 비유 생략 — OPENAI_API_KEY 설정 시 자동 생성됩니다)\n\n"
        f"## 3. 원리\n{body_bullets}\n\n"
        f"## 4. 왜 필요한가\n- `{filename}`에서 다루는 핵심 문제를 해결하기 위해 필요하다.\n\n"
        f"## 5. 한계\n- PDF 원문 및 추가 학습을 통해 적용 조건과 한계를 함께 검토해야 한다.\n\n"
        f"## 6. 코드에서는\n- PDF에 관련 코드 없음\n\n"
        f"## 7. 관련 개념\n{rel_lines}\n\n"
        f"## 8. 출처\n- 업로드 PDF: `{filename}`\n"
    )


def fallback_query_markdown(title: str, question: str, related: list[dict]) -> str:
    """OPENAI_API_KEY가 없을 때 질의 기반 8개 목차 위키 초안을 생성한다."""
    rel_lines = "\n".join(
        f"- [[{r['id']}]] ({r['title']}, 유사도 {r['score']} · {r['via']}): {r['snippet'][:120]}"
        for r in related[:6]
    ) or "- 연관된 기존 개념이 아직 없습니다."
    return (
        f"# {title}\n\n"
        f"## 1. 한 줄 정의\n'{question}'에 대해 새로 추가된 위키 항목입니다. (OPENAI_API_KEY 설정 시 상세 정의가 자동 생성됩니다.)\n\n"
        f"## 2. 쉬운 비유\n- 추후 보완 예정\n\n"
        f"## 3. 원리\n- 질의: {question}\n\n"
        f"## 4. 왜 필요한가\n- 기존 위키에 없던 개념을 학습 맥락에 연결하기 위해 추가됨.\n\n"
        f"## 5. 활용\n- 관련 개념과 함께 학습·응용 가능\n\n"
        f"## 6. 한계\n- LLM 미연결 상태에서 생성된 초안이므로 내용 보강이 필요함.\n\n"
        f"## 7. 관련 개념\n{rel_lines}\n\n"
        f"## 8. 출처\n- 사용자 질의 기반 생성: `{question}`\n"
    )


async def generate_query_wiki_markdown_async(
    question: str,
    title_hint: str,
    related: list[dict],
    client: Any,
    model_name: str | None = None,
) -> tuple[str, bool, str | None]:
    """문서 없이 사용자 질의만으로 8개 목차 위키 마크다운을 생성한다."""
    if client is None:
        return fallback_query_markdown(title_hint, question, related), False, "OPENAI_API_KEY 미설정으로 기본 초안을 생성했습니다."

    related_block = "\n".join(
        f"- ID: `{r['id']}` | 제목: {r['title']} | 유사도: {r['score']} | 요약: {r['snippet'][:160]}"
        for r in related
    )
    user_prompt = (
        f"[사용자 질의] {question}\n"
        f"[제목 힌트] {title_hint}\n\n"
        f"[기존 연관 위키 후보]\n{related_block}"
    )
    try:
        resolved_model = (model_name or "").strip() or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": QUERY_WIKI_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if supports_temperature(resolved_model):
            kwargs["temperature"] = 0.25
        res = await client.chat.completions.create(**kwargs)
        md = (res.choices[0].message.content or "").strip()
        if not md.startswith("# "):
            md = f"# {title_hint}\n\n{md}"
        return md, True, None
    except Exception as e:
        return fallback_query_markdown(title_hint, question, related), False, f"LLM 생성 실패({e})로 기본 초안을 생성했습니다."


def generate_wiki_markdown_sync(
    title_hint: str,
    filename: str,
    pdf_text: str,
    related: list[dict],
) -> tuple[str, bool, str | None]:
    """OpenAI 모델(동기)로 위키 마크다운을 생성한다. 키가 없으면 폴백을 반환한다."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return fallback_markdown(title_hint, filename, pdf_text, related), False, "OPENAI_API_KEY 미설정으로 규칙 기반 정리를 사용했습니다."

    related_block = "\n".join(
        f"- ID: `{r['id']}` | 제목: {r['title']} | 유사도: {r['score']} | 요약: {r['snippet'][:160]}"
        for r in related
    )
    user_prompt = (
        f"[파일명] {filename}\n"
        f"[제목 힌트] {title_hint}\n\n"
        f"[기존 연관 위키 후보]\n{related_block}\n\n"
        f"[PDF 본문]\n{sample_text(pdf_text)}"
    )
    try:
        from openai import OpenAI
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        res = OpenAI(api_key=key).chat.completions.create(
            model=model_name,
            temperature=0.2,
            messages=[
                {"role": "system", "content": WIKI_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        md = (res.choices[0].message.content or "").strip()
        if not md.startswith("# "):
            md = f"# {title_hint}\n\n{md}"
        return md, True, None
    except Exception as e:
        return fallback_markdown(title_hint, filename, pdf_text, related), False, f"LLM 정리 실패({e})로 규칙 기반 정리를 사용했습니다."


async def generate_wiki_markdown_async(
    title_hint: str,
    filename: str,
    pdf_text: str,
    related: list[dict],
    client: Any,
    model_name: str | None = None,
) -> tuple[str, bool, str | None]:
    """FastAPI 비동기 서버에서 AsyncOpenAI 싱글턴을 재사용해 위키 마크다운을 생성한다."""
    if client is None:
        return fallback_markdown(title_hint, filename, pdf_text, related), False, "OPENAI_API_KEY 미설정으로 규칙 기반 정리를 사용했습니다."

    related_block = "\n".join(
        f"- ID: `{r['id']}` | 제목: {r['title']} | 유사도: {r['score']} | 요약: {r['snippet'][:160]}"
        for r in related
    )
    user_prompt = (
        f"[파일명] {filename}\n"
        f"[제목 힌트] {title_hint}\n\n"
        f"[기존 연관 위키 후보]\n{related_block}\n\n"
        f"[PDF 본문]\n{sample_text(pdf_text)}"
    )
    try:
        resolved_model = (model_name or "").strip() or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": WIKI_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if supports_temperature(resolved_model):
            kwargs["temperature"] = 0.2
        res = await client.chat.completions.create(**kwargs)
        md = (res.choices[0].message.content or "").strip()
        if not md.startswith("# "):
            md = f"# {title_hint}\n\n{md}"
        return md, True, None
    except Exception as e:
        return fallback_markdown(title_hint, filename, pdf_text, related), False, f"LLM 정리 실패({e})로 규칙 기반 정리를 사용했습니다."


def chunks_from_markdown(page_id: str, title: str, markdown: str) -> list[dict]:
    """생성된 위키 마크다운 전체(출처/참고 제외)를 문서당 1개 임베딩 단위로 구성한다."""
    kept_parts: list[str] = []
    for i, sec in enumerate(re.split(r"^## ", markdown, flags=re.M)):
        if i == 0:
            cleaned = re.sub(r"^# .*$", "", sec, count=1, flags=re.M).strip()
            if cleaned:
                kept_parts.append(cleaned)
        else:
            head, _, body = sec.partition("\n")
            sec_name = head.strip()
            if "출처" in sec_name or "참고" in sec_name:
                continue
            body_clean = body.strip()
            if body_clean:
                kept_parts.append(f"## {sec_name}\n{body_clean}")
    full_body = WIKILINK_TEXT_RE.sub(lambda m: m.group(2) or m.group(1), "\n\n".join(kept_parts)).strip()
    if len(full_body) < 20:
        return []
    doc_text = f"{title}\n\n{full_body}"
    return [{
        "id": f"wiki:{page_id}#전체",
        "kind": "wiki",
        "page": page_id,
        "title": title,
        "section": "전체",
        "text": doc_text,
        "hash": text_hash(doc_text),
    }]


def make_subject_id(label: str, semester: str = "") -> str:
    """과목명과 학기(예: '2-2', '운영체제')로 위키 표준 과목 ID('2-2_운영체제')를 생성한다."""
    clean_label = re.sub(r'[\\/:*?"<>|#\[\]]+', "", label).strip()
    clean_label = re.sub(r"\s+", "_", clean_label)
    sem = semester.strip()
    if sem and sem != "기타":
        return f"{sem}_{clean_label}"
    return clean_label


def ensure_subject(data: dict, subject_id: str, label: str = "", semester: str = "") -> dict:
    """data['subjects']에 과목/카테고리가 없으면 새로 등록하고 해당 항목을 반환한다."""
    sid = subject_id.strip()
    for s in data["subjects"]:
        if s["id"] == sid:
            return s
    m_sem = re.match(r"^([12]-\d)_(.+)$", sid)
    resolved_sem = semester.strip() or (m_sem.group(1) if m_sem else "기타")
    resolved_label = label.strip() or (m_sem.group(2).replace("_", " ") if m_sem else sid.replace("_", " "))
    entry = {"id": sid, "label": resolved_label, "semester": resolved_sem, "pages": 0}
    data["subjects"].append(entry)
    return entry


def _refresh_workspace_meta(data: dict, active_wiki: Path) -> dict:
    """활성 위키 폴더의 최신 파일/폴더 지문(fingerprint)을 data['workspaceMeta']에 동기화한다."""
    wiki_root = active_wiki.expanduser().resolve()
    fp = compute_workspace_fingerprint(wiki_root)
    return {
        **data,
        "workspaceMeta": {
            "wikiDir": str(wiki_root),
            "workspaceId": get_workspace_id(wiki_root),
            "name": wiki_root.name or str(wiki_root),
            **fp,
        },
    }


def _save_workspace_data(data: dict, active_wiki: Path) -> Path:
    """앱 소스(public/)를 건드리지 않고 워크스페이스 독립 저장소(index/workspaces/<hash>/data.json)에 저장한다."""
    store_dir = get_workspace_store_dir(active_wiki)
    store_dir.mkdir(parents=True, exist_ok=True)
    out = store_dir / "data.json"
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return out


def commit_wiki_page(
    *,
    page_id: str,
    title: str,
    kind: str,
    subjects: list[str],
    markdown: str,
    related: list[dict],
    model: SentenceTransformer,
    data: dict,
    chunks: list[dict],
    emb: np.ndarray,
    source: str | None = "pdf",
    source_file: str | None = None,
    file_text: str | None = None,
    filename: str | None = None,
    wiki_path: Path | None = None,
    relayout: bool = True,
) -> tuple[dict, np.ndarray, list[dict], dict]:
    """생성된 위키 문서를 활성 위키 폴더와 워크스페이스 독립 저장소(index/workspaces/<hash>/)에 증분 반영한다.
    file_text: 위키 파일에 쓸 전체 텍스트(frontmatter 포함). 청크에는 markdown(본문)만 쓴다.
    source=None: 기존 페이지 보강이므로 노드의 출처 표시(source/summaryFile)를 바꾸지 않는다."""
    # 1. 현재 선택된 활성 위키 폴더에 마크다운 저장 (PDF는 <제목>_자료요약.md 형식으로 트래킹)
    safe_name = re.sub(r'[\\/:*?"<>|]+', "_", page_id).strip() or "untitled"
    summary_filename = filename or (f"{safe_name}_자료요약.md" if source == "pdf" else f"{safe_name}.md")
    file_text = file_text or markdown

    active_wiki = get_active_wiki_dir().expanduser().resolve()
    if wiki_path is not None:
        saved_path = wiki_path.expanduser().resolve()
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        saved_path.write_text(file_text, encoding="utf-8")
    else:
        local_wiki_dir = active_wiki / kind
        local_wiki_dir.mkdir(parents=True, exist_ok=True)
        saved_path = (local_wiki_dir / summary_filename).resolve()
        saved_path.write_text(file_text, encoding="utf-8")

    try:
        rel_path = saved_path.relative_to(active_wiki).as_posix()
        rel_parent = saved_path.parent.relative_to(active_wiki).as_posix()
        rel_parent = "" if rel_parent == "." else rel_parent
    except ValueError:
        rel_path = saved_path.name
        rel_parent = kind

    # 2. 노드 추가 또는 갱신
    nodes: list[dict] = list(data["nodes"])
    by_id = {n["id"]: n for n in nodes}

    valid_subject_ids = {s["id"] for s in data["subjects"]}
    for s in subjects:
        if s and s not in valid_subject_ids:
            ensure_subject(data, s)
            valid_subject_ids.add(s)
    subjects = [s for s in subjects if s in valid_subject_ids]
    years = {m.group(1) for s in subjects if (m := re.match(r"^([12])[-_]", s))}
    year = "both" if len(years) > 1 else (next(iter(years)) if years else "none")
    added_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if page_id in by_id:
        node = by_id[page_id]
        node["title"] = title
        node["kind"] = kind
        node["subjects"] = subjects
        node["year"] = year
        node["relPath"] = rel_path
        node["folder"] = rel_parent
        if source:
            node["source"] = source
            node["summaryFile"] = summary_filename
            if source_file:
                node["sourceFile"] = source_file
            node["addedAt"] = added_at
    else:
        node = {
            "id": page_id,
            "kind": kind,
            "title": title,
            "subjects": subjects,
            "degree": 0,
            "year": year,
            "relPath": rel_path,
            "folder": rel_parent,
            **({"source": source, "summaryFile": summary_filename} if source else {}),
            **({"sourceFile": source_file} if source_file else {}),
            "addedAt": added_at,
        }
        nodes.append(node)
        by_id[page_id] = node

    # 3. 위키링크 + 임베딩 연관 개념(RAG와 동일한 유사도 >= SIMILARITY_THRESHOLD)으로 그래프 엣지 생성
    edge_set = {tuple(sorted((e["source"], e["target"]))) for e in data["edges"]}
    before_edges = len(edge_set)

    linked_targets: set[str] = set()
    for m in LINK_RE.finditer(markdown):
        target = m.group(1).rstrip("\\").strip()
        if target in by_id and target != page_id:
            linked_targets.add(target)

    # 마크다운에 충분히 안 묶였더라도 임베딩 유사도가 임계값(0.50) 이상인 상위 개념 자동 연결
    for r in related[:5]:
        if r["id"] in by_id and r["id"] != page_id and r["score"] >= SIMILARITY_THRESHOLD:
            linked_targets.add(r["id"])

    for t in linked_targets:
        edge_set.add(tuple(sorted((page_id, t))))

    edges_added = len(edge_set) - before_edges
    new_edges = [{"source": a, "target": b} for a, b in sorted(edge_set)]

    # 4. degree / subject.pages / subjectLinks 재계산
    deg = {n["id"]: 0 for n in nodes}
    for a, b in edge_set:
        if a in deg:
            deg[a] += 1
        if b in deg:
            deg[b] += 1
    for n in nodes:
        n["degree"] = deg[n["id"]]

    subj_keys = [s["id"] for s in data["subjects"]]
    for s in data["subjects"]:
        s["pages"] = sum(1 for n in nodes if s["id"] in n["subjects"])

    shared: dict[tuple[str, str], list[str]] = {}
    for n in nodes:
        if n["kind"] != "concepts":
            continue
        ss = sorted(set(n["subjects"]))
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                shared.setdefault((ss[i], ss[j]), []).append(n["id"])
    cross: dict[tuple[str, str], int] = {}
    for a, b in edge_set:
        if a not in by_id or b not in by_id:
            continue
        for sa in set(by_id[a]["subjects"]):
            for sb in set(by_id[b]["subjects"]):
                if sa != sb:
                    key = tuple(sorted((sa, sb)))
                    cross[key] = cross.get(key, 0) + 1
    subject_links = [
        {"source": a, "target": b, "concepts": shared.get((a, b), []), "crossLinks": cross.get((a, b), 0)}
        for (a, b) in sorted(set(shared) | set(cross))
        if a in subj_keys and b in subj_keys
    ]

    # 용어사전(words)도 함께 동기화해 새로 추가된 개념이 용어사전 탭에 즉시 보이게 한다
    words: list[dict] = list(data.get("words", []))
    first_def = next(
        (l.strip() for l in markdown.splitlines() if l.strip() and not l.startswith("#")),
        f"{title} 문서",
    )[:180]
    subj_label_map = {s["id"]: s["label"] for s in data["subjects"]}
    courses_str = ", ".join(subj_label_map.get(s, s) for s in subjects)
    word_entry = {
        "id": page_id,
        "def": first_def,
        "courses": courses_str,
        "mentions": node["degree"],
        "pageHits": max(1, node["degree"]),
        "keywords": [],
    }
    w_idx = next((idx for idx, w in enumerate(words) if w["id"] == page_id), None)
    if w_idx is not None:
        words[w_idx] = {**words[w_idx], "def": first_def, "courses": courses_str}
    elif kind == "concepts":
        words.append(word_entry)

    updated_data = _refresh_workspace_meta({
        **data,
        "nodes": nodes,
        "edges": new_edges,
        "words": words,
        "subjectLinks": subject_links,
    }, active_wiki)
    _save_workspace_data(updated_data, active_wiki)

    # 5. RAG 임베딩 색인 증분 갱신 (새 페이지 청크만 인코딩)
    new_chunks = chunks_from_markdown(page_id, title, markdown)
    keep_idx = [i for i, c in enumerate(chunks) if c["page"] != page_id]
    kept_chunks = [chunks[i] for i in keep_idx]
    emb_dim = emb.shape[1] if emb.ndim == 2 and emb.shape[1] > 0 else (model.get_sentence_embedding_dimension() or 1024)
    kept_emb = emb[keep_idx] if keep_idx else np.empty((0, emb_dim), dtype=np.float32)

    if new_chunks:
        with torch.inference_mode():
            new_vecs = model.encode(
                [format_passage(c["text"], MODEL_NAME) for c in new_chunks],
                batch_size=32,
                normalize_embeddings=True,
            ).astype(np.float32)
        updated_emb = np.ascontiguousarray(np.vstack([kept_emb, new_vecs]), dtype=np.float32)
        updated_chunks = kept_chunks + new_chunks
    else:
        updated_emb = np.ascontiguousarray(kept_emb, dtype=np.float32)
        updated_chunks = kept_chunks

    idx_dir = ROOT / "index"
    idx_dir.mkdir(exist_ok=True)
    np.save(idx_dir / "embeddings.npy", updated_emb)
    (idx_dir / "chunks.json").write_text(json.dumps(updated_chunks, ensure_ascii=False), encoding="utf-8")
    (idx_dir / "model_meta.json").write_text(
        json.dumps({"model": MODEL_NAME, "dim": emb_dim}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # 현재 활성 위키 폴더의 독립 저장소에도 동기화해 폴더 전환 후 복귀 시 재임베딩 방지
    store_dir = get_workspace_store_dir(active_wiki)
    store_dir.mkdir(parents=True, exist_ok=True)
    np.save(store_dir / "embeddings.npy", updated_emb)
    (store_dir / "chunks.json").write_text(json.dumps(updated_chunks, ensure_ascii=False), encoding="utf-8")
    (store_dir / "model_meta.json").write_text(
        json.dumps({"model": MODEL_NAME, "dim": emb_dim}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 새 노드의 실제 임베딩 2D 좌표(embPos) 갱신:
    # 20개 단위(20, 40, 60, ...) 도달 시 전체 t-SNE 재투영, 그 사이는 기존 좌표를 유지하고 새 노드만 증분 배치
    reprojected = False
    try:
        from project_embeddings import (
            attach_embedding_layout,
            attach_node_incremental,
            should_full_reproject,
        )
        positioned_count = sum(1 for n in updated_data["nodes"] if isinstance(n.get("embPos"), list))
        if relayout and should_full_reproject(len(chunks), len(updated_chunks), positioned_count):
            attach_embedding_layout(updated_data, updated_chunks, updated_emb)
            reprojected = True
        else:
            attach_node_incremental(updated_data, updated_chunks, updated_emb, page_id)
        _save_workspace_data(updated_data, active_wiki)
    except Exception:
        pass

    try:
        saved_display = str(saved_path.relative_to(ROOT))
    except ValueError:
        saved_display = str(saved_path)

    summary = {
        "node": node,
        "linkedIds": sorted(linked_targets),
        "edgesAdded": edges_added,
        "chunksAdded": len(new_chunks),
        "savedPath": saved_display,
        "reprojected": reprojected,
    }
    return updated_data, updated_emb, updated_chunks, summary


def split_front(text: str) -> tuple[str, str]:
    """build_data.split_front와 같은 규칙: (frontmatter 내용, 본문)."""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[3:end].strip("\n"), text[end + 4:].lstrip("\n")
    return "", text


def set_front_line(front: str, key: str, value: str) -> str:
    """frontmatter의 `key:` 줄을 바꾸고, 없으면 끝에 추가한다. 다른 줄은 그대로 둔다."""
    line = f"{key}: {value}"
    if re.search(rf"^{key}:.*$", front, re.M):
        return re.sub(rf"^{key}:.*$", lambda _: line, front, count=1, flags=re.M)
    return f"{front}\n{line}" if front else line


def courses_value(subjects: list[str]) -> str:
    """build_data가 과목을 읽는 형식: ["[[index#2-2_자료구조|자료구조]]", ...]"""
    label = lambda s: s.split("_", 1)[1].replace("_", " ") if "_" in s else s
    return json.dumps([f"[[index#{s}|{label(s)}]]" for s in subjects], ensure_ascii=False)


def split_pdf_parts(pdf_text: str, max_len: int = 12000) -> list[str]:
    """PDF 전체를 페이지 경계([p.N])에서 max_len 이하 구간으로 나눈다. 한 페이지가 넘치면 그 페이지만 단독 구간."""
    parts: list[str] = []
    cur = ""
    for page in re.split(r"\n\n(?=\[p\.\d+\]\n)", pdf_text):
        if cur and len(cur) + len(page) + 2 > max_len:
            parts.append(cur)
            cur = page
        else:
            cur = f"{cur}\n\n{page}" if cur else page
    if cur:
        parts.append(cur)
    return parts


def merge_sections(body: str, additions: str) -> str:
    """additions의 `## 섹션` 내용을 body의 같은 이름 섹션 끝에 덧붙인다(기존 내용은 지우지 않음).
    번호는 무시하고 이름으로 맞추며, 맞는 섹션이 없으면 문서 끝에 새 섹션으로 붙인다."""
    def parse(md: str) -> tuple[str, list[list[str]]]:
        pieces = re.split(r"^## ", md, flags=re.M)
        secs = [[p.partition("\n")[0].strip(), p.partition("\n")[2].rstrip()] for p in pieces[1:]]
        return pieces[0].rstrip(), secs

    norm = lambda h: re.sub(r"^\d+\.\s*", "", h).split("—")[0].strip()
    head, secs = parse(body)
    _, adds = parse(additions)
    for name, text in adds:
        text = text.strip()
        if not text:
            continue
        hit = next((s for s in secs if norm(s[0]) == norm(name)), None)
        if hit:
            hit[1] = f"{hit[1]}\n{text}" if hit[1] else text
        else:
            secs.append([name, text])
    return head + "\n\n" + "\n\n".join(f"## {h}\n{t}" for h, t in secs) + "\n"


async def _chat(client: Any, model_name: str, system: str, user: str, json_mode: bool = False) -> str:
    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if supports_temperature(model_name):
        kwargs["temperature"] = 0.2
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    res = await client.chat.completions.create(**kwargs)
    return (res.choices[0].message.content or "").strip()


# ── 같은 개념 · 동음이의어 · 과목 다리 판정 ─────────────────────────────────────
# 이름이 같거나 임베딩이 가까운 기존 개념을 후보로 고르고, LLM이 same / homonym / related로 판정한다.
# 45건 실측(동음이의어 26 · 같은 개념 14 · 관련 5): 같은 개념 최저 0.627, 동음이의어 최고 0.583 → 병합 후보 기준 0.62.
# 과목이 다른 원리 다리(예: 스택↔액티비티 0.541)를 놓치지 않도록 0.52~0.62 구간 타과목 후보도 최대 2건 함께 판정(병합 금지, 다리/동음이의어 전용).
JUDGE_SIM_THRESHOLD = 0.62
BRIDGE_SIM_THRESHOLD = 0.52
MAX_JUDGE_CANDIDATES = 3
MAX_BRIDGE_CANDIDATES = 2

CONCEPT_JUDGE_PROMPT = """너는 컴퓨터공학 개인 위키 사서다. 강의 PDF에서 뽑은 [새 개념]이 위키의 [기존 문서]와 어떤 관계인지 판정한다.
- same: 완전히 같은 대상을 이름 표기만 다르게 쓴 경우다(예: Dropout ↔ 드롭아웃, 결정 트리 ↔ 의사결정 트리, 깊이우선탐색 ↔ 깊이 우선 탐색). 기존 문서에 덧붙여 보강한다.
- homonym: 이름(용어)은 같거나 비슷하지만 가리키는 대상이 다른 동음이의어다(예: 자료구조 스택 ↔ 메모리 스택 영역, CNN 커널 ↔ OS 커널). 합치면 안 된다.
- related: 서로 다른 개념이지만 관련이 있다(상위·하위·연결). 합치지 않고 링크한다.
주의: '이진 트리 ↔ 트리', 'putExtra() ↔ 인텐트', '버블 정렬 ↔ 정렬', '로지스틱 회귀 ↔ 회귀'처럼 상위 개념과 구체적 하위 개념·특수 알고리즘·API 메서드 관계는 same이 아니라 반드시 related로 판정한다.
shared_principle: same이 아닐 때, 두 개념이 과목을 넘어 같은 원리(예: 둘 다 LIFO 스택으로 동작, 키→해시로 O(1) 매핑)를 공유하면 그 원리를 한 문장으로, 아니면 빈 문자열.
JSON 하나만 출력: {"verdict": "same|homonym|related", "reason": "한 문장", "shared_principle": "한 문장 또는 빈 문자열"}"""


def _norm_name(name: str) -> str:
    """'힙 (Heap)', '깊이 우선 탐색', 'k-최근접 이웃'처럼 괄호·공백·기호만 다른 이름을 같게 본다."""
    return re.sub(r"\([^)]*\)|[\s\-_·]+", "", name).lower()


def concept_candidates(
    name: str,
    notes: str,
    model: SentenceTransformer,
    emb: np.ndarray,
    chunks: list[dict],
    data: dict,
    subject: str = "",
) -> list[tuple[dict, float, str, bool]]:
    """판정할 기존 개념 후보를 반환한다: (노드, 유사도, 본문 앞부분, 병합허용여부).
    - 병합/동음이의어 후보(can_merge=True): 정규화 이름 일치(항상) + 임베딩 >= JUDGE_SIM_THRESHOLD(0.62), 최대 3개.
    - 타과목 다리 후보(can_merge=False): 다른 과목이면서 0.52 <= 임베딩 < 0.62, 최대 2개 (same 병합 금지, 다리·동음이의어 판정 전용).
    """
    concepts = {n["id"]: n for n in data["nodes"] if n.get("kind") == "concepts"}
    first: dict[str, int] = {}
    for i, c in enumerate(chunks):
        if c["page"] in concepts:
            first.setdefault(c["page"], i)
    if not first or emb.shape[0] == 0:
        return []
    with torch.inference_mode():
        v = model.encode([format_passage(f"# {name}\n{notes}", MODEL_NAME)], normalize_embeddings=True)[0].astype(np.float32)
    key = _norm_name(name)
    primary: list[tuple[dict, float, str, bool]] = []
    bridge_only: list[tuple[dict, float, str]] = []
    for pid, i in first.items():
        node = concepts[pid]
        sim = float(emb[i] @ v)
        same_name = bool(key and key in (_norm_name(pid), _norm_name(node["title"])))
        if same_name or sim >= JUDGE_SIM_THRESHOLD:
            primary.append((node, sim, chunks[i]["text"][:1500], same_name))
        elif sim >= BRIDGE_SIM_THRESHOLD:
            node_subjs = set(node.get("subjects", []))
            if not subject or not node_subjs or subject not in node_subjs:
                bridge_only.append((node, sim, chunks[i]["text"][:1500]))

    primary.sort(key=lambda x: (not x[3], -x[1]))
    bridge_only.sort(key=lambda x: -x[1])
    out: list[tuple[dict, float, str, bool]] = [(n, s, t, True) for n, s, t, _ in primary[:MAX_JUDGE_CANDIDATES]]
    picked_ids = {n["id"] for n, _, _, _ in out}
    for n, s, t in bridge_only:
        if n["id"] not in picked_ids:
            out.append((n, s, t, False))
            picked_ids.add(n["id"])
            if len(out) >= MAX_JUDGE_CANDIDATES + MAX_BRIDGE_CANDIDATES:
                break
    return out


async def judge_concept(client: Any, model_name: str, name: str, where: str, notes: str, page_id: str, page_text: str) -> dict:
    """판정 실패 시에는 이름이 같으면 same(기존 동작), 아니면 related로 안전하게 처리한다."""
    try:
        raw = await _chat(
            client, model_name, CONCEPT_JUDGE_PROMPT,
            f"[새 개념] 이름: {name}" + (f" (과목: {where})" if where else "") + f"\n{notes[:1500]}\n\n[기존 문서: {page_id}]\n{page_text}",
            json_mode=True,
        )
        j = json.loads(raw)
        verdict = str(j.get("verdict", "")).strip().lower()
        if verdict not in ("same", "homonym", "related"):
            raise ValueError(verdict)
        return {"verdict": verdict, "reason": str(j.get("reason", "")).strip(), "shared": str(j.get("shared_principle", "")).strip()}
    except Exception:
        return {"verdict": "same" if _norm_name(name) == _norm_name(page_id) else "related", "reason": "판정 실패로 이름 기준 처리", "shared": ""}


def _subject_labels(data: dict, subjects: list[str]) -> str:
    labels = {s["id"]: s["label"] for s in data.get("subjects", [])}
    return ", ".join(labels.get(s, s.split("_", 1)[-1]) for s in subjects) or "기타"


def _one_line(text: str, limit: int = 90) -> str:
    """정의 한 줄: '## 1. 한 줄 정의' 다음 줄, 없으면 첫 본문 줄."""
    lines = [l.strip() for l in text.splitlines()]
    for i, l in enumerate(lines):
        if l.startswith("## 1.") and i + 1 < len(lines):
            nxt = next((x for x in lines[i + 1:] if x and not x.startswith("#")), "")
            if nxt:
                return nxt.lstrip("- ").replace("|", "/")[:limit]
    body = next((l for l in lines if l and not l.startswith(("#", "---", "tags:", "courses:"))), "")
    return body.lstrip("- ").replace("|", "/")[:limit]


GLOSSARY_SKELETON = (
    "# 용어사전\n\n## 1. 같은 말, 다른 뜻\n\n"
    "## 2. 과목을 넘나드는 같은 원리\n\n| 원래 개념 (과목) | 다시 나오는 곳 (과목) | 연결 |\n|---|---|---|\n"
)


def glossary_path(wiki_root: Path) -> Path:
    for p in (wiki_root / "용어사전.md", wiki_root / "wiki" / "용어사전.md"):
        if p.exists():
            return p
    return wiki_root / "용어사전.md"


def _section_bounds(text: str, prefix: str) -> tuple[int, int] | None:
    m = re.search(rf"^## {re.escape(prefix)}.*$", text, re.M)
    if not m:
        return None
    nxt = re.search(r"^## ", text[m.end():], re.M)
    return m.start(), (m.end() + nxt.start()) if nxt else len(text)


def _ensure_sections(text: str) -> str:
    if _section_bounds(text, "1.") is None or _section_bounds(text, "2.") is None:
        text = text.rstrip() + "\n\n" + GLOSSARY_SKELETON.split("\n", 2)[2] if text.strip() else GLOSSARY_SKELETON
    return text


def register_homonym(path: Path, term: str, senses: list[tuple[str, str, str]]) -> None:
    """용어사전.md 1절에 동음이의어 뜻 행(어디서 | 뜻 | [[페이지]])을 추가한다. 같은 용어 블록이 있으면 그 표에 덧붙인다.
    build_data가 이 표에서 homonyms를 다시 만들므로 전체 재빌드 뒤에도 남는다."""
    text = _ensure_sections(path.read_text(encoding="utf-8") if path.exists() else "")
    s1, e1 = _section_bounds(text, "1.")
    sec = text[s1:e1]
    key = _norm_name(term)
    head = next((m for m in re.finditer(r"^### (.+)$", sec, re.M) if _norm_name(m.group(1).split("/")[0]) == key), None)
    if head:
        blk_end = re.search(r"^### |\Z", sec[head.end():], re.M)
        blk = sec[head.end(): head.end() + (blk_end.start() if blk_end else len(sec) - head.end())]
        new_rows = [f"| {w} | {m} | [[{p}]] |" for w, m, p in senses if f"[[{p}]]" not in blk]
        if not new_rows:
            return
        table_lines = [m for m in re.finditer(r"^\|.*\|[ \t]*$", blk, re.M)]
        at = head.end() + (table_lines[-1].end() if table_lines else 0)
        sec = sec[:at] + "\n" + "\n".join(new_rows) + sec[at:]
    else:
        rows = "\n".join(f"| {w} | {m} | [[{p}]] |" for w, m, p in senses)
        block = f"### {term}\n| 어디서 | 뜻 | 페이지 |\n|---|---|---|\n{rows}\n\n> 자동 등록: PDF 추가 때 이름은 같지만 가리키는 대상이 다르다고 판정됨\n\n"
        sec = sec.rstrip() + "\n\n" + block
    path.write_text(text[:s1] + sec + text[e1:], encoding="utf-8")


def register_bridge(path: Path, from_cell: str, to_cell: str, why: str) -> None:
    """용어사전.md 2절 표에 '과목을 넘나드는 같은 원리' 행을 추가한다(같은 두 페이지 쌍은 한 번만)."""
    text = _ensure_sections(path.read_text(encoding="utf-8") if path.exists() else "")
    s2, e2 = _section_bounds(text, "2.")
    sec = text[s2:e2]
    pages = set(LINK_RE.findall(from_cell + to_cell))
    for line in sec.splitlines():
        if line.startswith("|") and pages and pages <= set(LINK_RE.findall(line)):
            return
    row = f"| {from_cell} | {to_cell} | {why.replace('|', '/')} |"
    rows = list(re.finditer(r"^\|.*\|[ \t]*$", sec, re.M))
    if rows:
        at = rows[-1].end()
        sec = sec[:at] + "\n" + row + sec[at:]
    else:
        sec = sec.rstrip() + "\n\n| 원래 개념 (과목) | 다시 나오는 곳 (과목) | 연결 |\n|---|---|---|\n" + row + "\n\n"
    path.write_text(text[:s2] + sec + text[e2:], encoding="utf-8")


def _sync_glossary_into_data(data: dict, path: Path) -> None:
    """방금 쓴 용어사전 표를 build_data와 같은 규칙으로 다시 읽어 data의 homonyms·bridges를 즉시 갱신한다."""
    from build_data import links as _links  # 표 파싱 규칙을 build_data와 맞춘다
    nodes = {n["id"] for n in data["nodes"]}
    text = path.read_text(encoding="utf-8")

    def rows(block: str) -> list[list[str]]:
        out = []
        for line in block.splitlines():
            if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
                out.append([c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]])
        return out[1:]

    b1, b2 = _section_bounds(text, "1."), _section_bounds(text, "2.")
    homonyms = []
    if b1:
        for block in re.split(r"^### ", text[b1[0]:b1[1]], flags=re.M)[1:]:
            head, _, rest = block.partition("\n")
            note = " ".join(l[1:].strip() for l in rest.splitlines() if l.startswith(">"))
            senses = [{"where": r[0], "meaning": r[1], "pages": [p for p in _links(r[2]) if p in nodes]} for r in rows(rest) if len(r) >= 3]
            homonyms.append({"term": head.strip(), "note": note, "senses": senses})
    bridges = []
    if b2:
        for r in rows(text[b2[0]:b2[1]]):
            if len(r) >= 3:
                bridges.append({"from": r[0], "to": r[1], "why": r[2],
                                "fromPages": [p for p in _links(r[0]) if p in nodes], "toPages": [p for p in _links(r[1]) if p in nodes]})
    data["homonyms"], data["bridges"] = homonyms, bridges


async def ingest_pdf_concepts_async(
    *,
    filename: str,
    pdf_text: str,
    subject: str,
    model: SentenceTransformer,
    data: dict,
    chunks: list[dict],
    emb: np.ndarray,
    client: Any,
    model_name: str,
) -> tuple[dict, np.ndarray, list[dict], list[dict], list[str]]:
    """사서 매뉴얼 방식: PDF 전체를 구간별로 읽어 핵심 개념을 뽑고,
    기존 개념 페이지는 섹션 끝에 덧붙여 보강하고 없는 개념은 frontmatter 포함 새 페이지로 만든다.
    반환: (data, emb, chunks, 반영된 페이지 목록, 참고 메모). 개념을 못 뽑으면 페이지 목록이 빈다."""
    notes_out: list[str] = []
    all_ids = {n["id"] for n in data["nodes"]}
    existing_names = ", ".join(sorted(n["id"] for n in data["nodes"] if n["kind"] == "concepts"))

    # 1. 전체 구간에서 핵심 개념 추출 후 이름 기준 병합
    merged: dict[str, dict] = {}
    parts = split_pdf_parts(pdf_text)
    for i, part in enumerate(parts, 1):
        try:
            raw = await _chat(
                client, model_name, CONCEPT_EXTRACT_PROMPT,
                f"[파일명] {filename}\n[기존 개념 목록] {existing_names}\n\n[PDF 본문 {i}/{len(parts)}]\n{part}",
                json_mode=True,
            )
            items = json.loads(raw).get("concepts", [])
        except Exception as e:
            notes_out.append(f"{i}번째 구간 개념 추출 실패({e})")
            continue
        for it in items if isinstance(items, list) else []:
            name = str(it.get("name", "")).strip()
            body = str(it.get("notes", "")).strip()
            if not name or not body:
                continue
            m = merged.setdefault(name.lower(), {"name": name, "tags": [], "notes": []})
            m["notes"].append(body)
            m["tags"] += [str(t) for t in it.get("tags", []) if str(t) not in m["tags"]]

    concepts = list(merged.values())[:MAX_CONCEPTS_PER_PDF]
    if len(merged) > MAX_CONCEPTS_PER_PDF:
        notes_out.append(f"개념 {len(merged)}개 중 앞의 {MAX_CONCEPTS_PER_PDF}개만 반영했습니다.")

    # 2. 개념별로 보강 또는 생성 → 커밋 (개별 추가는 증분 배치, 20개 단위 도달 시 배치 끝에서 전체 t-SNE 1회 재투영)
    pages: list[dict] = []
    initial_chunk_count = len(chunks)
    today = datetime.now().strftime("%Y-%m-%d")
    wiki_root = get_active_wiki_dir()
    gloss = glossary_path(wiki_root)
    glossary_changed = False
    where_new = _subject_labels(data, [subject] if subject else [])
    for ci, c in enumerate(concepts):
        notes = "\n".join(c["notes"])
        existing = None
        judged: list[tuple[dict, dict]] = []  # (기존 노드, 판정) — same이 아닌 것만
        try:
            # 이름이 같다고 바로 합치지 않는다: 후보들을 병렬로 LLM 판정(같은 개념 / 동음이의어 / 타과목 원리 다리)한다
            cands = await asyncio.to_thread(concept_candidates, c["name"], notes, model, emb, chunks, data, subject)
            if cands:
                judge_results = await asyncio.gather(
                    *(judge_concept(client, model_name, c["name"], where_new, notes, node["id"], text) for node, _, text, _ in cands)
                )
                for (node, sim, _, can_merge), j in zip(cands, judge_results):
                    verdict = j["verdict"]
                    # 타과목 다리 전용 후보(0.52~0.62)는 과병합 방지를 위해 same을 허용하지 않는다
                    if verdict == "same" and can_merge and existing is None:
                        existing = node
                        continue
                    if verdict == "same" and not can_merge:
                        j = {**j, "verdict": "related"}
                    judged.append((node, {**j, "sim": sim}))
            related, inferred = await asyncio.to_thread(
                find_related_concepts, f"{c['name']}\n{notes}", c["name"], model, emb, chunks, data
            )
            known = {r["id"] for r in related}
            for node, j in judged:  # 동음이의어·관련으로 판정된 문서는 링크 후보에 꼭 넣는다
                if node["id"] not in known:
                    related.append({"id": node["id"], "title": node["title"], "kind": "concepts", "subjects": node.get("subjects", []),
                                    "score": round(j["sim"], 3), "rank_score": j["sim"], "via": f"판정: {j['verdict']}", "snippet": ""})
            if existing:
                page_id = existing["id"]
                related = [r for r in related if r["id"] != page_id]
                rel_p = existing.get("relPath")
                path = (wiki_root / rel_p) if (rel_p and (wiki_root / rel_p).is_file()) else None
                if path is None and wiki_root.exists():
                    path = next(wiki_root.rglob(f"{page_id}.md"), None)
                if path is not None and path.is_file():
                    old_text = path.read_text(encoding="utf-8", errors="replace")
                elif existing.get("bodyIdx") is not None and (ROOT / "public" / "bodies" / f"{existing['bodyIdx']}.md").is_file():
                    old_text = (ROOT / "public" / "bodies" / f"{existing['bodyIdx']}.md").read_text(encoding="utf-8")
                else:
                    old_text = f"# {existing['title']}\n"
                front, body = split_front(old_text)
                related_block = "\n".join(f"- ID: `{r['id']}` | 제목: {r['title']}" for r in related)
                additions = await _chat(
                    client, model_name, CONCEPT_AUGMENT_PROMPT,
                    f"[파일명] {filename}\n\n[기존 연관 위키 후보]\n{related_block}\n\n"
                    f"[기존 문서]\n{body}\n\n[새 PDF에서 이 개념에 대한 내용]\n{notes}",
                )
                body = merge_sections(body, additions)
                subjects = sorted(set(existing.get("subjects", [])) | ({subject} if subject else set()))
                front = set_front_line(front, "updated", today)
                if subjects != sorted(existing.get("subjects", [])):
                    front = set_front_line(front, "courses", courses_value(subjects))
                title = existing["title"]
                commit_kw = dict(source=None, wiki_path=path, filename=f"{path.stem}.md" if path else None)
            else:
                homonym_of = [(n, j) for n, j in judged if _norm_name(n["id"]) == _norm_name(c["name"]) or _norm_name(n["title"]) == _norm_name(c["name"])]
                if homonym_of or c["name"] in all_ids:  # 같은 이름 다른 뜻: 기존 문서를 건드리지 않고 '이름 (과목)' 문서로 만든다
                    page_id = f"{c['name']} ({where_new})"
                    if page_id in all_ids:
                        page_id = f"{c['name']} ({where_new} {today})"
                else:
                    page_id = c["name"]
                md, ok, note = await generate_wiki_markdown_async(c["name"], filename, notes, related, client, model_name)
                if note:
                    notes_out.append(f"{c['name']}: {note}")
                _, body = split_front(md)
                subjects = [subject] if subject else []
                tags = c["tags"] or [s.split("_", 1)[-1] for s in subjects]
                front = "\n".join([
                    f"tags: [{', '.join(tags)}]",
                    f"courses: {courses_value(subjects)}",
                    "understanding: 🔴",
                    f"updated: {today}",
                ])
                title = next((l[2:].strip() for l in body.splitlines() if l.startswith("# ")), c["name"])
                safe = re.sub(r'[\\/:*?"<>|]+', "_", page_id).strip() or "untitled"
                commit_kw = dict(source="pdf", filename=f"{safe}.md")

            data, emb, chunks, summary = await asyncio.to_thread(
                commit_wiki_page,
                page_id=page_id,
                title=title,
                kind="concepts",
                subjects=subjects,
                markdown=body,
                file_text=f"---\n{front}\n---\n{body}",
                related=related,
                model=model,
                data=data,
                chunks=chunks,
                emb=emb,
                source_file=filename,
                relayout=False,
                **commit_kw,
            )
            all_ids.add(page_id)
            # 같은 이름의 다른 뜻 문서가 있었다면, 새 문서로 만들었든 다른 이름 문서(예: 스택 → 메모리 영역)에 보강했든 동음이의어로 남긴다
            for node, j in judged:
                if _norm_name(node["id"]) == _norm_name(c["name"]) or _norm_name(node["title"]) == _norm_name(c["name"]):
                    term = node["title"] if "(" in node["title"] else c["name"]
                    register_homonym(gloss, term, [
                        (_subject_labels(data, node.get("subjects", [])), _one_line(next((x["text"] for x in chunks if x["page"] == node["id"]), node["title"])), node["id"]),
                        (where_new, _one_line(body) or notes.splitlines()[0].lstrip("- ")[:90], page_id),
                    ])
                    glossary_changed = True
                if j["shared"] and set(node.get("subjects", [])) != set(subjects):
                    register_bridge(gloss, f"[[{node['id']}]] ({_subject_labels(data, node.get('subjects', []))})",
                                    f"[[{page_id}]] ({where_new})", j["shared"])
                    glossary_changed = True
            pages.append({
                **summary,
                "judgments": [{"id": n["id"], "verdict": j["verdict"], "reason": j["reason"]} for n, j in judged],
                "augmented": bool(existing),
                "markdown": body,
                "related": [{k: r[k] for k in ("id", "title", "score", "via")} for r in related[:6]],
            })
        except Exception as e:
            notes_out.append(f"{c['name']} 반영 실패({e})")

    if glossary_changed:
        try:
            _sync_glossary_into_data(data, gloss)
            _save_workspace_data(data, wiki_root)
            notes_out.append(f"용어사전.md에 동음이의어·과목 연결을 자동 등록했습니다 ({gloss.name})")
        except Exception as e:
            notes_out.append(f"용어사전 동기화 실패({e})")

    if pages:
        try:
            from project_embeddings import attach_embedding_layout, should_full_reproject
            positioned_count = sum(1 for n in data["nodes"] if isinstance(n.get("embPos"), list))
            if should_full_reproject(initial_chunk_count, len(chunks), positioned_count):
                attach_embedding_layout(data, chunks, emb)
                _save_workspace_data(data, wiki_root)
                notes_out.append(f"문서 {len(chunks)}개 도달: 전체 2D 임베딩 공간 재투영 완료")
        except Exception:
            pass
    return data, emb, chunks, pages, notes_out


def delete_wiki_page(
    *,
    page_id: str,
    data: dict,
    chunks: list[dict],
    emb: np.ndarray,
) -> tuple[dict, np.ndarray, list[dict], dict]:
    """위키 페이지를 워크스페이스 저장소(index/workspaces/<hash>/), RAG 색인,
    그리고 활성 위키 폴더의 로컬 마크다운 파일에서 함께 삭제한다."""
    nodes: list[dict] = list(data["nodes"])
    target = next((n for n in nodes if n["id"] == page_id), None)
    if target is None:
        raise KeyError(f"페이지를 찾을 수 없습니다: {page_id}")

    deleted_files: list[str] = []
    safe_name = re.sub(r'[\\/:*?"<>|]+', "_", page_id).strip() or "untitled"
    candidate_names = {f"{page_id}.md", f"{safe_name}.md", f"{safe_name}_자료요약.md"}
    if target.get("summaryFile"):
        candidate_names.add(str(target["summaryFile"]))

    # 1. 로컬 마크다운 파일 삭제 (relPath 우선 + 활성 위키 폴더 내 후보 탐색)
    local_wiki_root = get_active_wiki_dir().expanduser().resolve()
    if local_wiki_root.exists():
        rel_p = target.get("relPath")
        if rel_p:
            exact = (local_wiki_root / rel_p).resolve()
            if exact.is_relative_to(local_wiki_root) and exact.is_file():
                exact.unlink()
                deleted_files.append(str(exact))

        if not deleted_files:
            kind_dir = target.get("kind", "")
            search_dirs = [local_wiki_root / kind_dir] if kind_dir else []
            search_dirs.append(local_wiki_root)
            search_dirs.extend(d for d in local_wiki_root.rglob("*") if d.is_dir() and d not in search_dirs)
            for d in search_dirs:
                if not d.exists():
                    continue
                for name in candidate_names:
                    p = (d / name).resolve()
                    if p.is_relative_to(local_wiki_root) and p.is_file():
                        p.unlink()
                        deleted_files.append(str(p))

    uploads_dir = (ROOT / "wiki_uploads").resolve()
    if uploads_dir.exists():
        for name in candidate_names:
            p = (uploads_dir / name).resolve()
            if p.is_relative_to(uploads_dir) and p.is_file():
                p.unlink()
                deleted_files.append(str(p.relative_to(ROOT)))

    # 2. data.json 노드·엣지·임베딩엣지·용어사전 갱신
    new_nodes = [n for n in nodes if n["id"] != page_id]
    by_id = {n["id"]: n for n in new_nodes}
    new_edges = [e for e in data["edges"] if e["source"] != page_id and e["target"] != page_id]
    edges_removed = len(data["edges"]) - len(new_edges)
    new_emb_edges = [
        e for e in data.get("embEdges", [])
        if e["source"] != page_id and e["target"] != page_id
    ]
    new_words = [w for w in data.get("words", []) if w["id"] != page_id]
    new_homonyms = []
    for h in data.get("homonyms", []):
        kept_senses = []
        for s in h.get("senses", []):
            kept_pages = [p for p in s.get("pages", []) if p != page_id]
            if kept_pages:
                kept_senses.append({**s, "pages": kept_pages})
        if len(kept_senses) >= 2:
            new_homonyms.append({**h, "senses": kept_senses})
    new_bridges = []
    for b in data.get("bridges", []):
        fp = [p for p in b.get("fromPages", []) if p != page_id]
        tp = [p for p in b.get("toPages", []) if p != page_id]
        if fp and tp:
            new_bridges.append({**b, "fromPages": fp, "toPages": tp})

    # 4. degree / subject.pages / subjectLinks 재계산
    deg = {n["id"]: 0 for n in new_nodes}
    for e in new_edges:
        a, b = e["source"], e["target"]
        if a in deg:
            deg[a] += 1
        if b in deg:
            deg[b] += 1
    for n in new_nodes:
        n["degree"] = deg[n["id"]]

    subj_keys = {s["id"] for s in data["subjects"]}
    new_subjects = [
        {**s, "pages": sum(1 for n in new_nodes if s["id"] in n["subjects"])}
        for s in data["subjects"]
    ]
    shared: dict[tuple[str, str], list[str]] = {}
    for n in new_nodes:
        if n["kind"] != "concepts":
            continue
        ss = sorted(set(n["subjects"]))
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                shared.setdefault((ss[i], ss[j]), []).append(n["id"])
    cross: dict[tuple[str, str], int] = {}
    for e in new_edges:
        a, b = e["source"], e["target"]
        if a not in by_id or b not in by_id:
            continue
        for sa in set(by_id[a]["subjects"]):
            for sb in set(by_id[b]["subjects"]):
                if sa != sb:
                    key = tuple(sorted((sa, sb)))
                    cross[key] = cross.get(key, 0) + 1
    subject_links = [
        {"source": a, "target": b, "concepts": shared.get((a, b), []), "crossLinks": cross.get((a, b), 0)}
        for (a, b) in sorted(set(shared) | set(cross))
        if a in subj_keys and b in subj_keys
    ]

    updated_data = _refresh_workspace_meta({
        **data,
        "nodes": new_nodes,
        "edges": new_edges,
        "embEdges": new_emb_edges,
        "words": new_words,
        "homonyms": new_homonyms,
        "bridges": new_bridges,
        "subjects": new_subjects,
        "subjectLinks": subject_links,
    }, local_wiki_root)
    _save_workspace_data(updated_data, local_wiki_root)

    # 5. RAG 임베딩 색인에서 해당 페이지 청크 제거
    keep_idx = [i for i, c in enumerate(chunks) if c["page"] != page_id]
    chunks_removed = len(chunks) - len(keep_idx)
    updated_chunks = [chunks[i] for i in keep_idx]
    emb_dim = emb.shape[1] if emb.ndim == 2 and emb.shape[1] > 0 else 1024
    updated_emb = (
        np.ascontiguousarray(emb[keep_idx], dtype=np.float32)
        if keep_idx
        else np.empty((0, emb_dim), dtype=np.float32)
    )
    idx_dir = ROOT / "index"
    idx_dir.mkdir(exist_ok=True)
    np.save(idx_dir / "embeddings.npy", updated_emb)
    (idx_dir / "chunks.json").write_text(json.dumps(updated_chunks, ensure_ascii=False), encoding="utf-8")
    (idx_dir / "model_meta.json").write_text(
        json.dumps({"model": MODEL_NAME, "dim": emb_dim}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    store_dir = get_workspace_store_dir(local_wiki_root)
    store_dir.mkdir(parents=True, exist_ok=True)
    np.save(store_dir / "embeddings.npy", updated_emb)
    (store_dir / "chunks.json").write_text(json.dumps(updated_chunks, ensure_ascii=False), encoding="utf-8")
    (store_dir / "model_meta.json").write_text(
        json.dumps({"model": MODEL_NAME, "dim": emb_dim}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "deletedId": page_id,
        "title": target.get("title", page_id),
        "edgesRemoved": edges_removed,
        "chunksRemoved": chunks_removed,
        "deletedFiles": deleted_files,
    }
    return updated_data, updated_emb, updated_chunks, summary


def ingest_pdf_cli():
    parser = argparse.ArgumentParser(description="새 PDF를 위키로 정리하고 기존 위키 그래프·RAG 색인에 연결")
    parser.add_argument("pdf", help="PDF 파일 경로")
    parser.add_argument("--subject", default="", help="과목 ID (비우면 연관 개념에서 자동 추론)")
    parser.add_argument("--kind", default="concepts", choices=["concepts", "courses"], help="위키 분류 (기본: concepts)")
    parser.add_argument("--title", default="", help="위키 제목/ID 힌트 (비우면 파일명 사용)")
    args = parser.parse_args()

    pdf_path = Path(args.pdf).expanduser()
    if not pdf_path.exists():
        raise SystemExit(f"PDF 파일을 찾지 못했습니다: {pdf_path}")

    pdf_bytes = pdf_path.read_bytes()
    pdf_text, page_count = extract_pdf_text(pdf_bytes)
    title_hint = args.title.strip() or pdf_path.stem

    device = select_device()
    model = SentenceTransformer(MODEL_NAME, device=device)
    store_dir = get_workspace_store_dir(get_active_wiki_dir())
    emb_path = store_dir / "embeddings.npy" if (store_dir / "embeddings.npy").is_file() else ROOT / "index/embeddings.npy"
    chunks_path = store_dir / "chunks.json" if (store_dir / "chunks.json").is_file() else ROOT / "index/chunks.json"
    data_path = store_dir / "data.json" if (store_dir / "data.json").is_file() else ROOT / "public/data.json"
    emb = np.ascontiguousarray(np.load(emb_path), dtype=np.float32)
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    data = json.loads(data_path.read_text(encoding="utf-8"))

    related, inferred_subjects = find_related_concepts(pdf_text, title_hint, model, emb, chunks, data)
    subjects = [args.subject] if args.subject else inferred_subjects

    md, used_llm, note = generate_wiki_markdown_sync(title_hint, pdf_path.name, pdf_text, related)
    title = next((l[2:].strip() for l in md.splitlines() if l.startswith("# ")), title_hint)
    page_id = args.title.strip() or title

    _, _, _, summary = commit_wiki_page(
        page_id=page_id,
        title=title,
        kind=args.kind,
        subjects=subjects,
        markdown=md,
        related=related,
        model=model,
        data=data,
        chunks=chunks,
        emb=emb,
        source="pdf",
        source_file=pdf_path.name,
    )

    print(f"완료: '{title}' ({page_count}p) → {summary['savedPath']}")
    print(f"과목: {summary['node']['subjects']} | 연결된 기존 개념({len(summary['linkedIds'])}개): {summary['linkedIds']}")
    print(f"추가 엣지: +{summary['edgesAdded']} | 추가 청크: +{summary['chunksAdded']} | LLM 정리: {used_llm}")
    if note:
        print(f"참고: {note}")


if __name__ == "__main__":
    ingest_pdf_cli()
