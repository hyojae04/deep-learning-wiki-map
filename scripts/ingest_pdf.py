"""새 PDF 파일을 읽어 위키 마크다운으로 정리하고, 기존 위키 개념과의 연관성을 찾아
그래프(public/data.json + public/bodies/)와 RAG 색인(index/)에 즉시 반영한다.

CLI 실행:
  .venv/bin/python scripts/ingest_pdf.py <PDF 경로> [--subject 2-2_딥러닝프로그래밍] [--kind concepts] [--title 제목]
"""
import argparse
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
    WORKSPACE_CONFIG,
    get_active_wiki_dir,
    get_default_wiki_dir,
    set_active_wiki_dir,
)

load_dotenv(ROOT / ".env")

DEFAULT_WIKI_DIR = get_default_wiki_dir()

MODEL_NAME = "intfloat/multilingual-e5-small"
MAX_CHARS = 900
OVERLAP_CHARS = 150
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


def split_with_overlap(prefix: str, body: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    budget = max(200, max_chars - len(prefix))
    if len(body) <= budget:
        return [prefix + body]
    parts: list[str] = []
    start = 0
    n = len(body)
    while start < n:
        end = min(n, start + budget)
        if end < n:
            cut = body.rfind("\n", start + budget // 2, end)
            if cut == -1:
                cut = body.rfind(" ", start + budget // 2, end)
            if cut > start:
                end = cut
        piece = body[start:end].strip()
        if piece:
            parts.append(prefix + piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return parts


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
        vecs = model.encode(["query: " + ex for ex in excerpts], normalize_embeddings=True).astype(np.float32)
    q = vecs.mean(axis=0)
    norm = float(np.linalg.norm(q))
    if norm > 0:
        q = q / norm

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

    # 본문에 직접 등장하는 기존 개념명에도 가산점 부여
    lower_pdf = pdf_text.lower()
    candidates: list[dict] = []
    for page_id, sc in best_score_by_page.items():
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

## 5. 활용
(실제 쓰임새, 적용 분야, 대표 사례)

## 6. 한계
(단점, 트레이드오프, 주의할 점이나 한계)

## 7. 관련 개념
(아래 [기존 연관 위키 후보] 중 실제로 의미 있게 연결되는 항목만 골라 반드시 `[[페이지ID]]` 형식으로 링크하고, 어떤 원리나 맥락으로 이어지는지 1문장씩 설명한다)

## 8. 출처
- 업로드 PDF: <파일명>

2. PDF에 없는 사실을 지어내지 않되, 비유나 한계처럼 PDF에 직접 적히지 않은 항목은 본문 맥락에 맞게 간결히 보완한다.
3. `[[페이지ID]]`는 반드시 [기존 연관 위키 후보]에 제시된 정확한 ID만 사용한다."""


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
        f"## 5. 활용\n- 본문에서 제시된 개념과 사례에 활용된다.\n\n"
        f"## 6. 한계\n- PDF 원문 및 추가 학습을 통해 적용 조건과 한계를 함께 검토해야 한다.\n\n"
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
    """생성된 위키 마크다운을 build_index.py와 동일한 '대제목 > ## 중제목' 스키마로 청킹한다."""
    out: list[dict] = []
    for i, sec in enumerate(re.split(r"^## ", markdown, flags=re.M)):
        head, _, body = sec.partition("\n") if i else ("", "", sec)
        body = WIKILINK_TEXT_RE.sub(lambda m: m.group(2) or m.group(1), body).strip()
        if len(body) < 20:
            continue
        section = head.strip()
        prefix = f"{title} > {section}\n" if section else f"{title}\n"
        pieces = split_with_overlap(prefix, body)
        for part_idx, chunk_text in enumerate(pieces):
            suffix = f"#{section or '개요'}" + (f" ({part_idx + 1})" if len(pieces) > 1 else "")
            out.append({
                "id": f"wiki:{page_id}{suffix}",
                "kind": "wiki",
                "page": page_id,
                "title": title,
                "section": section,
                "text": chunk_text,
                "hash": text_hash(chunk_text),
            })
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
    source: str = "pdf",
    source_file: str | None = None,
) -> tuple[dict, np.ndarray, list[dict], dict]:
    """생성된 위키 문서를 디스크(wiki_uploads, public/data.json, public/bodies, index/)에 증분 반영한다."""
    # 1. 마크다운 원본 보관 (PDF는 <제목>_자료요약.md 형식으로 트래킹)
    safe_name = re.sub(r'[\\/:*?"<>|]+', "_", page_id).strip() or "untitled"
    summary_filename = f"{safe_name}_자료요약.md" if source == "pdf" else f"{safe_name}.md"
    uploads_dir = ROOT / "wiki_uploads"
    uploads_dir.mkdir(exist_ok=True)
    saved_path = uploads_dir / summary_filename
    saved_path.write_text(markdown, encoding="utf-8")

    active_wiki = get_active_wiki_dir()
    if active_wiki.exists():
        local_wiki_dir = active_wiki / kind
        local_wiki_dir.mkdir(parents=True, exist_ok=True)
        (local_wiki_dir / summary_filename).write_text(markdown, encoding="utf-8")

    # 2. 노드 추가 또는 갱신
    nodes: list[dict] = list(data["nodes"])
    by_id = {n["id"]: n for n in nodes}
    bodies_dir = ROOT / "public" / "bodies"
    bodies_dir.mkdir(parents=True, exist_ok=True)

    valid_subject_ids = {s["id"] for s in data["subjects"]}
    subjects = [s for s in subjects if s in valid_subject_ids]
    years = {s[0] for s in subjects if s}
    year = "both" if len(years) > 1 else (next(iter(years)) if years else "none")
    added_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if page_id in by_id:
        node = by_id[page_id]
        body_idx = node.get("bodyIdx")
        if body_idx is None:
            body_idx = max((n.get("bodyIdx", -1) for n in nodes), default=-1) + 1
            node["bodyIdx"] = body_idx
        node["title"] = title
        node["kind"] = kind
        node["subjects"] = subjects
        node["year"] = year
        node["source"] = source
        node["summaryFile"] = summary_filename
        if source_file:
            node["sourceFile"] = source_file
        node["addedAt"] = added_at
    else:
        body_idx = max((n.get("bodyIdx", -1) for n in nodes), default=-1) + 1
        node = {
            "id": page_id,
            "kind": kind,
            "title": title,
            "subjects": subjects,
            "degree": 0,
            "year": year,
            "bodyIdx": body_idx,
            "source": source,
            "summaryFile": summary_filename,
            **({"sourceFile": source_file} if source_file else {}),
            "addedAt": added_at,
        }
        nodes.append(node)
        by_id[page_id] = node

    (bodies_dir / f"{body_idx}.md").write_text(markdown, encoding="utf-8")

    # 3. 위키링크 + 임베딩 연관 개념(유사도 >= 0.78)으로 그래프 엣지 생성
    edge_set = {tuple(sorted((e["source"], e["target"]))) for e in data["edges"]}
    before_edges = len(edge_set)

    linked_targets: set[str] = set()
    for m in LINK_RE.finditer(markdown):
        target = m.group(1).rstrip("\\").strip()
        if target in by_id and target != page_id:
            linked_targets.add(target)

    # 마크다운에 충분히 안 묶였더라도 임베딩 유사도가 높은 상위 개념 자동 연결
    for r in related[:5]:
        if r["id"] in by_id and r["id"] != page_id and r["score"] >= 0.78:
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

    updated_data = {
        **data,
        "nodes": nodes,
        "edges": new_edges,
        "subjectLinks": subject_links,
    }
    (ROOT / "public" / "data.json").write_text(json.dumps(updated_data, ensure_ascii=False), encoding="utf-8")

    # 5. RAG 임베딩 색인 증분 갱신 (새 페이지 청크만 인코딩)
    new_chunks = chunks_from_markdown(page_id, title, markdown)
    keep_idx = [i for i, c in enumerate(chunks) if c["page"] != page_id]
    kept_chunks = [chunks[i] for i in keep_idx]
    kept_emb = emb[keep_idx] if keep_idx else np.empty((0, 384), dtype=np.float32)

    if new_chunks:
        with torch.inference_mode():
            new_vecs = model.encode(
                ["passage: " + c["text"] for c in new_chunks],
                batch_size=64,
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

    # 새 노드의 실제 임베딩 2D 좌표(embPos)도 함께 갱신
    try:
        from project_embeddings import attach_embedding_layout
        attach_embedding_layout(updated_data, updated_chunks, updated_emb)
        (ROOT / "public" / "data.json").write_text(json.dumps(updated_data, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

    summary = {
        "node": node,
        "linkedIds": sorted(linked_targets),
        "edgesAdded": edges_added,
        "chunksAdded": len(new_chunks),
        "savedPath": str(saved_path.relative_to(ROOT)),
    }
    return updated_data, updated_emb, updated_chunks, summary


def delete_wiki_page(
    *,
    page_id: str,
    data: dict,
    chunks: list[dict],
    emb: np.ndarray,
) -> tuple[dict, np.ndarray, list[dict], dict]:
    """위키 페이지를 그래프(public/data.json + public/bodies), RAG 색인(index/),
    그리고 로컬 마크다운 파일(wiki_uploads/ 및 ~/Documents/study-wiki/wiki/)에서 함께 삭제한다."""
    nodes: list[dict] = list(data["nodes"])
    target = next((n for n in nodes if n["id"] == page_id), None)
    if target is None:
        raise KeyError(f"페이지를 찾을 수 없습니다: {page_id}")

    deleted_files: list[str] = []
    safe_name = re.sub(r'[\\/:*?"<>|]+', "_", page_id).strip() or "untitled"
    candidate_names = {f"{page_id}.md", f"{safe_name}.md", f"{safe_name}_자료요약.md"}
    if target.get("summaryFile"):
        candidate_names.add(str(target["summaryFile"]))

    # 1. 로컬 마크다운 파일 삭제 (프로젝트 내 wiki_uploads/ + 로컬 study-wiki/wiki/)
    uploads_dir = (ROOT / "wiki_uploads").resolve()
    if uploads_dir.exists():
        for name in candidate_names:
            p = (uploads_dir / name).resolve()
            if p.is_relative_to(uploads_dir) and p.is_file():
                p.unlink()
                deleted_files.append(str(p.relative_to(ROOT)))

    local_wiki_root = get_active_wiki_dir().resolve()
    if local_wiki_root.exists():
        kind_dir = target.get("kind", "")
        search_dirs = [local_wiki_root / kind_dir] if kind_dir else []
        search_dirs.extend(d for d in local_wiki_root.iterdir() if d.is_dir() and d not in search_dirs)
        for d in search_dirs:
            if not d.exists():
                continue
            for name in candidate_names:
                p = (d / name).resolve()
                if p.is_relative_to(local_wiki_root) and p.is_file():
                    p.unlink()
                    deleted_files.append(str(p))

    # 2. public/bodies/<bodyIdx>.md 삭제
    body_idx = target.get("bodyIdx")
    if body_idx is not None:
        body_path = ROOT / "public" / "bodies" / f"{body_idx}.md"
        if body_path.is_file():
            body_path.unlink()
            deleted_files.append(str(body_path.relative_to(ROOT)))

    # 3. data.json 노드·엣지·임베딩엣지·용어사전 갱신
    new_nodes = [n for n in nodes if n["id"] != page_id]
    by_id = {n["id"]: n for n in new_nodes}
    new_edges = [e for e in data["edges"] if e["source"] != page_id and e["target"] != page_id]
    edges_removed = len(data["edges"]) - len(new_edges)
    new_emb_edges = [
        e for e in data.get("embEdges", [])
        if e["source"] != page_id and e["target"] != page_id
    ]
    new_words = [w for w in data.get("words", []) if w["id"] != page_id]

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

    updated_data = {
        **data,
        "nodes": new_nodes,
        "edges": new_edges,
        "embEdges": new_emb_edges,
        "words": new_words,
        "subjects": new_subjects,
        "subjectLinks": subject_links,
    }
    (ROOT / "public" / "data.json").write_text(json.dumps(updated_data, ensure_ascii=False), encoding="utf-8")

    # 5. RAG 임베딩 색인에서 해당 페이지 청크 제거
    keep_idx = [i for i, c in enumerate(chunks) if c["page"] != page_id]
    chunks_removed = len(chunks) - len(keep_idx)
    updated_chunks = [chunks[i] for i in keep_idx]
    updated_emb = (
        np.ascontiguousarray(emb[keep_idx], dtype=np.float32)
        if keep_idx
        else np.empty((0, 384), dtype=np.float32)
    )
    idx_dir = ROOT / "index"
    idx_dir.mkdir(exist_ok=True)
    np.save(idx_dir / "embeddings.npy", updated_emb)
    (idx_dir / "chunks.json").write_text(json.dumps(updated_chunks, ensure_ascii=False), encoding="utf-8")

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
    emb = np.ascontiguousarray(np.load(ROOT / "index/embeddings.npy"), dtype=np.float32)
    chunks = json.loads((ROOT / "index/chunks.json").read_text(encoding="utf-8"))
    data = json.loads((ROOT / "public/data.json").read_text(encoding="utf-8"))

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
