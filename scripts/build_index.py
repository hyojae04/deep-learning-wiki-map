"""RAG 검색 색인을 만든다: 위키 소제목 조각 → e5 임베딩. (위키가 이미 강의를 개념별로 정리해 두었으므로 PDF는 색인하지 않는다)
실행: .venv/bin/python scripts/build_index.py [위키 폴더 경로] [--force]
결과: index/chunks.json, index/embeddings.npy
- 변경되지 않은 청크는 SHA-256 해시로 기존 임베딩을 재사용해 증분 색인한다.
- 긴 섹션은 단순 절단 대신 문단/줄 경계 기반 오버랩 슬라이딩 윈도우로 분할한다.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from workspace_util import (  # noqa: E402
    ensure_wiki_dir,
    format_passage,
    get_active_wiki_dir,
    get_embedding_model_name,
)

DEFAULT_WIKI = get_active_wiki_dir()
OUT = ROOT / "index"
MODEL = get_embedding_model_name()
MAX_CHARS = 1800  # KURE-v1은 최대 8,192토큰을 지원해 긴 섹션도 문맥 유실 없이 인코딩 가능
OVERLAP_CHARS = 250
SKIP_PAGES = {"index", "log"}
WIKILINK_RE = re.compile(r"\[\[([^\]|#]*)(?:#[^\]|]*)?(?:\\?\|([^\]]*))?\]\]")


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def split_with_overlap(prefix: str, body: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """긴 본문을 잘라 버리지 않고 줄 경계를 존중해 겹치는 청크로 분할한다."""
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


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def wiki_chunks(wiki_dir: Path) -> list[dict]:
    """위키 페이지를 '대제목 > ## 중제목' 단위로 자른다. 첫 조각(한 줄 정의 포함)은 링크 확장에도 쓴다."""
    out = []
    for path in sorted(wiki_dir.rglob("*.md")):
        if path.stem in SKIP_PAGES:
            continue
        text = path.read_text(encoding="utf-8")
        if text.startswith("---"):
            end = text.find("\n---", 3)
            text = text[end + 4:] if end != -1 else text
        title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), path.stem)
        for i, sec in enumerate(re.split(r"^## ", text, flags=re.M)):
            # 첫 구간의 "# 제목" 줄은 접두사와 중복이라 지운다 (제목만 남은 조각이 첫 청크가 되는 것 방지)
            head, _, body = sec.partition("\n") if i else ("", "", re.sub(r"^# .*$", "", sec, count=1, flags=re.M))
            body = WIKILINK_RE.sub(lambda m: m.group(2) or m.group(1), body).strip()
            if len(body) < 20:
                continue
            section = head.strip()
            prefix = f"{title} > {section}\n" if section else f"{title}\n"
            pieces = split_with_overlap(prefix, body)
            for part_idx, chunk_text in enumerate(pieces):
                suffix = f"#{section or '개요'}" + (f" ({part_idx + 1})" if len(pieces) > 1 else "")
                out.append({
                    "id": f"wiki:{path.stem}{suffix}",
                    "kind": "wiki",
                    "page": path.stem,
                    "title": title,
                    "section": section,
                    "text": chunk_text,
                    "hash": text_hash(chunk_text),
                })
    return out


def load_existing_cache() -> tuple[dict[str, np.ndarray], int | None]:
    """기존 색인에서 해시 → 임베딩 매핑을 읽어 증분 색인에 재사용한다. 모델이 바뀌면 캐시를 무효화한다."""
    emb_path = OUT / "embeddings.npy"
    chunks_path = OUT / "chunks.json"
    meta_path = OUT / "model_meta.json"
    if not (emb_path.exists() and chunks_path.exists()):
        return {}, None
    try:
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("model") != MODEL:
                return {}, None
        else:
            # 이전 버전(e5-small) 색인이면 새 모델 전환 시 전체 재색인
            return {}, None
        old_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        old_emb = np.load(emb_path)
        if len(old_chunks) != len(old_emb) or old_emb.ndim != 2 or old_emb.shape[1] == 0:
            return {}, None
        cache: dict[str, np.ndarray] = {}
        for c, vec in zip(old_chunks, old_emb):
            h = c.get("hash") or text_hash(c["text"])
            cache[h] = vec
        return cache, int(old_emb.shape[1])
    except Exception:
        return {}, None


def main():
    parser = argparse.ArgumentParser(description="위키 RAG 검색 색인 생성(증분 지원)")
    parser.add_argument("wiki_dir", nargs="?", default=str(DEFAULT_WIKI), help="위키 폴더 경로")
    parser.add_argument("--force", action="store_true", help="기존 캐시를 무시하고 전체 재색인")
    args = parser.parse_args()

    wiki_dir = Path(args.wiki_dir).expanduser()
    if not wiki_dir.exists():
        raise SystemExit(f"위키 폴더를 찾지 못했습니다: {wiki_dir}")

    chunks = wiki_chunks(wiki_dir)
    assert chunks, "위키 조각이 없습니다"

    cache, cached_dim = ({}, None) if args.force else load_existing_cache()
    to_encode_idx = [i for i, c in enumerate(chunks) if c["hash"] not in cache]
    reused = len(chunks) - len(to_encode_idx)
    print(f"모델: {MODEL} | 위키 조각 {len(chunks)}개 (캐시 재사용 {reused}개 · 신규 임베딩 {len(to_encode_idx)}개)")

    new_emb: np.ndarray | None = None
    emb_dim = cached_dim
    if to_encode_idx:
        device = select_device()
        batch_size = 32 if device in ("cuda", "mps") else 16
        print(f"임베딩 장치: {device} (batch_size={batch_size})")
        model = SentenceTransformer(MODEL, device=device)
        emb_dim = int(model.get_sentence_embedding_dimension() or 1024)
        texts = [format_passage(chunks[i]["text"], MODEL) for i in to_encode_idx]
        with torch.inference_mode():
            new_emb = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            ).astype(np.float32)

    assert emb_dim is not None and emb_dim > 0, "임베딩 차원을 결정하지 못했습니다"
    emb = np.empty((len(chunks), emb_dim), dtype=np.float32)
    for i, c in enumerate(chunks):
        if c["hash"] in cache:
            emb[i] = cache[c["hash"]]
    if new_emb is not None:
        for pos, vec in zip(to_encode_idx, new_emb):
            emb[pos] = vec

    emb = np.ascontiguousarray(emb, dtype=np.float32)
    assert emb.shape == (len(chunks), emb_dim) and np.allclose(np.linalg.norm(emb[:5], axis=1), 1, atol=1e-3)
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "embeddings.npy", emb)
    (OUT / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (OUT / "model_meta.json").write_text(
        json.dumps({"model": MODEL, "dim": emb_dim}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"저장: {OUT}/embeddings.npy {emb.shape}, chunks.json")


if __name__ == "__main__":
    main()
