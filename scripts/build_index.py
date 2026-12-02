"""RAG 검색 색인을 만든다: 위키 마크다운 문서 전체 → KURE-v1 (1024차원, 최대 8,192토큰) 임베딩.
실행: npm run index [-- 위키폴더] [--force]
결과: index/workspaces/<hash>/{chunks.json, embeddings.npy, model_meta.json} (+ 활성 index/ 미러)
- 숨김/시스템 폴더를 제외하고 build_data.py와 동일한 page ID 규칙을 적용한다.
- 변경되지 않은 문서는 SHA-256 해시로 기존 임베딩을 재사용해 증분 색인한다.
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
    NOINDEX_PAGES,
    format_passage,
    get_active_wiki_dir,
    get_embedding_model_name,
    get_legacy_cache_dir,
    get_workspace_store_dir,
    iter_wiki_markdown_files,
    resolve_page_ids,
    strip_frontmatter,
)

DEFAULT_WIKI = get_active_wiki_dir()
OUT = ROOT / "index"
MODEL = get_embedding_model_name()
SKIP_PAGES = NOINDEX_PAGES
WIKILINK_RE = re.compile(r"\[\[([^\]|#]*)(?:#[^\]|]*)?(?:\\?\|([^\]]*))?\]\]")


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def wiki_documents(wiki_dir: Path) -> list[dict]:
    """위키 페이지 전체(출처/참고 섹션 제외)를 문서당 1개 임베딩 단위로 구성한다."""
    out = []
    md_files = iter_wiki_markdown_files(wiki_dir)
    for page_id, path in resolve_page_ids(wiki_dir, md_files):
        if path.stem in SKIP_PAGES:
            continue
        _, text = strip_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
        title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), path.stem)

        kept_parts: list[str] = []
        for i, sec in enumerate(re.split(r"^## ", text, flags=re.M)):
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

        full_body = WIKILINK_RE.sub(lambda m: m.group(2) or m.group(1), "\n\n".join(kept_parts)).strip()
        if len(full_body) < 20:
            continue
        doc_text = f"{title}\n\n{full_body}"
        out.append({
            "id": f"wiki:{page_id}#전체",
            "kind": "wiki",
            "page": page_id,
            "title": title,
            "section": "전체",
            "text": doc_text,
            "hash": text_hash(doc_text),
        })
    return out


def _load_cache_from(cache_dir: Path) -> tuple[dict[str, np.ndarray], int | None]:
    emb_path = cache_dir / "embeddings.npy"
    chunks_path = cache_dir / "chunks.json"
    meta_path = cache_dir / "model_meta.json"
    if not (emb_path.exists() and chunks_path.exists() and meta_path.exists()):
        return {}, None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model") != MODEL:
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


def load_existing_cache(wiki_dir: Path) -> tuple[dict[str, np.ndarray], int | None]:
    """워크스페이스 독립 저장소(index/workspaces/<hash>), 이전 캐시(index/cache/<hash>),
    활성 색인(index/)에서 해시 → 임베딩을 병합 재사용한다."""
    merged: dict[str, np.ndarray] = {}
    dim: int | None = None
    for d in (OUT, get_legacy_cache_dir(wiki_dir), get_workspace_store_dir(wiki_dir)):
        part, part_dim = _load_cache_from(d)
        if part_dim and dim is None:
            dim = part_dim
        merged.update(part)
    return merged, dim


def save_index_files(target_dir: Path, emb: np.ndarray, docs: list[dict], emb_dim: int) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    np.save(target_dir / "embeddings.npy", emb)
    (target_dir / "chunks.json").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    (target_dir / "model_meta.json").write_text(
        json.dumps({"model": MODEL, "dim": emb_dim}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="위키 문서 전체 임베딩 RAG 색인 생성(증분 지원)")
    parser.add_argument("wiki_dir", nargs="?", default=str(DEFAULT_WIKI), help="위키 폴더 경로")
    parser.add_argument("--force", action="store_true", help="기존 캐시를 무시하고 전체 재색인")
    args = parser.parse_args()

    wiki_dir = Path(args.wiki_dir).expanduser()
    if not wiki_dir.exists():
        raise SystemExit(f"위키 폴더를 찾지 못했습니다: {wiki_dir}")

    store_dir = get_workspace_store_dir(wiki_dir)
    docs = wiki_documents(wiki_dir)
    if not docs:
        _, cached_dim = ({}, None) if args.force else load_existing_cache(wiki_dir)
        emb_dim = cached_dim or 1024
        emb = np.empty((0, emb_dim), dtype=np.float32)
        save_index_files(store_dir, emb, [], emb_dim)
        save_index_files(OUT, emb, [], emb_dim)
        print(f"빈 위키 폴더: 빈 색인 저장 ({store_dir.relative_to(ROOT)}/embeddings.npy {emb.shape})")
        return

    cache, cached_dim = ({}, None) if args.force else load_existing_cache(wiki_dir)
    to_encode_idx = [i for i, c in enumerate(docs) if c["hash"] not in cache]
    reused = len(docs) - len(to_encode_idx)
    print(f"모델: {MODEL} | 문서 {len(docs)}개 (캐시 재사용 {reused}개 · 신규 임베딩 {len(to_encode_idx)}개)")

    new_emb: np.ndarray | None = None
    emb_dim = cached_dim
    if to_encode_idx:
        device = select_device()
        batch_size = 16 if device in ("cuda", "mps") else 8
        print(f"임베딩 장치: {device} (batch_size={batch_size})")
        model = SentenceTransformer(MODEL, device=device)
        emb_dim = int(model.get_embedding_dimension() or 1024)
        texts = [format_passage(docs[i]["text"], MODEL) for i in to_encode_idx]
        with torch.inference_mode():
            new_emb = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            ).astype(np.float32)

    assert emb_dim is not None and emb_dim > 0, "임베딩 차원을 결정하지 못했습니다"
    emb = np.empty((len(docs), emb_dim), dtype=np.float32)
    for i, c in enumerate(docs):
        if c["hash"] in cache:
            emb[i] = cache[c["hash"]]
    if new_emb is not None:
        for pos, vec in zip(to_encode_idx, new_emb):
            emb[pos] = vec

    emb = np.ascontiguousarray(emb, dtype=np.float32)
    assert emb.shape == (len(docs), emb_dim) and np.allclose(np.linalg.norm(emb[:5], axis=1), 1, atol=1e-3)
    save_index_files(store_dir, emb, docs, emb_dim)
    save_index_files(OUT, emb, docs, emb_dim)
    print(f"저장: {store_dir.relative_to(ROOT)}/embeddings.npy {emb.shape}, chunks.json")


if __name__ == "__main__":
    main()
