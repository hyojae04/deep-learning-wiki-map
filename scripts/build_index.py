"""RAG 검색 색인을 만든다: 위키 소제목 조각 → e5 임베딩. (위키가 이미 강의를 개념별로 정리해 두었으므로 PDF는 색인하지 않는다)
실행: .venv/bin/python scripts/build_index.py  (결과: index/chunks.json, index/embeddings.npy)
"""
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
STUDY = Path.home() / "Documents/study-wiki"
WIKI = STUDY / "wiki"
OUT = ROOT / "index"
MODEL = "intfloat/multilingual-e5-small"  # 수업 12주차 RAG 실습과 같은 모델
MAX_CHARS = 1200  # e5-small 입력 한도(512토큰)를 넘지 않도록 자른다
SKIP_PAGES = {"index", "log"}


def wiki_chunks():
    """위키 페이지를 '## 소제목' 단위로 자른다. 첫 조각(한 줄 정의 포함)은 링크 확장에도 쓴다."""
    out = []
    for path in sorted(WIKI.rglob("*.md")):
        if path.stem in SKIP_PAGES:
            continue
        text = path.read_text(encoding="utf-8")
        if text.startswith("---"):
            end = text.find("\n---", 3)
            text = text[end + 4:] if end != -1 else text
        title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), path.stem)
        for i, sec in enumerate(re.split(r"^## ", text, flags=re.M)):
            head, _, body = sec.partition("\n") if i else ("", "", sec)
            body = re.sub(r"\[\[([^\]|#]*)(?:#[^\]|]*)?(?:\\?\|([^\]]*))?\]\]", lambda m: m.group(2) or m.group(1), body).strip()
            if len(body) < 20:
                continue
            out.append({
                "id": f"wiki:{path.stem}#{head.strip() or '개요'}", "kind": "wiki", "page": path.stem,
                "title": title, "section": head.strip(), "text": f"{title} > {head.strip()}\n{body}"[:MAX_CHARS],
            })
    return out


def main():
    chunks = wiki_chunks()
    assert chunks, "위키 조각이 없습니다"
    print(f"위키 조각 {len(chunks)}")
    model = SentenceTransformer(MODEL)
    # e5는 문서 앞에 'passage: ', 질문 앞에 'query: '를 붙인다. 정규화하면 내적 = 코사인 유사도
    emb = model.encode(["passage: " + c["text"] for c in chunks], batch_size=64,
                       normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    assert emb.shape == (len(chunks), 384) and np.allclose(np.linalg.norm(emb[:5], axis=1), 1, atol=1e-3)
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "embeddings.npy", emb)
    (OUT / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    print(f"저장: {OUT}/embeddings.npy {emb.shape}, chunks.json")


if __name__ == "__main__":
    main()
