"""RAG 질문 서버. 실행: .venv/bin/python scripts/server.py  (http://127.0.0.1:8000)

POST /api/ask  {"question": "..."}
  위키 소제목 top-3(페이지마다 1개) + 1위 위키 페이지의 [[링크]]를 따라간 개념 최대 3개
"""
import json
import os
from pathlib import Path

import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # OPENAI_API_KEY, OPENAI_MODEL — 키는 이 서버만 읽고 웹 화면으로 보내지 않는다

model = SentenceTransformer("intfloat/multilingual-e5-small")
emb = np.load(ROOT / "index/embeddings.npy")
chunks = json.loads((ROOT / "index/chunks.json").read_text(encoding="utf-8"))
assert len(chunks) == len(emb), "색인이 맞지 않습니다. scripts/build_index.py를 다시 실행하세요"
FIRST_CHUNK = {}  # 위키 페이지 → 첫 조각(한 줄 정의가 들어 있음)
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


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def source(i: int, scores: np.ndarray, via: str) -> dict:
    c = chunks[i]
    keep = {k: c[k] for k in ("id", "title", "page", "section")}
    return {**keep, "score": round(float(scores[i]), 3), "via": via, "text": c["text"][:400]}


app = FastAPI()


@app.get("/api/health")
def health():
    return {"chunks": len(chunks), "llm": bool(os.getenv("OPENAI_API_KEY"))}


@app.post("/api/ask")
def ask(req: Ask):
    q = model.encode(["query: " + req.question], normalize_embeddings=True)[0]
    scores = emb @ q  # 정규화된 벡터의 내적 = 코사인 유사도
    # 위키 top-3: 한 페이지의 소제목이 독차지하지 않도록 페이지마다 가장 비슷한 조각 하나만 쓴다
    wiki_top, seen_pages = [], set()
    for i in np.argsort(-scores)[:60]:
        if chunks[i]["page"] not in seen_pages:
            seen_pages.add(chunks[i]["page"])
            wiki_top.append(int(i))
        if len(wiki_top) == 3:
            break
    picked = [(i, "위키 검색") for i in wiki_top]
    # 링크 확장: 1위 위키 페이지가 [[링크]]로 가리키는 개념 중 질문과 가장 비슷한 것 최대 3개
    first_page = chunks[wiki_top[0]]["page"]
    linked = sorted((p for p in NBR.get(first_page, ()) if KIND.get(p) == "concepts" and p not in seen_pages and p in FIRST_CHUNK),
                    key=lambda p: -scores[FIRST_CHUNK[p]])[:3]
    picked += [(FIRST_CHUNK[p], f"링크 확장 ({first_page} →)") for p in linked]
    sources = [source(i, scores, via) for i, via in picked]

    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return {"answer": None, "note": ".env에 OPENAI_API_KEY가 없어 근거 검색 결과만 보여 줍니다.", "sources": sources}
    context = "\n\n".join(f"[{n}] ({s['title']}) {chunks[i]['text']}" for n, ((i, _), s) in enumerate(zip(picked, sources), 1))
    from openai import OpenAI  # 키가 있을 때만 불러온다
    try:
        res = OpenAI(api_key=key).chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"[근거]\n{context}\n\n[질문] {req.question}"}])
        answer = res.choices[0].message.content
    except Exception as e:  # 모델 이름 오류·한도 초과 등은 화면에 그대로 알린다
        return {"answer": None, "note": f"LLM 호출 실패: {e}", "sources": sources}
    return {"answer": answer, "sources": sources, "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini")}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
