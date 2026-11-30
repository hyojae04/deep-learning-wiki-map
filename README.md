# 과목 연결 지도 — LLM Wiki 시각화와 위키 RAG 질문

딥러닝응용프로그래밍 프로젝트. 여러 과목의 강의를 정리한 개인 위키(LLM Wiki)를 바탕으로

- 개념·과목 사이의 연결을 그래프로 보여 주고
- 하단 질문창에서 위키를 근거로 답하는 RAG 질의응답을 제공합니다.

## 화면

| 화면 | 내용 |
|---|---|
| 위키 전체 | 위키 페이지 353개와 링크를 과목별 군집으로 배치. 여러 과목에 걸친 개념은 군집 사이 가운데에 놓임 |
| 동음이의어 | 용어 → 분야별 뜻 → 근거 페이지. 빨간 실선 = 같은 원리, 초록 점선 = 이름만 같음 |
| 과목 연결 | 15개 과목 사이 연결 (선 굵기 = 공유 개념 + 교차 링크 수) |
| 용어 클라우드 | 용어사전 152개, 크기 = 위키에서 연결된 수 |

화면마다 검색하면 그 화면 안에서 찾아 해당 영역을 확대합니다.

## 구조

```
위키 md (~/Documents/study-wiki/wiki)
 ├─ scripts/build_data.py  → public/data.json        (시각화용 노드·링크·용어사전)
 └─ scripts/build_index.py → index/ (gitignore)      (## 소제목 조각, multilingual-e5-small 임베딩)

질문창(src/views/AskBar.tsx) ─ POST /api/ask ─▶ scripts/server.py (FastAPI, 127.0.0.1:8000)
  ① 질문 임베딩(query:) → ② 코사인 유사도 top-3 (페이지당 1개)
  → ③ 링크 확장: 1위 페이지의 [[링크]] 중 질문과 비슷한 개념 3개
  → ④ OpenAI 모델로 답변 생성 → 답 + 근거를 오른쪽 패널에 표시
```

| 폴더 | 내용 |
|---|---|
| `src/pages/Explorer.tsx` | 전체 화면 (사이드바, 그래프, 설명 패널, 질문창) |
| `src/views/` | 화면 4개, 질문창, 패널 |
| `src/lib/` | 데이터 불러오기, 확대/이동, 동음이의어 관계 판정 |
| `scripts/` | 데이터·색인 생성, RAG 서버 |

기술: React 19 + Vite, [Astryx](https://github.com/meta/astryx) 디자인 시스템, [Motion](https://motion.dev/), D3, d3-cloud / Python FastAPI, sentence-transformers

## 실행

준비물: Node.js, Python 3.12, OpenAI API 키(답변 생성용, 없으면 근거 검색만 동작)

```bash
npm install
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # OPENAI_API_KEY 입력, OPENAI_MODEL은 기본 gpt-4o-mini
```

```bash
npm run index    # 검색 색인 만들기 (처음 한 번, 위키가 바뀌면 다시)
npm run server   # RAG 서버 켜기 (터미널 1)
npm run dev      # 웹 켜기 (터미널 2) → http://localhost:5173
```

위키가 바뀌면 `npm run data`로 시각화 데이터도 다시 만듭니다. 위키 위치가 다르면 `python3 scripts/build_data.py <위키 폴더>`처럼 경로를 넘깁니다(`build_index.py`는 `~/Documents/study-wiki/wiki` 고정).

## 주의

- `.env`(API 키)는 커밋하지 않습니다. 키는 로컬 서버만 읽고 웹 화면으로 보내지 않습니다.
- `public/data.json`에 위키 본문(강의 내용 요약)이 들어 있으므로 저장소를 공개하지 않습니다.
