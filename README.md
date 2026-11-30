# 과목 연결 지도 — LLM Wiki 시각화 · 임베딩 공간 탐색 · 위키 RAG 파이프라인

딥러닝응용프로그래밍 프로젝트. 여러 과목의 강의를 정리한 개인 위키(LLM Wiki)를 바탕으로

- **실제 384차원 `multilingual-e5-small` 임베딩 공간 배치**와 **과목 군집 배치**를 비교 탐색하고
- 하단 질문창에서 **SSE 실시간 스트리밍 RAG 질의응답**을 제공하며
- **새 PDF(복수 n개) 업로드** 또는 **위키에 없는 질의**를 8개 표준 목차의 위키 문서로 자동 정리·연결해 그래프와 RAG 색인에 즉시 반영합니다.

## 화면

| 화면 | 내용 |
|---|---|
| 위키 전체 | **임베딩 배치**(384차원 코사인 t-SNE 2D 투영 + 의미 유사 이웃 엣지)와 **과목 군집**(15개 과목 영역 + 위키 링크) 전환. 새로 추가된 PDF `자료요약.md`는 **노란색 노드**로 트래킹 |
| 동음이의어 | 18개 동음이의어를 뜻 개수에 따른 정n각형 완전 그래프로 무작위 분산 배치. **빨간 실선 = 같은 원리**(추이적 동치 포함), **초록 점선 = 이름만 같음** |
| 과목 연결 | 15개 과목 사이 연결 (선 굵기 = 공유 개념 + 교차 링크 수) |
| 용어 클라우드 | 용어사전 152개 **클라우드** 및 본문 **출현 빈도 랭킹**(출현 횟수순 · 등장 페이지순 · 위키 연결순) 전환 |

화면마다 검색하면 그 화면 안에서 찾아 해당 영역을 확대합니다.

## 구조

```text
위키 md (~/Documents/study-wiki/wiki)
 ├─ scripts/build_data.py          → public/data.json (192KB) + public/bodies/*.md (본문 온디맨드 분리)
 ├─ scripts/build_index.py         → index/ (SHA-256 해시 증분 색인, 오버랩 청킹, MPS/CUDA 자동 감지)
 └─ scripts/project_embeddings.py  → public/data.json에 코사인 t-SNE 2D 좌표(embPos) · 의미 이웃(embEdges) 반영

질문창(src/views/AskBar.tsx) ─ POST /api/ask/stream (SSE) ─▶ scripts/server.py (FastAPI, 127.0.0.1:8000)
  ① 쿼리 임베딩(query:, LRU 캐시) → ② O(N) argpartition top-3 (출처 제외, 페이지당 1개)
  → ③ 링크 확장: 1위 페이지의 [[링크]] 중 유사 개념 최대 3개 → 근거 즉시 전송
  → ④ AsyncOpenAI 싱글턴 스트리밍 답변 생성 → 미수록 주제 감지 시 위키 추가 확인 팝업 표시

새 자료 자동 정리·연결 파이프라인 (scripts/ingest_pdf.py)
  ├─ POST /api/ingest/pdf   (복수 PDF 업로드 → wiki_uploads/<제목>_자료요약.md → 노란색 노드 시각화)
  └─ POST /api/ingest/query (위키에 없는 질의 → 확인 팝업 허용 시 8개 목차 새 위키 생성·연결)
     공통 8개 목차: 한 줄 정의 · 쉬운 비유 · 원리 · 왜 필요한가 · 활용 · 한계 · 관련 개념([[링크]]) · 출처
```

| 폴더 | 내용 |
|---|---|
| `src/pages/Explorer.tsx` | 전체 화면 (메모이제이션된 사이드바·상태바, 그래프, 설명 패널, 질문창) |
| `src/views/` | 화면 4개(`WikiGraph`, `HomonymGraph`, `SubjectMap`, `WordCloud`), `AskBar`, `PdfIngest`, `panels` |
| `src/lib/` | 온디맨드 본문 로더(`data.ts`), D3 줌/리사이즈 훅(`useZoom.ts`), 동음이의어 관계 판정(`relations.ts`) |
| `scripts/` | 데이터·증분 색인·임베딩 2D 투영·PDF/질의 위키화 파이프라인, FastAPI RAG 서버 |

기술: React 19 + TypeScript + Vite, [Astryx](https://github.com/meta/astryx) 디자인 시스템, D3, d3-cloud / Python FastAPI, sentence-transformers, scikit-learn, pypdf

## 실행

준비물: Node.js, Python 3.12, OpenAI API 키(답변 생성 및 LLM 요약용, 없으면 근거 검색 및 규칙 기반 정리로 동작)

```bash
npm install
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # OPENAI_API_KEY 입력, OPENAI_MODEL은 기본 gpt-4o-mini
```

```bash
npm run index    # 검색 색인 만들기 (SHA-256 증분 색인, --force로 전체 재색인)
npm run project  # 실제 임베딩 2D 좌표(t-SNE) 및 의미 유사 엣지 계산
npm run server   # RAG·PDF 정리 서버 켜기 (터미널 1, http://127.0.0.1:8000)
npm run dev      # 웹 켜기 (터미널 2, http://localhost:5173)
```

CLI로 PDF를 바로 위키에 정리·연결하려면:

```bash
npm run ingest -- path/to/lecture.pdf
```

## 주의

- `.env`(API 키)는 커밋하지 않습니다. 키는 로컬 서버만 읽고 웹 화면으로 보내지 않습니다.
- `public/data.json`과 `public/bodies/*.md`에 위키 본문(강의 내용 요약)이 들어 있으므로 저장소를 공개하지 않습니다.
