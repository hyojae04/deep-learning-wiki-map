# 과목 연결 지도 — LLM Wiki 시각화 · 2D 임베딩 공간 탐색 · 위키 RAG 파이프라인

딥러닝응용프로그래밍 프로젝트. 개인 PC(macOS / Windows / Linux)에 설치해 본인 위키 폴더와 개인 OpenAI API 키로 바로 사용할 수 있는 로컬 LLM Wiki 앱입니다.

- **실제 1,024차원 `nlpai-lab/KURE-v1` 문서 통째 임베딩 2D 공간 배치**와 **과목 군집 배치**를 드롭다운 체크박스 필터(`표시 필터` · `세부 과목` · `동음이의어 노드만 보기`)로 비교 탐색하고
- **통합 2단 용어사전**에서 전체 용어·포함 개념 키워드·동음이의어 정n각형($K_n$) 과목별 의미 비교를 한 화면에서 조회하며
- 하단 질문창에서 **영속 멀티턴 SSE 스트리밍 RAG 질의응답**(개인 API 키 · 9종 모델 · `localStorage` 세션 유지 · Hit 문서 노란색 포커스)을 제공하고
- **복수(n개) PDF 업로드(과목 필수 선택 · 새 과목 직접 추가)**·**웹→로컬 문서 삭제**·**로컬 위키 폴더 선택/재색인**까지 앱 안에서 실시간으로 관리합니다.

---

## 1. 초기 기획(초기 버전) 대비 변경 사항

| 영역 | 초기 기획 / 초기 구현 (`5089a5d`) | 현재 최종 구현 | 변경 사유 및 효과 |
|---|---|---|---|
| **위키 전체 그래프 배치** | 과목 원형 앵커 + 위키 링크 2D 단일 뷰 | 1,024차원 `nlpai-lab/KURE-v1` **코사인 t-SNE 2D 투영(`embPos`)** + 의미 유사 이웃 엣지(`embEdges` `k=4` 965개, 과목 순도 80.0% · Modularity `Q=0.636`) + **드롭다운 체크박스 필터(`표시 필터` · `세부 과목` 다중 선택)** + **과목 군집** 전환 | 과목 경계를 넘어 의미 공간을 정밀 필터링하며 탐색 |
| **용어사전 · 동음이의어** | 동음이의어 힘 시뮬레이션과 워드 클라우드가 별도 탭으로 분리 | **통합 2단 용어사전(`GlossaryView.tsx`)**: 좌측 검색·필터·정렬(다의어 우선·언급 빈도·페이지 수·가나다) 테이블 + 우측 정의·**인터랙티브 정n각형($K_n$, Union-Find 추이 폐포)**·뜻 대조표·이웃 개념 | 탐색 흐름 일원화, 152개 용어와 18개 동음이의어를 한 화면에서 비교 |
| **RAG 검색 · 개인 API 키** | 동기 `/api/ask`, `.env` 단일 키·모델 고정, 단일 턴 질의, 전체 `argsort`, 출처 섹션 포함 | 비동기 **멀티턴 SSE 스트리밍 `/api/ask/stream`**, **`localStorage` 영속 대화 세션**(창을 닫아도 대화 유지), **Hit 문서 그래프 노란색 포커스 + 우측 패널 상단 즉시 표시**, 유사도 임계값(`0.50`) 필터링, 사이드바 **개인 OpenAI API 키 설정** + **9종 모델 선택**, 쿼리 LRU 캐시, $O(N)$ `argpartition` | 창을 닫아도 이어지는 대화 세션과 근거 시각화 제공, 반복 질의 `114ms → 0.08ms` |
| **문서 추가 · 삭제 · 폴더 관리** | 수동 마크다운 작성, `~/Documents/study-wiki/wiki` 고정, PDF 업로드 시 과목 자동 추론 | **복수(n개) PDF 업로드(`자료요약.md`, 노란색 노드) + 과목 필수 선택 및 새 과목 직접 추가(`POST /api/subjects`)**, **웹→로컬 문서 삭제(`POST /api/wiki/delete`)**, **크로스 플랫폼 위키 폴더 선택·재색인(`POST /api/workspace/*`)** + OS별 Python 자동 실행기(`run_py.mjs`) | 과목 오분류(자동 추론 오류) 원천 차단, 미등록 과목 즉시 추가 및 macOS/Windows/Linux 공용 관리 |
| **색인 · 렌더링 최적화** | `e5-small`(384d, 512토큰) 섹션 청킹, `public/data.json`(1.45MB)에 본문 포함, SVG 깜빡임 | **`nlpai-lab/KURE-v1`(1,024d, 8,192토큰) 문서 통째 임베딩(364×1,024)** + **SHA-256 증분 색인**, **MPS/CUDA 자동 감지**, `public/bodies/*.md` 온디맨드 분리(**초기 로드 87% 축소**), `eval_embeddings.py` 정량 검증(`Hit@1 96.7%`, `MRR 0.983`) | 한국어 RAG 정확도 대폭 향상, 색인 크기 7배 축소 및 화면 깜빡임 제거 |

---

## 2. 화면 구성 (3개 통합 뷰)

| 화면 | 내용 |
|---|---|
| **위키 전체** | **임베딩 배치**(1,024차원 `KURE-v1` 코사인 t-SNE 2D 투영 + 의미 유사 이웃 엣지 `k=4` 965개)와 **과목 군집**(15개 과목 영역 + 위키 링크) 전환. 하단 우측 **`표시 필터` · `세부 과목`** 드롭다운 체크박스로 개념/강의·학년·과목 범위·세부 과목 필터링, 추가된 PDF 요약은 **노란색 노드**로 표시 |
| **과목 연결** | 15개 과목 사이 54쌍 연결 (선 굵기 = 공유 개념 + 교차 링크 수, 초록 선 = 원리 연결) |
| **용어사전** | 전체 용어(152개) + 동음이의어(18개) **2단 사전형 통합 뷰**. 좌측에서 검색·필터·정렬해 선택하면 우측에 정의·언급 빈도·**정n각형 완전 그래프($K_n$)**(빨간 실선=같은 원리, 초록 점선=이름만 같음)·과목별 뜻 대조표·연관 위키 개념 표시 |

사이드바 상단에서 **PDF 위키 추가**, **API 키 설정(개인 키 · 모델 9종)**, **위키 폴더 관리(폴더 찾아보기 · 자동 재색인)**를 바로 실행할 수 있으며, 문서 상세 패널에서 **문서 삭제(로컬 파일 포함)**도 지원합니다.

---

## 3. 현재 프로젝트 구조 및 파이프라인

### 데이터 · RAG · 자동 위키화 흐름

```text
사용자 선택 위키 폴더 (기본: WIKI_DIR → workspace_config.json → ./wiki 자동 감지)
 ├─ scripts/build_data.py          → public/data.json (메타데이터·키워드) + public/bodies/*.md (온디맨드 분리, NOINDEX_PAGES 제외)
 ├─ scripts/build_index.py         → index/ (363 × 1,024, KURE-v1 문서 통째 임베딩, SHA-256 증분, MPS/CUDA/CPU)
 └─ scripts/project_embeddings.py  → public/data.json에 코사인 t-SNE 2D 좌표(embPos) · 의미 이웃(k=4, 965개) 반영

질문창(src/views/AskBar.tsx) ─ POST /api/ask/stream (SSE, history 멀티턴, X-OpenAI-API-Key/Model) ─▶ scripts/server.py (FastAPI, 127.0.0.1:8000)
  ① 짧은 후속 질문 시 직전 질문 맥락 보강 → 쿼리 임베딩(LRU 캐시) → ② O(N) argpartition top-3 (유사도 ≥ 0.50, 출처·noindex 제외)
  → ③ 링크 확장: 1위 페이지의 [[링크]] 중 질문 유사도 ≥ 0.50 개념 최대 3개 → 근거 즉시 전송 + 그래프 노란색 포커스
  → ④ AsyncOpenAI 멀티턴 스트리밍 답변 생성 → localStorage에 세션 영속 저장 (창을 닫아도 대화 유지)

실시간 위키 관리 API (scripts/server.py + scripts/ingest_pdf.py)
  ├─ POST /api/subjects         (사용자 정의 새 과목 추가 → data.json subjects 즉시 등록)
  ├─ POST /api/ingest/pdf       (과목 필수 지정 + 복수 n개 PDF 업로드 → wiki_uploads/<제목>_자료요약.md + 활성 위키 폴더 동기화)
  ├─ POST /api/wiki/delete      (웹 그래프·RAG 색인 + 로컬 마크다운 파일 동시 삭제)
  └─ GET/POST /api/workspace/*  (OS별 네이티브 폴더 선택기 + 폴더 전환·자동 재색인)
```

### 디렉터리 구조

```text
.
├── index.html                      # 뷰포트 고정(overflow: hidden) 앱 진입 HTML
├── package.json / tsconfig.json    # React 19, Vite 8, TypeScript, Astryx, D3 설정 (OS 공용 npm 스크립트)
├── requirements.txt                # FastAPI, sentence-transformers, torch, scikit-learn, pypdf, openai
├── scripts/
│   ├── run_py.mjs                  # macOS/Windows/Linux .venv Python 자동 감지 실행기 (HF_HUB_DISABLE_XET=1)
│   ├── workspace_util.py           # 크로스 플랫폼 위키 폴더 경로 해석, NOINDEX_PAGES 관리, workspace_config.json
│   ├── build_data.py               # 위키 md → public/data.json + public/bodies/*.md + 개념 하위 키워드 추출
│   ├── build_index.py              # SHA-256 증분 색인 + KURE-v1 문서 통째 임베딩 + CUDA/MPS/CPU 자동 선택
│   ├── project_embeddings.py       # 1,024차원 KURE-v1 페이지 임베딩 → 코사인 t-SNE 2D 좌표 및 k=4 의미 이웃 추출
│   ├── eval_embeddings.py          # e5-small vs KURE-v1 링크 예측 + 30문항 RAG(Hit@k/MRR/NDCG@5) + 군집도 벤치마크
│   ├── ingest_pdf.py               # PDF(n개) 8개 목차 위키화(과목 필수 지정·신규 과목 등록), 문서 삭제(로컬 동기화), 증분 색인 갱신
│   └── server.py                   # FastAPI 서버 (/api/health, /api/ask*, /api/subjects, /api/ingest/pdf, /api/wiki/delete, /api/workspace/*)
├── public/
│   ├── data.json                   # 그래프 노드·링크·2D 임베딩 좌표·의미 이웃·동음이의어·용어 빈도·키워드
│   └── bodies/                     # 클릭 시 온디맨드 로드 + 메모리 캐시
├── index/                          # (gitignore) embeddings.npy (363, 1024), chunks.json, workspace_config.json
└── src/
    ├── main.tsx                    # Astryx 테마·스타일 및 앱 마운트
    ├── lib/
    │   ├── apiKey.ts               # 개인 OpenAI API 키·9종 모델 localStorage 관리 및 요청 헤더 생성
    │   ├── data.ts                 # Wiki 타입, 온디맨드 본문 로더(loadBody), 위키링크 변환, 그래프 토큰 색상
    │   ├── relations.ts            # 동음이의어 같은 원리 / 이름만 같음 판정
    │   └── useZoom.ts              # D3 줌/이동 한계(translateExtent)·ref 기반 리사이즈 훅(useSizeRef)
    ├── pages/
    │   └── Explorer.tsx            # 메인 레이아웃 (3화면 네비, API 키 설정·위키 폴더 관리 Dialog, RAG 대화 복귀 버튼)
    └── views/
        ├── WikiGraph.tsx           # 2D 임베딩 배치 / 과목 군집 전환 + 드롭다운 체크박스 필터 + RAG Hit 노란색 포커스
        ├── GlossaryView.tsx        # 통합 2단 용어사전 (검색·정렬 테이블 + 포함 개념 키워드 + 동음이의어 정n각형 K_n + 뜻 대조표)
        ├── SubjectMap.tsx          # 15개 과목 간 원형 연결 지도
        ├── AskBar.tsx              # 영속 멀티턴 SSE 스트리밍 RAG 질문창 (localStorage 세션 유지 + Hit 문서 상단 표시)
        ├── PdfIngest.tsx           # 복수(n개) PDF 업로드 (과목 필수 선택 · 새 과목 직접 추가) 및 자료요약.md 반영 패널
        ├── panels.tsx              # 온디맨드 본문(PageDetail + 로컬 포함 삭제 Dialog), 동음이의어 상세
        └── types.ts                # 공통 뷰 Props 및 검색 매칭 유틸
```

기술: React 19 + TypeScript + Vite 8, [Astryx](https://github.com/meta/astryx) 디자인 시스템, D3 / Python FastAPI, sentence-transformers, scikit-learn, pypdf

---

## 4. 설치 및 실행 (macOS / Windows / Linux 공용)

준비물: Node.js, Python 3.10+, OpenAI API 키(웹 좌측 사이드바 **API 키 설정**에서 입력하거나 `.env`에 설정; 미입력 시 근거 검색·규칙 기반 정리로 동작)

```bash
npm install
python3 -m venv .venv            # Windows: python -m venv .venv
.venv/bin/pip install -r requirements.txt
# Windows: .venv\Scripts\pip install -r requirements.txt
```

```bash
npm run data     # 위키 md → public/data.json + public/bodies/*.md 생성 (폴더 지정: npm run data -- /path/to/wiki)
npm run index    # 검색 색인 만들기 (SHA-256 증분 색인, --force로 전체 재색인)
npm run project  # 실제 임베딩 2D/3D 좌표(t-SNE) 및 의미 유사 엣지 계산
npm run server   # RAG · 위키 관리 서버 켜기 (터미널 1, http://127.0.0.1:8000)
npm run dev      # 웹 켜기 (터미널 2, http://localhost:5173)
```

웹 실행 후 좌측 사이드바의 **위키 폴더 관리**에서 본인 컴퓨터의 마크다운 폴더를 선택하고, **API 키 설정**에서 개인 OpenAI API 키와 원하는 모델을 지정해 바로 사용할 수 있습니다.

## 주의

- `.env`(API 키)와 `index/`는 커밋하지 않습니다. 개인 API 키는 각 사용자 브라우저(`localStorage`)에만 저장됩니다.
- 로컬 개인용 앱(`127.0.0.1` 바인딩)으로 설계되어 있으므로, 외부 공개 서버에 그대로 노출하지 않습니다.
