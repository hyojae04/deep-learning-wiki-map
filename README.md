# 과목 연결 지도 — LLM Wiki 시각화 · 2D/3D 임베딩 공간 탐색 · 위키 RAG 파이프라인

딥러닝응용프로그래밍 프로젝트. 개인 PC(macOS / Windows / Linux)에 설치해 본인 위키 폴더와 개인 OpenAI API 키로 바로 사용할 수 있는 로컬 LLM Wiki 앱입니다.

- **실제 1,024차원 `nlpai-lab/KURE-v1` 임베딩 2D/3D 공간 배치(3D 좌표평면 포함)**와 **과목 군집 배치**를 비교 탐색하고
- **통합 2단 용어사전**에서 전체 용어·출현 빈도·동음이의어 정n각형($K_n$) 과목별 의미 비교를 한 화면에서 조회하며
- 하단 질문창에서 **SSE 실시간 스트리밍 RAG 질의응답**(개인 API 키 · 9종 모델 선택 지원)을 제공하고
- **복수(n개) PDF 업로드**·**미수록 질의 위키화**·**웹→로컬 문서 삭제**·**로컬 위키 폴더 선택/재색인**까지 앱 안에서 실시간으로 관리합니다.

---

## 1. 초기 기획(초기 버전) 대비 변경 사항

| 영역 | 초기 기획 / 초기 구현 (`5089a5d`) | 현재 최종 구현 | 변경 사유 및 효과 |
|---|---|---|---|
| **위키 전체 그래프 배치** | 과목 원형 앵커 + 위키 링크 2D 단일 뷰 | **2D/3D 전환**(우측 하단 버튼): 1,024차원 `nlpai-lab/KURE-v1` **코사인 t-SNE 2D/3D 투영(`embPos`, `embPos3d`)** + 의미 유사 이웃 엣지(`embEdges` `k=3` 758개, 링크 예측 F1 최고점) + **3D 직교 좌표평면(XZ/XY/YZ 격자 + X/Y/Z 축)** + 기존 **과목 군집** 전환 | 과목 경계를 넘어 2D·3D 의미 공간을 직관적으로 탐색 |
| **용어사전 · 동음이의어** | 동음이의어 힘 시뮬레이션과 워드 클라우드가 별도 탭으로 분리 | **통합 2단 용어사전(`GlossaryView.tsx`)**: 좌측 검색·필터·정렬(다의어 우선·언급 빈도·페이지 수·가나다) 테이블 + 우측 정의·**인터랙티브 정n각형($K_n$, Union-Find 추이 폐포)**·뜻 대조표·이웃 개념 | 탐색 흐름 일원화, 152개 용어와 18개 동음이의어를 한 화면에서 비교 |
| **RAG 검색 · 개인 API 키** | 동기 `/api/ask`, `.env` 단일 키·모델 고정, 전체 `argsort`, 출처 섹션 포함 | 비동기 **SSE 스트리밍 `/api/ask/stream`**, 사이드바 **개인 OpenAI API 키 설정(`localStorage` → `X-OpenAI-API-Key` 헤더)** + **9종 모델 선택**(`gpt-4o-mini`~`gpt-5`/`o4-mini`, 추론 모델 호환), 쿼리 LRU 캐시, $O(N)$ `argpartition`, 출처/참고 제외 | 누구나 본인 API 키와 원하는 모델로 바로 사용 가능, 반복 질의 `114ms → 0.08ms` |
| **문서 추가 · 삭제 · 폴더 관리** | 수동 마크다운 작성, `~/Documents/study-wiki/wiki` 고정, macOS 전용 | **복수(n개) PDF 업로드(`자료요약.md`, 노란색 노드)**, **미수록 질의 확인 팝업 위키 생성**, **웹→로컬 문서 삭제(`POST /api/wiki/delete`)**, **크로스 플랫폼 위키 폴더 선택·재색인(`POST /api/workspace/*`)** + OS별 Python 자동 실행기(`run_py.mjs`) | macOS/Windows/Linux 어디서든 본인 마크다운 폴더로 즉시 실행·관리 |
| **색인 · 렌더링 최적화** | `e5-small`(384d, 512토큰) 전체 재색인, `public/data.json`(1.45MB)에 본문 포함, SVG 깜빡임 | **`nlpai-lab/KURE-v1`(1,024d, 8,192토큰)** 전환 + **SHA-256 증분 색인**, `1,800자/250자` 오버랩 청킹, **MPS/CUDA 자동 감지**, `public/bodies/*.md` 온디맨드 분리(**초기 로드 87% 축소**), `eval_embeddings.py` 정량 검증(`Hit@1 +23.4%p`, `Margin 4.4배`) | 한국어 RAG 검색 정확도 대폭 향상 및 초기 로딩·화면 깜빡임 제거 |

---

## 2. 화면 구성 (3개 통합 뷰)

| 화면 | 내용 |
|---|---|
| **위키 전체** | **임베딩 배치**(1,024차원 `KURE-v1` 코사인 t-SNE 2D/3D 투영 + 의미 유사 이웃 엣지 `k=3` 758개)와 **과목 군집**(15개 과목 영역 + 위키 링크) 전환. 우측 하단 **`3D 보기 / 2D 보기`** 버튼으로 3D 좌표평면 공간 탐색, 추가된 PDF 요약은 **노란색 노드**로 표시 |
| **과목 연결** | 15개 과목 사이 54쌍 연결 (선 굵기 = 공유 개념 + 교차 링크 수, 초록 선 = 원리 연결) |
| **용어사전** | 전체 용어(152개) + 동음이의어(18개) **2단 사전형 통합 뷰**. 좌측에서 검색·필터·정렬해 선택하면 우측에 정의·언급 빈도·**정n각형 완전 그래프($K_n$)**(빨간 실선=같은 원리, 초록 점선=이름만 같음)·과목별 뜻 대조표·연관 위키 개념 표시 |

사이드바 상단에서 **PDF 위키 추가**, **API 키 설정(개인 키 · 모델 9종)**, **위키 폴더 관리(폴더 찾아보기 · 자동 재색인)**를 바로 실행할 수 있으며, 문서 상세 패널에서 **문서 삭제(로컬 파일 포함)**도 지원합니다.

---

## 3. 현재 프로젝트 구조 및 파이프라인

### 데이터 · RAG · 자동 위키화 흐름

```text
사용자 선택 위키 폴더 (기본: WIKI_DIR → workspace_config.json → ./wiki 자동 감지)
 ├─ scripts/build_data.py          → public/data.json (메타데이터) + public/bodies/*.md (온디맨드 분리)
 ├─ scripts/build_index.py         → index/ (2,668 × 1,024, KURE-v1, SHA-256 증분, 1800/250 오버랩, MPS/CUDA/CPU)
 └─ scripts/project_embeddings.py  → public/data.json에 코사인 t-SNE 2D/3D 좌표(embPos, embPos3d) · 의미 이웃(k=3, 758개) 반영

질문창(src/views/AskBar.tsx) ─ POST /api/ask/stream (SSE, X-OpenAI-API-Key/Model) ─▶ scripts/server.py (FastAPI, 127.0.0.1:8000)
  ① 쿼리 임베딩(query:, LRU 캐시) → ② O(N) argpartition top-3 (출처 제외, 페이지당 1개)
  → ③ 링크 확장: 1위 페이지의 [[링크]] 중 유사 개념 최대 3개 → 근거 즉시 전송
  → ④ AsyncOpenAI 스트리밍 답변 생성 → 미수록 주제 감지 시 위키 추가 확인 팝업 표시

실시간 위키 관리 API (scripts/server.py + scripts/ingest_pdf.py)
  ├─ POST /api/ingest/pdf       (복수 n개 PDF 업로드 → wiki_uploads/<제목>_자료요약.md + 활성 위키 폴더 동기화)
  ├─ POST /api/ingest/query     (위키에 없는 질의 → 확인 팝업 허용 시 8개 목차 새 위키 생성·연결)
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
│   ├── run_py.mjs                  # macOS/Windows/Linux .venv Python 자동 감지 실행기
│   ├── workspace_util.py           # 크로스 플랫폼 위키 폴더 경로 해석 및 workspace_config.json 관리
│   ├── build_data.py               # 위키 md → public/data.json + public/bodies/*.md (일반 md 폴더도 자동 지원)
│   ├── build_index.py              # SHA-256 증분 색인 + 900/150 오버랩 청킹 + CUDA/MPS/CPU 자동 선택
│   ├── project_embeddings.py       # 1,024차원 KURE-v1 페이지 임베딩 → 코사인 t-SNE 2D/3D 좌표 및 k=3 의미 이웃 추출
│   ├── eval_embeddings.py          # e5-small vs KURE-v1 링크 예측(ROC-AUC/F1) + 실전 30문항 RAG(Hit@k/MRR/NDCG@5) 벤치마크
│   ├── ingest_pdf.py               # PDF(n개)/질의 8개 목차 위키화, 문서 삭제(로컬 동기화), 증분 색인 갱신
│   └── server.py                   # FastAPI 서버 (/api/health, /api/ask*, /api/ingest/*, /api/wiki/delete, /api/workspace/*)
├── public/
│   ├── data.json                   # 그래프 노드·링크·2D/3D 임베딩 좌표·의미 이웃·동음이의어·용어 빈도
│   └── bodies/                     # 클릭 시 온디맨드 로드 + 메모리 캐시
├── index/                          # (gitignore) embeddings.npy (2976, 384), chunks.json, workspace_config.json
└── src/
    ├── main.tsx                    # Astryx 테마·스타일 및 앱 마운트
    ├── lib/
    │   ├── apiKey.ts               # 개인 OpenAI API 키·9종 모델 localStorage 관리 및 요청 헤더 생성
    │   ├── data.ts                 # Wiki 타입(embPos3d 포함), 온디맨드 본문 로더(loadBody), 위키링크 변환
    │   ├── relations.ts            # 동음이의어 같은 원리 / 이름만 같음 판정
    │   └── useZoom.ts              # D3 줌/이동 한계(translateExtent)·ref 기반 리사이즈 훅(useSizeRef)
    ├── pages/
    │   └── Explorer.tsx            # 메인 레이아웃 (3화면 네비, API 키 설정·위키 폴더 관리 Dialog, 2D/3D 토글)
    └── views/
        ├── WikiGraph.tsx           # 2D 임베딩 배치 / 과목 군집 전환 + 노란색 PDF 노드 트래킹
        ├── WikiGraph3D.tsx         # 3D Canvas 임베딩/과목 그래프 + 3D 직교 좌표평면(XZ/XY/YZ) + 반발 간격 보정
        ├── GlossaryView.tsx        # 통합 2단 용어사전 (검색·정렬 테이블 + 동음이의어 정n각형 K_n + 뜻 대조표)
        ├── SubjectMap.tsx          # 15개 과목 간 원형 연결 지도
        ├── AskBar.tsx              # SSE 스트리밍 RAG 질문창 + 미수록 주제 위키 추가 확인 팝업
        ├── PdfIngest.tsx           # 복수(n개) PDF 업로드 및 자료요약.md 반영 패널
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
