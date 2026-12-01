# 개발 · 연구 로그 (Development & Research Log)

- **프로젝트**: 과목 연결 지도 — LLM Wiki 시각화 · 임베딩 공간 탐색 · 위키 RAG 파이프라인
- **기간**: 2026-11-30 ~ 2026-12-01
- **저장소**: `hyojae04/deep-learning-wiki-map` (`main`)

---

## 1. 프로젝트 타임라인 (커밋 기준)

| 단계 | 일자 | 커밋 | 핵심 작업 |
|---|---|---|---|
| **Phase 0** | 2026-11-30 | `137680e` ~ `5089a5d` | 초기 위키 시각화 앱 구축 (React + Vite + Astryx + D3, `e5-small` 384d + 동기 `/api/ask`) |
| **Phase 1** | 2026-11-30 | `96be91b` | RAG/렌더링 성능 최적화(SSE 스트리밍, LRU 캐시, `argpartition`, 본문 온디맨드 분리 -87%), PDF·질의 8목차 자동 위키화 파이프라인 구축 |
| **Phase 2** | 2026-12-01 | `8f05fac` ~ `51d16ae` | 실제 임베딩 2D t-SNE 배치, 동음이의어 정n각형 완전 그래프($K_n$) + Union-Find 추이 폐포, SVG GPU 깜빡임 근본 해결, TypeScript 환경 정비, `1-2_데이터베이스` 10개 강의 위키 확충 |
| **Phase 3** | 2026-12-01 | `1fa5367` | 통합 2단 용어사전(`GlossaryView`), 3D 임베딩 시각화 + 3D 직교 좌표평면(`WikiGraph3D`), 웹→로컬 문서 삭제, 개인 OpenAI API 키 + 9종 모델 선택, 크로스 플랫폼(macOS/Windows/Linux) 폴더 관리 |
| **Phase 4** | 2026-12-01 | `96376ab` ~ `90737cf` | 한국어 임베딩 리더보드 기반 **`nlpai-lab/KURE-v1`(1,024d · 8,192토큰)** 전환, `k=3~10` / `k=1~10` 벤치마크 및 30문항 정량 평가(`eval_embeddings.py`), 제목 전용 빈 청크 제거 |
| **Phase 5** | 2026-12-01 | (현재) | 문서당 실제 토큰 수 분석(평균 1,089.6토큰) 및 **무청킹 문서 통째 임베딩(`whole`)** 검증(`Hit@1 96.7%`, `MRR 0.983`) → 섹션 청킹 제거 및 단일 문서 임베딩으로 구조 단순화 |

---

## 2. 주요 엔지니어링 문제 해결 기록

### 2.1 초기 로딩 · RAG 지연 병목 해소 (`96be91b`)
- **문제**: `public/data.json`(1.45MB)에 363개 위키 본문이 전부 포함되어 초기 로딩이 무겁고, RAG 서버는 매 요청마다 `OpenAI()`를 새로 생성하며 전체 `argsort`를 수행해 응답 지연이 컸음.
- **해결**:
  - 위키 본문을 `public/bodies/*.md`로 분리해 클릭 시 온디맨드 로드 + 메모리 캐싱 → **초기 페이로드 87% 축소(`1.45MB → 192KB`)**.
  - `POST /api/ask/stream` SSE 스트리밍, `AsyncOpenAI` 커넥션 풀 재사용, 쿼리 임베딩 `@lru_cache(maxsize=256)` (**반복 질의 `114ms → 0.08ms`**), $O(N)$ `np.argpartition`, `출처`/`참고` 섹션 필터링 적용.

### 2.2 SVG 그래프 화면 깜빡임(Flicker) 근본 원인 분석 및 제거 (`8f05fac` ~ `51d16ae`)
- **문제**: 그래프 호버·클릭·줌 시 화면이 간헐적으로 깜빡이고 스크롤이 밀리는 현상 발생.
- **원인 3가지 규명**:
  1. 345개 이상 개별 `<g style={{ opacity: 0.22 }}>`가 GPU 오프스크린 합성 레이어를 대량 생성·파괴.
  2. `useZoom`에서 드래그마다 `willChange: 'transform'` / `pointerEvents: 'none'`을 토글 + `<AnimatePresence>` / Framer Motion 리렌더.
  3. 호버 상태 문구가 최상위 `Explorer` 상태를 갱신해 전체 그래프가 재렌더됨.
- **해결**:
  - `StatusBar`(`forwardRef`)와 `Sidebar`(`memo`) 상태 격리, Framer Motion 제거.
  - `<g opacity>` 대신 SVG 프리미티브의 `fillOpacity` / `strokeOpacity` 직접 지정 + 정적 `transform: 'translateZ(0)'` 단일 패스 렌더링.
  - `useZoom`에 `useLayoutEffect`, `interrupt()`, `translateExtent`, `Number.isFinite` 가드 적용 → 깜빡임 완전 제거.

### 2.3 동음이의어 추이적 동치(Transitive Closure) 보정 및 2단 용어사전 통합 (`c07429a`, `1fa5367`)
- **문제**: `bridges` 표에 `A↔B`, `A↔C`만 기록된 경우 `B↔C`(예: 트리, 스택, 그래프, 해시)가 빨간 실선(`same`)이 아닌 초록 점선(`name`)으로 표시됨. 또한 동음이의어 탭과 용어 클라우드 탭이 분리되어 탐색 흐름이 끊김.
- **해결**:
  - **Union-Find 동치류 닫힘**을 적용해 같은 원리 그룹 내 모든 쌍을 빨간 실선으로 일관 연결.
  - 3가지 시안(A 통합 전환 / B 2단 사전 / C 버블 차트)을 인터랙티브 프로토타입으로 비교한 뒤 **2안(2단 사전형 통합 용어사전)**을 채택해 [GlossaryView.tsx](file:///Users/yanghyojae/Downloads/딥러닝과제/src/views/GlossaryView.tsx)로 통합 (좌측 검색·정렬 테이블 / 우측 정의·인터랙티브 정$n$각형 $K_n$·뜻 대조표·이웃 개념).

### 2.4 3D 임베딩 공간 시각화 및 좌표평면 구현 (`1fa5367`)
- **문제**: 2D 투영만으로는 고차원 의미 공간의 깊이감 파악에 한계가 있었으며, 초기 3D 캔버스는 노드 간격이 좁고 시인성이 낮았음.
- **해결**:
  - [project_embeddings.py](file:///Users/yanghyojae/Downloads/딥러닝과제/scripts/project_embeddings.py)에서 3D 코사인 t-SNE(`embPos3d`) 추가 계산.
  - [WikiGraph3D.tsx](file:///Users/yanghyojae/Downloads/딥러닝과제/src/views/WikiGraph3D.tsx)에 3D 최소 거리 반발 보정(`minDist = 48`), 구면 광택 하이라이트, **XZ 바닥 격자평면 + XY/YZ 보조 격자 + 색상 구분 X/Y/Z 좌표축·눈금**을 구현하고 우측 하단에 `3D 보기 / 2D 보기` 전환 버튼 배치.

### 2.5 자동 위키 확장 · 삭제 동기화 · 크로스 플랫폼 개인화 (`96be91b`, `1fa5367`)
- **자동 위키화**: 복수(`n`개) PDF 업로드(`POST /api/ingest/pdf`, 노란색 노드 트래킹) 및 미수록 질의 감지(`is_missing_in_wiki`, 한국어 조사 제거) → 확인 팝업 허용 시 8개 표준 목차 위키 자동 생성(`POST /api/ingest/query`).
- **웹→로컬 삭제**: `POST /api/wiki/delete`로 그래프·RAG 색인뿐 아니라 로컬 마크다운 파일까지 동기 삭제.
- **개인 API 키 & 모델 9종**: 브라우저 `localStorage` → `X-OpenAI-API-Key` / `X-OpenAI-Model` 헤더 전달, `o3-mini`/`o4-mini`/`gpt-5*` 추론 모델의 `temperature` 제한 자동 분기.
- **크로스 플랫폼**: `run_py.mjs`(OS별 `.venv` Python 자동 실행), `workspace_util.py`(고정 경로 제거), OS별 네이티브 폴더 선택기(macOS `osascript` / Windows PowerShell / Linux `zenity`·`kdialog`·`tkinter`), `HF_HUB_DISABLE_XET=1`(HuggingFace Xet CAS 전송 오류 해결).

---

## 3. 딥러닝 · 임베딩 연구 및 정량 실험 (Ablation Study)

### 3.1 임베딩 모델 선정: `e5-small` vs `nlpai-lab/KURE-v1`
- PyTorchKR `ko-embedding-leaderboard`(한국어 IR 7개 데이터셋 NDCG@5·10 평균 기준) 분석을 통해 로컬 PC 환경(0.5B급, 8,192토큰, 한·영 CS 용어 혼합)에 최적인 **`nlpai-lab/KURE-v1`**(고려대 NLP Lab, BGE-M3 기반 한국어 특화, 1,024차원)을 선정.
- [eval_embeddings.py](file:///Users/yanghyojae/Downloads/딥러닝과제/scripts/eval_embeddings.py)로 동일 코퍼스(362문서 · 967링크) 및 실전 30문항(개념정의 10 · 다의어 10 · 과목연결 10) 정량 평가 수행.

| 평가 영역 | 지표 | `e5-small` (384d, section) | `KURE-v1` (1024d, section) | `KURE-v1` (1024d, **whole**) | 핵심 변화 |
|---|---|---:|---:|---:|---|
| **표현 공간** | 연결 쌍 평균 유사도 | 0.940 | 0.729 | 0.646 | Anisotropy 해소 |
| **표현 공간** | 비연결 쌍 평균 유사도 | 0.909 | 0.591 | 0.510 | 무관 문서 분리 |
| **표현 공간** | **유사도 분리도 (Margin)** | 0.031 | **0.137** | **0.136** | **4.4배 개선** |
| **링크 예측** | ROC-AUC | 0.916 | **0.927** | 0.884 | `KURE-v1` 우세 |
| **링크 예측** | Link F1@3 | 0.414 | **0.450** | 0.406 | |
| **실전 RAG (30문항)** | **Hit@1** | 63.3% (19/30) | 86.7% (26/30) | **96.7% (29/30)** | **+33.4%p** |
| **실전 RAG (30문항)** | Hit@3 | 100.0% | 100.0% | **100.0%** | 전원 적중 |
| **실전 RAG (30문항)** | **Recall@3** | 0.730 | 0.713 | **0.731** | 최고점 |
| **실전 RAG (30문항)** | **MRR** | 0.811 | 0.922 | **0.983** | **+0.172** |
| **실전 RAG (30문항)** | **NDCG@5** | 0.753 | 0.778 | **0.845** | **+0.092** |

### 3.2 최적 이웃 수 `k` 탐색 벤치마크
1. **임베딩 그래프 엣지 `k = 3 ~ 10`** (실제 위키링크 967개 대비 링크 예측 F1 기준):
   - **`k = 3`**에서 **F1 최고점(`45.0%`)** 및 Precision `51.2%` 달성 (`k = 4`: 44.9%, `k = 5`: 44.5%, `k = 10`: 37.3%) → **`k = 3` 확정**.
2. **RAG 검색 `k = 1 ~ 10`** (30문항 기준):
   - **`k = 3`**에서 **Hit@3 = `100.0%` 최초 달성** + **F1@3 = `59.6%`** (`k = 4` 이상부터 Precision만 하락) → **1차 위키 검색 `top-3` + 1위 페이지 `[[링크]]` 확장 최대 3개 구조의 타당성 검증**.

### 3.3 문서당 토큰 수 분석 및 청킹 제거 결정
- `KURE-v1` 실제 토크나이저로 전체 364개 `.md` 문서의 길이를 측정:
  - **평균 `1,089.6`토큰** · 중앙값 `928`토큰 · 95% `2,150`토큰 · 최소 `275`토큰
  - `512`토큰 초과: **284개(78.0%)** — 기존 `e5-small`에서는 78%가 잘려 청킹이 필수였음.
  - `8,192`토큰 초과: **1개(0.3%, `용어사전` 13,027토큰)** — **363개(99.7%) 문서가 `KURE-v1` 한도 내에 온전히 수용됨**.
- **연구 결론**: 이미 개념 단위로 정리된 위키 문서에서는 인위적인 섹션 청킹이 오히려 문맥을 분산시켰으며, **문서 통째 임베딩(`whole`)**이 색인 크기 **7배 축소(`2,520 → 364`행)**와 동시에 **RAG `Hit@1` `86.7% → 96.7%`, `MRR` `0.922 → 0.983`, `NDCG@5` `0.778 → 0.845`**의 큰 성능 향상을 이끌어냄. 이에 따라 섹션 청킹 로직을 제거하고 단일 문서 임베딩 구조로 최종 단순화함.

---

## 4. 최종 시스템 아키텍처 요약
- **임베딩 · 색인**: `nlpai-lab/KURE-v1` (1,024d · 8,192토큰) · 문서 통째 임베딩 (`index/embeddings.npy (364, 1024)`, `index/chunks.json`, `index/model_meta.json`)
- **의미 공간 투영**: 코사인 t-SNE 2D (`embPos`) + 최근접 이웃 `k = 4` (`embEdges` 965개, 실제 위키 링크 967개와 밀도 일치 · 과목 순도 `80.0%` · Modularity `Q = 0.6364` · 과목 내 연결률 `97.5%`)
- **RAG 검색 · 생성**: 쿼리 LRU 캐시 → `np.argpartition` `top-3` + 1위 `[[링크]]` 확장 최대 3개 → `AsyncOpenAI` SSE 스트리밍 (개인 API 키 · 9종 모델)
- **시각화 · 관리**: React 19 + TypeScript + Vite 8 + Astryx + D3 — 3개 통합 뷰(위키 전체 2D + `표시 필터`·`세부 과목` 드롭다운 체크박스 · 과목 연결 · 2단 용어사전 $K_n$), 복수 PDF/질의 위키화, 웹→로컬 삭제, 크로스 플랫폼 폴더 관리 (3D 뷰는 가시성·단순화를 위해 최종 제거)
