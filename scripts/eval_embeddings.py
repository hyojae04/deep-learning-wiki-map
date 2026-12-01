"""임베딩 모델 정량 비교 평가 스크립트 (기획안 4절 검증용).

기본 비교:
  1) intfloat/multilingual-e5-small (기존 베이스라인, 384d, 512토큰)
  2) nlpai-lab/KURE-v1             (한국어 IR 특화, 1024d, 8192토큰)

측정 지표:
  A. 링크 예측 & 표현 공간 품질 (전체 위키 페이지 362개 · 링크 967개)
     - Positive/Negative 평균 코사인 유사도, Margin, ROC-AUC, Link F1@3, Link Hit@5, Silhouette(cosine)
  B. 실전 RAG 검색 평가 (30개 질문셋: 개념 정의 10 · 다의어 구분 10 · 과목 연결 10)
     - Hit@1, Hit@3, Hit@5, Recall@3, MRR, NDCG@5

실행:
  npm run eval   (또는 node scripts/run_py.mjs scripts/eval_embeddings.py)
"""
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score, silhouette_score
import torch

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from project_embeddings import compute_page_embeddings  # noqa: E402
from workspace_util import format_passage, format_query  # noqa: E402

# 30개 실전 평가 질문셋 (개념 정의 10 · 다의어/분야 구분 10 · 과목 연결/응용 10)
EVAL_QUESTIONS: list[dict] = [
    # --- 1. 개념 정의 (10문항) ---
    {"cat": "개념정의", "q": "오차 역전파가 신경망 가중치를 업데이트하는 원리가 뭐야?", "gold": ["오차 역전파", "경사 하강법"]},
    {"cat": "개념정의", "q": "Transformer 모델에서 Attention 메커니즘의 역할은 무엇인가?", "gold": ["Transformer", "Attention"]},
    {"cat": "개념정의", "q": "이진 탐색 트리의 탐색 시간 복잡도와 구조적 특징을 설명해줘", "gold": ["이진 탐색 트리", "트리"]},
    {"cat": "개념정의", "q": "과적합을 막기 위해 드롭아웃이나 교차 검증을 어떻게 쓰나?", "gold": ["일반화와 과적합", "드롭아웃", "교차 검증"]},
    {"cat": "개념정의", "q": "CNN에서 합성곱 연산과 영상 필터링은 어떤 역할을 해?", "gold": ["CNN", "영상 필터링"]},
    {"cat": "개념정의", "q": "해시 테이블에서 충돌이 일어나는 이유와 탐색 성능은?", "gold": ["해시 테이블"]},
    {"cat": "개념정의", "q": "Git에서 reset과 revert의 차이점이 뭐야?", "gold": ["reset과 revert", "Git"]},
    {"cat": "개념정의", "q": "React에서 State와 Props는 어떻게 다르게 쓰여?", "gold": ["State와 Props", "React"]},
    {"cat": "개념정의", "q": "데이터 전처리에서 결측치와 이상치를 처리하는 방법은?", "gold": ["결측치", "이상치"]},
    {"cat": "개념정의", "q": "깊이 우선 탐색(DFS)과 너비 우선 탐색(BFS)의 차이는?", "gold": ["깊이 우선 탐색", "너비 우선 탐색"]},

    # --- 2. 다의어 / 분야 구분 (10문항) ---
    {"cat": "다의어", "q": "자료구조 스택과 프로그램 실행 시 메모리 영역의 스택은 어떻게 달라?", "gold": ["스택", "메모리 영역"]},
    {"cat": "다의어", "q": "우선순위 큐를 구현하는 힙과 동적 할당에 쓰이는 메모리 힙의 차이", "gold": ["힙", "메모리 영역"]},
    {"cat": "다의어", "q": "배열 인덱스와 데이터베이스 인덱스는 같은 개념이야?", "gold": ["데이터베이스 인덱스", "배열"]},
    {"cat": "다의어", "q": "자료구조 트리와 머신러닝 의사결정 트리는 어떤 차이가 있어?", "gold": ["트리", "의사결정 트리"]},
    {"cat": "다의어", "q": "자료구조 그래프와 데이터 시각화 상자 그림 같은 차트는 뭐가 달라?", "gold": ["그래프", "상자 그림"]},
    {"cat": "다의어", "q": "React 컴포넌트와 안드로이드 4대 컴포넌트는 어떤 의미로 쓰여?", "gold": ["React", "안드로이드 4대 컴포넌트"]},
    {"cat": "다의어", "q": "웹에서 세션과 쿠키를 이용한 상태 관리 방식이 뭐야?", "gold": ["쿠키", "JSP 영역"]},
    {"cat": "다의어", "q": "딥러닝 영상 필터링 커널과 CNN 필터는 어떻게 연결돼?", "gold": ["영상 필터링", "CNN"]},
    {"cat": "다의어", "q": "C언어 변수 유효범위와 자바스크립트 스코프와 클로저 비교", "gold": ["변수 유효범위", "스코프와 클로저"]},
    {"cat": "다의어", "q": "자연어 처리에서 토큰과 임베딩은 어떤 역할을 해?", "gold": ["자연어 처리", "임베딩"]},

    # --- 3. 과목 간 연결 / 응용 (10문항) ---
    {"cat": "과목연결", "q": "Git의 stash 기능은 자료구조의 어떤 원리를 활용한 거야?", "gold": ["stash", "스택"]},
    {"cat": "과목연결", "q": "재귀 함수가 호출될 때 내부 메모리와 스택은 어떻게 동작해?", "gold": ["재귀", "스택", "메모리 영역"]},
    {"cat": "과목연결", "q": "미분과 편미분은 딥러닝 경사 하강법과 손실 함수에 어떻게 쓰여?", "gold": ["미분과 편미분", "경사 하강법", "손실 함수"]},
    {"cat": "과목연결", "q": "자바스크립트 비동기 처리와 이벤트 루프는 어떻게 동작해?", "gold": ["비동기 처리", "이벤트 루프"]},
    {"cat": "과목연결", "q": "JSP 서블릿과 JDBC, DTO와 DAO를 묶는 MVC 패턴 구조는?", "gold": ["MVC 패턴", "DTO와 DAO", "JDBC", "서블릿"]},
    {"cat": "과목연결", "q": "RNN과 LSTM의 한계를 Transformer와 BERT, GPT가 어떻게 극복했어?", "gold": ["RNN", "LSTM", "Transformer", "BERT", "GPT"]},
    {"cat": "과목연결", "q": "컴퓨터비전에서 비전 트랜스포머(ViT)와 객체 탐지 모델은 어떻게 쓰여?", "gold": ["비전 트랜스포머", "객체 탐지"]},
    {"cat": "과목연결", "q": "C언어 포인터와 연결 리스트 구현은 어떤 관계가 있어?", "gold": ["포인터", "연결 리스트"]},
    {"cat": "과목연결", "q": "RAG 파이프라인에서 임베딩 검색이 LLM 환각을 줄이는 원리", "gold": ["RAG", "임베딩"]},
    {"cat": "과목연결", "q": "원-핫 인코딩과 선형 회귀, 로지스틱 회귀는 머신러닝에서 어떻게 쓰여?", "gold": ["원-핫 인코딩", "선형 회귀", "로지스틱 회귀"]},
]


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_or_encode_corpus(model_name: str, chunks: list[dict], device: str) -> tuple[SentenceTransformer, np.ndarray, float]:
    """현재 index/embeddings.npy가 동일 모델이면 재사용하고, 아니면 임시 인코딩한다."""
    t0 = time.perf_counter()
    model = SentenceTransformer(model_name, device=device)
    meta_path = ROOT / "index" / "model_meta.json"
    emb_path = ROOT / "index" / "embeddings.npy"
    if meta_path.is_file() and emb_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model") == model_name:
            cached = np.ascontiguousarray(np.load(emb_path), dtype=np.float32)
            if len(cached) == len(chunks):
                return model, cached, time.perf_counter() - t0

    batch_size = 64 if "small" in model_name else 32
    texts = [format_passage(c["text"], model_name) for c in chunks]
    with torch.inference_mode():
        vecs = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
    return model, np.ascontiguousarray(vecs, dtype=np.float32), time.perf_counter() - t0


def evaluate_model(model_name: str, data: dict, chunks: list[dict], device: str) -> dict:
    model, emb, load_sec = load_or_encode_corpus(model_name, chunks, device)
    nodes = data["nodes"]

    # --- A. 링크 예측 & 표현 공간 품질 ---
    idx_list, page_vecs = compute_page_embeddings(nodes, chunks, emb)
    id2pos = {nodes[i]["id"]: p for p, i in enumerate(idx_list)}
    sim = page_vecs @ page_vecs.T
    np.fill_diagonal(sim, -1.0)

    true_edges: set[tuple[str, str]] = set()
    pos_scores: list[float] = []
    pos_pairs: set[tuple[int, int]] = set()
    for e in data["edges"]:
        a, b = e["source"], e["target"]
        if a in id2pos and b in id2pos:
            pa, pb = id2pos[a], id2pos[b]
            true_edges.add(tuple(sorted((a, b))))
            pos_pairs.add((min(pa, pb), max(pa, pb)))
            pos_scores.append(float(sim[pa, pb]))

    rng = np.random.default_rng(42)
    neg_scores: list[float] = []
    n_pages = len(idx_list)
    while len(neg_scores) < len(pos_scores) * 3:
        a, b = int(rng.integers(0, n_pages)), int(rng.integers(0, n_pages))
        if a != b and (min(a, b), max(a, b)) not in pos_pairs:
            neg_scores.append(float(sim[a, b]))

    roc_auc = float(roc_auc_score([1] * len(pos_scores) + [0] * len(neg_scores), pos_scores + neg_scores))

    adj = {nodes[i]["id"]: set() for i in idx_list}
    for a, b in true_edges:
        adj[a].add(b)
        adj[b].add(a)

    pred3: set[tuple[str, str]] = set()
    hit5 = valid = 0
    for pos, ni in enumerate(idx_list):
        src = nodes[ni]["id"]
        top5 = np.argsort(-sim[pos])[:5]
        for j in top5[:3]:
            dst = nodes[idx_list[int(j)]]["id"]
            pred3.add(tuple(sorted((src, dst))))
        if adj[src]:
            valid += 1
            if any(nodes[idx_list[int(j)]]["id"] in adj[src] for j in top5):
                hit5 += 1

    tp3 = len(pred3 & true_edges)
    prec3 = tp3 / len(pred3) if pred3 else 0.0
    rec3 = tp3 / len(true_edges) if true_edges else 0.0
    f1_3 = (2 * prec3 * rec3 / (prec3 + rec3)) if (prec3 + rec3) else 0.0

    single_idx = [p for p, ni in enumerate(idx_list) if len(nodes[ni]["subjects"]) == 1]
    single_lbl = [nodes[idx_list[p]]["subjects"][0] for p in single_idx]
    sil = float(silhouette_score(page_vecs[single_idx], single_lbl, metric="cosine"))

    # --- B. 30문항 실전 RAG 검색 평가 (출처/참고 섹션 제외, 페이지당 최고점 1개) ---
    q_texts = [format_query(item["q"], model_name) for item in EVAL_QUESTIONS]
    t_q = time.perf_counter()
    with torch.inference_mode():
        q_vecs = model.encode(q_texts, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    q_ms = (time.perf_counter() - t_q) * 1000 / len(EVAL_QUESTIONS)

    hit1 = hit3 = hit5_q = 0
    rec3_sum = mrr_sum = ndcg5_sum = 0.0
    by_cat: dict[str, list[float]] = {}
    per_question: list[dict] = []

    for item, qv in zip(EVAL_QUESTIONS, q_vecs):
        scores = emb @ qv
        order = np.argsort(-scores)
        ranked_pages: list[tuple[str, float]] = []
        seen: set[str] = set()
        for idx in order:
            sec = chunks[int(idx)].get("section", "")
            if "출처" in sec or "참고" in sec:
                continue
            page = chunks[int(idx)]["page"]
            if page not in seen:
                seen.add(page)
                ranked_pages.append((page, float(scores[int(idx)])))
                if len(ranked_pages) == 10:
                    break

        gold = set(item["gold"])
        top_ids = [p for p, _ in ranked_pages]
        h1 = 1 if top_ids[:1] and top_ids[0] in gold else 0
        h3 = 1 if any(p in gold for p in top_ids[:3]) else 0
        h5 = 1 if any(p in gold for p in top_ids[:5]) else 0
        r3 = sum(1 for p in top_ids[:3] if p in gold) / len(gold)

        rr = 0.0
        for rank, p in enumerate(top_ids, 1):
            if p in gold:
                rr = 1.0 / rank
                break

        dcg5 = sum(1.0 / math.log2(rank + 1) for rank, p in enumerate(top_ids[:5], 1) if p in gold)
        idcg5 = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(5, len(gold)) + 1))
        ndcg5 = dcg5 / idcg5 if idcg5 > 0 else 0.0

        hit1 += h1
        hit3 += h3
        hit5_q += h5
        rec3_sum += r3
        mrr_sum += rr
        ndcg5_sum += ndcg5
        by_cat.setdefault(item["cat"], []).append(ndcg5)
        per_question.append({
            "cat": item["cat"],
            "q": item["q"],
            "gold": item["gold"],
            "top3": [(p, round(s, 3)) for p, s in ranked_pages[:3]],
            "ndcg5": round(ndcg5, 3),
            "rr": round(rr, 3),
        })

    nq = len(EVAL_QUESTIONS)
    return {
        "model": model_name,
        "dim": int(emb.shape[1]),
        "encode_sec": round(load_sec, 2),
        "query_ms": round(q_ms, 2),
        "space": {
            "pos_avg": round(float(np.mean(pos_scores)), 3),
            "neg_avg": round(float(np.mean(neg_scores)), 3),
            "margin": round(float(np.mean(pos_scores) - np.mean(neg_scores)), 3),
            "roc_auc": round(roc_auc, 3),
            "link_f1_at_3": round(f1_3, 3),
            "link_hit_at_5": round(hit5 / valid, 3),
            "silhouette": round(sil, 3),
        },
        "rag": {
            "hit_at_1": round(hit1 / nq, 3),
            "hit_at_3": round(hit3 / nq, 3),
            "hit_at_5": round(hit5_q / nq, 3),
            "recall_at_3": round(rec3_sum / nq, 3),
            "mrr": round(mrr_sum / nq, 3),
            "ndcg_at_5": round(ndcg5_sum / nq, 3),
            "by_cat_ndcg5": {k: round(float(np.mean(v)), 3) for k, v in by_cat.items()},
        },
        "per_question": per_question,
    }


def main():
    data = json.loads((ROOT / "public" / "data.json").read_text(encoding="utf-8"))
    chunks = json.loads((ROOT / "index" / "chunks.json").read_text(encoding="utf-8"))
    valid_ids = {n["id"] for n in data["nodes"]}
    for item in EVAL_QUESTIONS:
        missing = [g for g in item["gold"] if g not in valid_ids]
        assert not missing, f"존재하지 않는 정답 페이지 ID: {missing}"

    device = select_device()
    models = ["intfloat/multilingual-e5-small", "nlpai-lab/KURE-v1"]
    results = []
    for m in models:
        print(f"평가 중: {m} (device={device}) ...")
        results.append(evaluate_model(m, data, chunks, device))

    out_path = ROOT / "eval_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    a, b = results[0], results[1]
    print("\n=== A. 표현 공간 & 링크 예측 비교 (362문서 · 967링크) ===")
    print(f"| 지표 | e5-small (384d) | KURE-v1 (1024d) | 차이 |")
    print("|---|---:|---:|---:|")
    for k, lbl in [
        ("pos_avg", "연결 쌍 평균 유사도"),
        ("neg_avg", "비연결 쌍 평균 유사도"),
        ("margin", "유사도 분리도 (Margin)"),
        ("roc_auc", "링크 판별 ROC-AUC"),
        ("link_f1_at_3", "링크 예측 F1@3"),
        ("link_hit_at_5", "링크 예측 Hit@5"),
        ("silhouette", "과목 군집 Silhouette"),
    ]:
        va, vb = a["space"][k], b["space"][k]
        print(f"| {lbl} | {va:.3f} | {vb:.3f} | {vb - va:+.3f} |")

    print("\n=== B. 실전 RAG 검색 평가 (30문항: 개념정의 10 · 다의어 10 · 과목연결 10) ===")
    print(f"| 지표 | e5-small (384d) | KURE-v1 (1024d) | 차이 |")
    print("|---|---:|---:|---:|")
    for k, lbl in [
        ("hit_at_1", "Hit@1"),
        ("hit_at_3", "Hit@3"),
        ("hit_at_5", "Hit@5"),
        ("recall_at_3", "Recall@3"),
        ("mrr", "MRR"),
        ("ndcg_at_5", "NDCG@5"),
    ]:
        va, vb = a["rag"][k], b["rag"][k]
        print(f"| {lbl} | {va:.3f} | {vb:.3f} | {vb - va:+.3f} |")

    print("\n=== C. 카테고리별 NDCG@5 ===")
    for cat in ("개념정의", "다의어", "과목연결"):
        va = a["rag"]["by_cat_ndcg5"][cat]
        vb = b["rag"]["by_cat_ndcg5"][cat]
        print(f"- {cat}: e5-small {va:.3f} → KURE-v1 {vb:.3f} ({vb - va:+.3f})")

    print(f"\n평균 쿼리 인코딩 시간: e5-small {a['query_ms']}ms/q | KURE-v1 {b['query_ms']}ms/q")
    print(f"상세 결과 저장: {out_path}")


if __name__ == "__main__":
    main()
