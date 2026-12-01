"""index/embeddings.npy의 실제 384차원 e5-small 임베딩을 페이지별로 집계하고
코사인 거리 기반 t-SNE(init='pca')로 2D 좌표(embPos)와 의미 유사 이웃 엣지(embEdges)를 계산해
public/data.json에 저장한다.

실행: .venv/bin/python scripts/project_embeddings.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def compute_page_embeddings(
    nodes: list[dict],
    chunks: list[dict],
    emb: np.ndarray,
) -> tuple[list[int], np.ndarray]:
    """각 위키 페이지의 비-출처 청크 임베딩을 평균·정규화해 페이지 대표 벡터를 만든다."""
    by_page_vecs: dict[str, list[np.ndarray]] = {}
    fallback_vecs: dict[str, list[np.ndarray]] = {}
    for c, vec in zip(chunks, emb):
        page = c["page"]
        sec = c.get("section", "")
        fallback_vecs.setdefault(page, []).append(vec)
        if "출처" not in sec and "참고" not in sec:
            by_page_vecs.setdefault(page, []).append(vec)

    node_indices: list[int] = []
    page_vecs: list[np.ndarray] = []
    for idx, n in enumerate(nodes):
        vecs = by_page_vecs.get(n["id"]) or fallback_vecs.get(n["id"])
        if not vecs:
            continue
        mean_vec = np.mean(vecs, axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 0:
            mean_vec /= norm
        node_indices.append(idx)
        page_vecs.append(mean_vec)

    if not page_vecs:
        return [], np.empty((0, emb.shape[1]), dtype=np.float32)
    return node_indices, np.vstack(page_vecs)


def project_2d(page_vecs: np.ndarray, scale: float = 620.0) -> np.ndarray:
    """384차원 정규화 벡터를 코사인 거리 기반 t-SNE(초기화 PCA)로 2D 좌표로 투영한다."""
    return _project_nd(page_vecs, n_components=2, scale=scale)


def project_3d(page_vecs: np.ndarray, scale: float = 420.0) -> np.ndarray:
    """384차원 정규화 벡터를 코사인 거리 기반 t-SNE(초기화 PCA)로 3D 좌표로 투영한다."""
    return _project_nd(page_vecs, n_components=3, scale=scale)


def _project_nd(page_vecs: np.ndarray, n_components: int, scale: float) -> np.ndarray:
    n = len(page_vecs)
    if n == 0:
        return np.empty((0, n_components), dtype=np.float32)
    if n < 5:
        coords = page_vecs[:, :n_components]
    else:
        try:
            from sklearn.manifold import TSNE
            perp = min(25, max(5, (n - 1) // 3))
            coords = TSNE(
                n_components=n_components,
                metric="cosine",
                perplexity=perp,
                init="pca",
                learning_rate="auto",
                random_state=42,
            ).fit_transform(page_vecs)
        except Exception:
            centered = page_vecs - page_vecs.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            coords = centered @ vt[:n_components].T

    coords = coords - coords.mean(axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(coords))) or 1.0
    coords = (coords / max_abs) * scale
    return coords.astype(np.float32)


def attach_embedding_layout(data: dict, chunks: list[dict], emb: np.ndarray) -> dict:
    """data['nodes']에 실제 임베딩 2D/3D 좌표(embPos, embPos3d)와 임베딩 최근접 이웃(embEdges)을 추가한다."""
    nodes = data["nodes"]
    data.pop("hierarchy", None)
    for n in nodes:
        n.pop("macroId", None)
        n.pop("midId", None)

    node_indices, page_vecs = compute_page_embeddings(nodes, chunks, emb)
    if not node_indices:
        return data

    coords = project_2d(page_vecs)
    coords3d = project_3d(page_vecs)
    sim = page_vecs @ page_vecs.T
    np.fill_diagonal(sim, -1.0)

    emb_edge_set: dict[tuple[str, str], float] = {}
    for pos, node_idx in enumerate(node_indices):
        x, y = coords[pos]
        x3, y3, z3 = coords3d[pos]
        nodes[node_idx]["embPos"] = [round(float(x), 1), round(float(y), 1)]
        nodes[node_idx]["embPos3d"] = [round(float(x3), 1), round(float(y3), 1), round(float(z3), 1)]
        src_id = nodes[node_idx]["id"]
        top_nbrs = np.argsort(-sim[pos])[:2]
        for nbr_pos in top_nbrs:
            sc = float(sim[pos, nbr_pos])
            if sc < 0.80:
                continue
            dst_id = nodes[node_indices[int(nbr_pos)]]["id"]
            key = tuple(sorted((src_id, dst_id)))
            if sc > emb_edge_set.get(key, -1.0):
                emb_edge_set[key] = sc

    data["embEdges"] = [
        {"source": a, "target": b, "score": round(sc, 3)}
        for (a, b), sc in sorted(emb_edge_set.items())
    ]
    return data


def main():
    emb = np.load(ROOT / "index/embeddings.npy")
    chunks = json.loads((ROOT / "index/chunks.json").read_text(encoding="utf-8"))
    data_path = ROOT / "public/data.json"
    data = json.loads(data_path.read_text(encoding="utf-8"))

    attach_embedding_layout(data, chunks, emb)
    data_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    with_pos = sum(1 for n in data["nodes"] if "embPos" in n)
    print(f"임베딩 2D 투영 완료: {with_pos}/{len(data['nodes'])}개 노드 · 의미 유사 엣지 {len(data.get('embEdges', []))}개")


if __name__ == "__main__":
    main()
