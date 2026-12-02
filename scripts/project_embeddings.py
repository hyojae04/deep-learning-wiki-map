"""index/embeddings.npy의 실제 1,024차원 KURE-v1 임베딩을 페이지별로 집계하고
코사인 거리 기반 t-SNE(init='pca')로 2D 좌표(embPos)와 의미 유사 이웃 엣지(embEdges)를 계산해
public/data.json에 저장한다.

실행: .venv/bin/python scripts/project_embeddings.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from workspace_util import get_active_wiki_dir, get_workspace_store_dir  # noqa: E402

# 전체 t-SNE 재투영을 수행하는 문서 수 단위 (20, 40, 60, ...)
REPROJECT_INTERVAL = 20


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
    """1,024차원 정규화 벡터를 코사인 거리 기반 t-SNE(초기화 PCA)로 2D 좌표로 투영한다."""
    n = len(page_vecs)
    if n == 0:
        return np.empty((0, 2), dtype=np.float32)
    if n < 5:
        coords = page_vecs[:, :2]
    else:
        try:
            from sklearn.manifold import TSNE
            perp = min(25, max(5, (n - 1) // 3))
            coords = TSNE(
                n_components=2,
                metric="cosine",
                perplexity=perp,
                init="pca",
                learning_rate="auto",
                random_state=42,
            ).fit_transform(page_vecs)
        except Exception:
            centered = page_vecs - page_vecs.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            coords = centered @ vt[:2].T

    coords = coords - coords.mean(axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(coords))) or 1.0
    coords = (coords / max_abs) * scale
    return coords.astype(np.float32)


def attach_embedding_layout(data: dict, chunks: list[dict], emb: np.ndarray) -> dict:
    """data['nodes']에 실제 임베딩 2D 좌표(embPos)와 임베딩 최근접 이웃(embEdges)을 추가한다."""
    nodes = data["nodes"]
    data.pop("hierarchy", None)
    for n in nodes:
        n.pop("macroId", None)
        n.pop("midId", None)
        n.pop("embPos3d", None)

    node_indices, page_vecs = compute_page_embeddings(nodes, chunks, emb)
    if not node_indices:
        data["embEdges"] = []
        return data

    coords = project_2d(page_vecs)
    sim = page_vecs @ page_vecs.T
    np.fill_diagonal(sim, -1.0)

    emb_edge_set: dict[tuple[str, str], float] = {}
    for pos, node_idx in enumerate(node_indices):
        x, y = coords[pos]
        nodes[node_idx]["embPos"] = [round(float(x), 1), round(float(y), 1)]
        src_id = nodes[node_idx]["id"]
        top_nbrs = np.argsort(-sim[pos])[:4]
        for nbr_pos in top_nbrs:
            sc = float(sim[pos, nbr_pos])
            if sc < 0.62:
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


def should_full_reproject(prev_count: int, new_count: int, positioned_count: int) -> bool:
    """문서 수가 20, 40, 60, ... (REPROJECT_INTERVAL 배수)에 도달·통과하거나
    초기 좌표가 부족할 때만 전체 t-SNE 재투영을 수행한다."""
    if positioned_count < 5:
        return True
    if new_count < REPROJECT_INTERVAL:
        return False
    return (new_count % REPROJECT_INTERVAL == 0) or ((new_count // REPROJECT_INTERVAL) > (prev_count // REPROJECT_INTERVAL))


def attach_node_incremental(data: dict, chunks: list[dict], emb: np.ndarray, page_id: str) -> dict:
    """20개 단위 전체 재투영 사이 구간에서 기존 노드 좌표는 유지하고,
    새/갱신 문서 1개만 코사인 유사도 상위 이웃(k=4)의 가중 평균 위치에 증분 배치한다."""
    nodes = data["nodes"]
    node_indices, page_vecs = compute_page_embeddings(nodes, chunks, emb)
    if not node_indices:
        return data

    pos_by_id = {nodes[ni]["id"]: pos for pos, ni in enumerate(node_indices)}
    if page_id not in pos_by_id:
        return data

    t_pos = pos_by_id[page_id]
    t_node = nodes[node_indices[t_pos]]
    t_vec = page_vecs[t_pos]
    sims = page_vecs @ t_vec
    sims[t_pos] = -1.0

    # 기존에 2D 좌표가 있는 이웃들 중 상위 4개로 가중 평균 좌표 계산
    placed = [
        (pos, nodes[node_indices[pos]]["embPos"], float(sims[pos]))
        for pos in range(len(node_indices))
        if pos != t_pos and isinstance(nodes[node_indices[pos]].get("embPos"), list)
    ]
    if not placed:
        return attach_embedding_layout(data, chunks, emb)

    placed.sort(key=lambda x: -x[2])
    top_placed = placed[:4]
    weights = np.array([max(0.05, sc) for _, _, sc in top_placed], dtype=np.float32)
    weights /= weights.sum()
    coords = np.array([xy for _, xy, _ in top_placed], dtype=np.float32)
    new_xy = (weights[:, None] * coords).sum(axis=0)
    t_node["embPos"] = [round(float(new_xy[0]), 1), round(float(new_xy[1]), 1)]

    # 해당 노드의 의미 유사 엣지(embEdges, k=4, score >= 0.62)만 증분 갱신
    kept_edges = [
        e for e in data.get("embEdges", [])
        if e["source"] != page_id and e["target"] != page_id
    ]
    edge_map: dict[tuple[str, str], float] = {
        tuple(sorted((e["source"], e["target"]))): float(e["score"])
        for e in kept_edges
    }
    for nbr_pos in np.argsort(-sims)[:4]:
        sc = float(sims[int(nbr_pos)])
        if sc < 0.62:
            continue
        dst_id = nodes[node_indices[int(nbr_pos)]]["id"]
        if dst_id == page_id:
            continue
        key = tuple(sorted((page_id, dst_id)))
        if sc > edge_map.get(key, -1.0):
            edge_map[key] = sc

    data["embEdges"] = [
        {"source": a, "target": b, "score": round(sc, 3)}
        for (a, b), sc in sorted(edge_map.items())
    ]
    return data


def main():
    parser = argparse.ArgumentParser(description="워크스페이스 임베딩 2D t-SNE 투영 및 의미 유사 엣지 계산")
    parser.add_argument("wiki_dir", nargs="?", default=None, help="위키 폴더 경로")
    parser.add_argument("--sync-public", action="store_true", help="정적 오프라인 데모용 public/data.json도 함께 갱신")
    args = parser.parse_args()

    wiki_dir = get_active_wiki_dir(args.wiki_dir)
    store_dir = get_workspace_store_dir(wiki_dir)
    emb_path = store_dir / "embeddings.npy" if (store_dir / "embeddings.npy").is_file() else ROOT / "index/embeddings.npy"
    chunks_path = store_dir / "chunks.json" if (store_dir / "chunks.json").is_file() else ROOT / "index/chunks.json"
    data_path = store_dir / "data.json" if (store_dir / "data.json").is_file() else ROOT / "public/data.json"

    emb = np.load(emb_path)
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    data = json.loads(data_path.read_text(encoding="utf-8"))

    attach_embedding_layout(data, chunks, emb)
    data_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    if args.sync_public and data_path != ROOT / "public/data.json":
        (ROOT / "public/data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    with_pos = sum(1 for n in data["nodes"] if "embPos" in n)
    print(f"임베딩 2D 투영 완료: {with_pos}/{len(data['nodes'])}개 노드 · 의미 유사 엣지 {len(data.get('embEdges', []))}개 → {data_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
