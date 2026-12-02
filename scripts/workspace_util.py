"""크로스 플랫폼(macOS / Windows / Linux) 위키 워크스페이스 경로 해석, 폴더·파일 추적 및 설정 관리."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

# HuggingFace Xet CAS 전송 오류·저속 현상 방지 (표준 HTTPS CDN 사용)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_CONFIG = ROOT / "index" / "workspace_config.json"
LEGACY_DEFAULT_WIKI = Path.home() / "Documents" / "study-wiki" / "wiki"
PORTABLE_DEFAULT_WIKI = ROOT / "wiki"
DEFAULT_EMBEDDING_MODEL = "nlpai-lab/KURE-v1"
# RAG 검색 및 PDF 연관 개념 탐색에서 공통으로 사용하는 코사인 유사도 하한 임계값
SIMILARITY_THRESHOLD = 0.50
# 임베딩 색인·그래프·사용자 검색에서 모두 제외할 noindex 문서(파일명 stem 기준)
NOINDEX_PAGES: set[str] = {"index", "log", "영상학습로드맵", "용어사전"}
# 위키 스캔 및 변경 추적에서 제외할 시스템·빌드 디렉터리
IGNORE_DIR_NAMES: set[str] = {
    ".git",
    ".obsidian",
    ".wiki-map",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".idea",
    ".vscode",
    ".trash",
    "dist",
    "build",
    ".gstack",
    ".frontend-slides",
    "graphify-out",
    "_workspace",
}


def resolve_wiki_root(wiki_dir: Path) -> Path:
    """사용자가 study-wiki 같은 상위 저장소 루트를 선택한 경우,
    하위에 전용 wiki/(concepts·courses·용어사전.md) 폴더가 있으면 자동으로 wiki/를 루트로 해석해
    raw/ 원본 자료나 실습 프로젝트(node_modules 등)가 위키에 섞이는 문제를 원천 차단한다.
    """
    resolved = wiki_dir.expanduser().resolve()
    if not resolved.is_dir():
        return resolved
    has_direct_wiki = (
        (resolved / "concepts").is_dir()
        or (resolved / "courses").is_dir()
        or (resolved / "용어사전.md").is_file()
    )
    if not has_direct_wiki:
        nested = resolved / "wiki"
        if nested.is_dir() and (
            (nested / "concepts").is_dir()
            or (nested / "courses").is_dir()
            or (nested / "용어사전.md").is_file()
        ):
            return nested.resolve()
    return resolved


def _is_ignored_dir(name: str) -> bool:
    return name.startswith(".") or name.lower() in IGNORE_DIR_NAMES


def get_workspace_id(wiki_dir: Path) -> str:
    """위키 폴더 절대경로 기반 고유 해시 ID(16자)를 반환한다."""
    return hashlib.sha256(str(wiki_dir.expanduser().resolve()).encode("utf-8")).hexdigest()[:16]


def get_workspace_store_dir(wiki_dir: Path) -> Path:
    """워크스페이스별 독립 저장 디렉터리(index/workspaces/<hash>)를 반환한다.
    data.json, embeddings.npy, chunks.json, model_meta.json을 한 곳에 보관해
    앱 소스(public/)와 사용자 위키 데이터를 완전히 분리한다.
    """
    return ROOT / "index" / "workspaces" / get_workspace_id(wiki_dir)


def get_workspace_cache_dir(wiki_dir: Path) -> Path:
    """기존 코드 호환용 별칭: 워크스페이스별 독립 저장 디렉터리를 반환한다."""
    return get_workspace_store_dir(wiki_dir)


def get_legacy_cache_dir(wiki_dir: Path) -> Path:
    """이전 버전의 임베딩 캐시 경로(index/cache/<hash>)를 반환한다."""
    return ROOT / "index" / "cache" / get_workspace_id(wiki_dir)


def get_embedding_model_name() -> str:
    return (os.getenv("EMBEDDING_MODEL") or "").strip() or DEFAULT_EMBEDDING_MODEL


def format_query(text: str, model_name: str | None = None) -> str:
    """e5 / arctic 계열은 'query: ' 접두사를 붙이고, KURE / BGE 계열은 원문을 그대로 사용한다."""
    name = (model_name or get_embedding_model_name()).lower()
    if "e5" in name or "arctic" in name:
        return "query: " + text
    return text


def format_passage(text: str, model_name: str | None = None) -> str:
    """e5 계열은 'passage: ' 접두사를 붙이고, KURE / BGE 계열은 원문을 그대로 사용한다."""
    name = (model_name or get_embedding_model_name()).lower()
    if "e5" in name:
        return "passage: " + text
    return text


def iter_wiki_entries(wiki_dir: Path) -> tuple[list[Path], list[Path]]:
    """숨김/시스템 폴더를 제외하고 위키 폴더 내부의 모든 하위 폴더와 마크다운(.md) 파일을 재귀 수집한다."""
    root = wiki_dir.expanduser().resolve()
    if not root.is_dir():
        return [], []
    folders: list[Path] = []
    md_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
        cur = Path(dirpath)
        if cur != root:
            folders.append(cur)
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            if fname.lower().endswith(".md"):
                md_files.append(cur / fname)
    folders.sort(key=lambda p: p.relative_to(root).as_posix())
    md_files.sort(key=lambda p: p.relative_to(root).as_posix())
    return folders, md_files


def iter_wiki_markdown_files(wiki_dir: Path) -> list[Path]:
    """숨김/시스템 폴더를 제외한 모든 .md 파일 목록을 결정적 순서로 반환한다."""
    _, md_files = iter_wiki_entries(wiki_dir)
    return md_files


def resolve_page_ids(wiki_dir: Path, md_files: list[Path]) -> list[tuple[str, Path]]:
    """각 마크다운 파일에 고유 page ID를 부여한다.
    - 단일 stem은 기존 [[위키링크]] 호환을 위해 파일명 stem 그대로 사용
    - 서로 다른 하위 폴더에 같은 파일명이 중복될 때만 '상대폴더/stem'으로 충돌 방지
    """
    root = wiki_dir.expanduser().resolve()
    stem_counts: dict[str, int] = {}
    for p in md_files:
        stem_counts[p.stem] = stem_counts.get(p.stem, 0) + 1

    resolved: list[tuple[str, Path]] = []
    for p in md_files:
        if stem_counts[p.stem] == 1:
            pid = p.stem
        else:
            rel_parent = p.parent.relative_to(root).as_posix()
            pid = p.stem if rel_parent == "." else f"{rel_parent}/{p.stem}"
        resolved.append((pid, p))
    return resolved


def compute_workspace_fingerprint(wiki_dir: Path) -> dict:
    """마크다운 파일(경로·크기·수정시각)뿐 아니라 하위 폴더 구조까지 모두 포함한
    워크스페이스 스냅샷 지문(SHA-256)을 계산해 외부 파일/폴더 변경을 정확히 감지한다.
    """
    root = wiki_dir.expanduser().resolve()
    if not root.is_dir():
        return {
            "fingerprint": "",
            "mdCount": 0,
            "folderCount": 0,
            "folders": [],
        }
    folders, md_files = iter_wiki_entries(root)
    rel_folders = [f.relative_to(root).as_posix() for f in folders]
    hasher = hashlib.sha256()
    for rf in rel_folders:
        hasher.update(f"D:{rf}\n".encode("utf-8"))

    indexed_md_count = 0
    for mf in md_files:
        rel = mf.relative_to(root).as_posix()
        try:
            st = mf.stat()
            sig = f"F:{rel}:{st.st_size}:{st.st_mtime_ns}\n"
        except OSError:
            sig = f"F:{rel}:0:0\n"
        hasher.update(sig.encode("utf-8"))
        if mf.stem not in NOINDEX_PAGES:
            indexed_md_count += 1

    return {
        "fingerprint": hasher.hexdigest()[:20],
        "mdCount": indexed_md_count,
        "folderCount": len(rel_folders),
        "folders": rel_folders,
    }


def strip_frontmatter(text: str) -> tuple[str, str]:
    """YAML frontmatter와 본문을 분리한다."""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[3:end], text[end + 4:].lstrip("\n")
    return "", text


def get_default_wiki_dir() -> Path:
    """설치된 사용자 환경에 맞는 기본 위키 폴더를 자동 결정한다.
    우선순위: WIKI_DIR 환경변수 → 기존 ~/Documents/study-wiki/wiki(존재 시) → 프로젝트 내 ./wiki
    """
    env_dir = (os.getenv("WIKI_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    try:
        if LEGACY_DEFAULT_WIKI.is_dir():
            return LEGACY_DEFAULT_WIKI
    except OSError:
        pass
    return PORTABLE_DEFAULT_WIKI


def _load_workspace_config() -> dict:
    try:
        if WORKSPACE_CONFIG.is_file():
            raw = json.loads(WORKSPACE_CONFIG.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
    except Exception:
        pass
    return {}


def _save_workspace_config(cfg: dict) -> None:
    WORKSPACE_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    WORKSPACE_CONFIG.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_active_wiki_dir(cli_arg: str | None = None) -> Path:
    """현재 활성 위키 폴더를 반환한다.
    우선순위: CLI 인자 → index/workspace_config.json → get_default_wiki_dir()
    """
    if cli_arg and cli_arg.strip():
        return resolve_wiki_root(Path(cli_arg))
    cfg = _load_workspace_config()
    raw = str(cfg.get("wikiDir", "")).strip()
    if raw:
        p = Path(raw).expanduser()
        if p.exists():
            return resolve_wiki_root(p)
    return resolve_wiki_root(get_default_wiki_dir())


def list_registered_workspaces() -> list[dict]:
    """등록된 다중 위키 워크스페이스 목록을 최근 사용 순으로 반환한다."""
    cfg = _load_workspace_config()
    entries = cfg.get("workspaces")
    seen: set[str] = set()
    result: list[dict] = []

    def _add(path_str: str, name: str = "", last_opened: str = "") -> None:
        if not path_str:
            return
        try:
            resolved = str(Path(path_str).expanduser().resolve())
        except Exception:
            resolved = path_str
        if resolved in seen:
            return
        seen.add(resolved)
        p = Path(resolved)
        store_dir = get_workspace_store_dir(p)
        result.append({
            "id": get_workspace_id(p),
            "name": name or p.name or resolved,
            "path": resolved,
            "exists": p.is_dir(),
            "cached": (store_dir / "data.json").is_file() and (store_dir / "embeddings.npy").is_file(),
            "lastOpened": last_opened,
        })

    if isinstance(entries, list):
        for item in entries:
            if isinstance(item, dict):
                _add(
                    str(item.get("path", "")).strip(),
                    str(item.get("name", "")).strip(),
                    str(item.get("lastOpened", "")).strip(),
                )

    # 현재 활성 폴더와 기본 폴더가 목록에 없으면 자동 포함
    active = get_active_wiki_dir()
    _add(str(active))
    default_dir = get_default_wiki_dir()
    if default_dir.is_dir():
        _add(str(default_dir))

    result.sort(key=lambda x: x.get("lastOpened") or "", reverse=True)
    return result


def set_active_wiki_dir(wiki_dir: str, name: str = "") -> Path:
    """사용자가 선택한 위키 폴더를 활성 경로로 저장하고 다중 워크스페이스 목록에도 등록/갱신한다."""
    resolved = resolve_wiki_root(Path(wiki_dir))
    resolved_str = str(resolved)
    display_name = name.strip() or (
        resolved.parent.name if resolved.name == "wiki" and resolved.parent.name else resolved.name
    ) or resolved_str
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    cfg = _load_workspace_config()
    existing = cfg.get("workspaces")
    workspaces: list[dict] = []
    found = False
    if isinstance(existing, list):
        for item in existing:
            if not isinstance(item, dict):
                continue
            p_raw = str(item.get("path", "")).strip()
            if not p_raw:
                continue
            try:
                p_norm = str(Path(p_raw).expanduser().resolve())
            except Exception:
                p_norm = p_raw
            if p_norm == resolved_str:
                workspaces.append({
                    "id": get_workspace_id(resolved),
                    "name": name.strip() or str(item.get("name", "")).strip() or display_name,
                    "path": resolved_str,
                    "lastOpened": now,
                })
                found = True
            else:
                workspaces.append({
                    "id": str(item.get("id") or get_workspace_id(Path(p_norm))),
                    "name": str(item.get("name") or Path(p_norm).name or p_norm),
                    "path": p_norm,
                    "lastOpened": str(item.get("lastOpened") or ""),
                })
    if not found:
        workspaces.append({
            "id": get_workspace_id(resolved),
            "name": display_name,
            "path": resolved_str,
            "lastOpened": now,
        })

    cfg["wikiDir"] = resolved_str
    cfg["workspaces"] = workspaces
    _save_workspace_config(cfg)
    return resolved


def remove_registered_workspace(wiki_dir: str) -> list[dict]:
    """등록된 워크스페이스 목록에서 항목을 제거한다 (로컬 폴더 파일은 삭제하지 않는다)."""
    target = str(Path(wiki_dir).expanduser().resolve())
    cfg = _load_workspace_config()
    existing = cfg.get("workspaces")
    kept: list[dict] = []
    if isinstance(existing, list):
        for item in existing:
            if not isinstance(item, dict):
                continue
            p_raw = str(item.get("path", "")).strip()
            try:
                p_norm = str(Path(p_raw).expanduser().resolve())
            except Exception:
                p_norm = p_raw
            if p_norm != target:
                kept.append(item)
    cfg["workspaces"] = kept
    _save_workspace_config(cfg)
    return list_registered_workspaces()


def ensure_wiki_dir(wiki_dir: Path) -> Path:
    """폴더가 아직 없으면 생성한다."""
    wiki_dir.mkdir(parents=True, exist_ok=True)
    return wiki_dir
