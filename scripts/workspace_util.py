"""크로스 플랫폼(macOS / Windows / Linux) 위키 폴더 경로 해석 및 설정 관리."""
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


def get_workspace_cache_dir(wiki_dir: Path) -> Path:
    """위키 폴더 경로별 독립 임베딩 캐시 디렉터리(index/cache/<hash>)를 반환한다."""
    key = hashlib.sha256(str(wiki_dir.expanduser().resolve()).encode("utf-8")).hexdigest()[:16]
    return ROOT / "index" / "cache" / key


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


def get_active_wiki_dir(cli_arg: str | None = None) -> Path:
    """현재 활성 위키 폴더를 반환한다.
    우선순위: CLI 인자 → index/workspace_config.json → get_default_wiki_dir()
    """
    if cli_arg and cli_arg.strip():
        return Path(cli_arg).expanduser()
    try:
        if WORKSPACE_CONFIG.is_file():
            cfg = json.loads(WORKSPACE_CONFIG.read_text(encoding="utf-8"))
            raw = str(cfg.get("wikiDir", "")).strip()
            if raw:
                p = Path(raw).expanduser()
                if p.exists():
                    return p
    except Exception:
        pass
    return get_default_wiki_dir()


def set_active_wiki_dir(wiki_dir: str) -> Path:
    """사용자가 선택한 위키 폴더 경로를 index/workspace_config.json에 저장한다."""
    resolved = Path(wiki_dir).expanduser().resolve()
    WORKSPACE_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    WORKSPACE_CONFIG.write_text(
        json.dumps({"wikiDir": str(resolved)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return resolved


def ensure_wiki_dir(wiki_dir: Path) -> Path:
    """폴더가 아직 없으면 기본 하위 디렉터리(concepts, courses)를 생성한다."""
    wiki_dir.mkdir(parents=True, exist_ok=True)
    return wiki_dir
