"""크로스 플랫폼(macOS / Windows / Linux) 위키 폴더 경로 해석 및 설정 관리."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_CONFIG = ROOT / "index" / "workspace_config.json"
LEGACY_DEFAULT_WIKI = Path.home() / "Documents" / "study-wiki" / "wiki"
PORTABLE_DEFAULT_WIKI = ROOT / "wiki"


def get_default_wiki_dir() -> Path:
    """설치된 사용자 환경에 맞는 기본 위키 폴더를 자동 결정한다.
    우선순위: WIKI_DIR 환경변수 → 기존 ~/Documents/study-wiki/wiki(존재 시) → 프로젝트 내 ./wiki
    """
    env_dir = (os.getenv("WIKI_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if LEGACY_DEFAULT_WIKI.is_dir():
        return LEGACY_DEFAULT_WIKI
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
