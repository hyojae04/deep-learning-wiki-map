"""위키 폴더(하위 폴더 + 마크다운 전체)를 읽어 워크스페이스 독립 저장소(index/workspaces/<hash>/data.json)를 만든다.

실행:
  python3 scripts/build_data.py [위키 폴더 경로] [--sync-public]
- 기본 모드: 앱 소스(public/)를 건드리지 않고 index/workspaces/<hash>/data.json에만 저장한다.
- --sync-public: 정적 오프라인 데모용 public/data.json + public/bodies/*.md까지 함께 갱신한다.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from workspace_util import (  # noqa: E402
    NOINDEX_PAGES,
    compute_workspace_fingerprint,
    ensure_wiki_dir,
    get_active_wiki_dir,
    get_workspace_id,
    get_workspace_store_dir,
    iter_wiki_markdown_files,
    resolve_page_ids,
    strip_frontmatter,
)

SKIP = NOINDEX_PAGES | {"용어사전"}
VALID_KINDS = {"concepts", "courses", "exams", "questions"}
ACADEMIC_SEM_RE = re.compile(r"^([12]-\d)_(.+)$")
ACADEMIC_YEAR_RE = re.compile(r"^([12])[-_]")
LINK = re.compile(r"\[\[([^\]|#]*)(?:#([^\]|]*))?(?:\\?\|[^\]]*)?\]\]")


def links(text: str) -> list[str]:
    """[[페이지]], [[페이지#제목|별칭]], 표 안의 [[페이지\\|별칭]] → 페이지 이름 목록"""
    return [m.group(1).rstrip("\\").strip() for m in LINK.finditer(text)]


def subject_label(key: str) -> str:
    m = ACADEMIC_SEM_RE.match(key)
    if m:
        return m.group(2).replace("_", " ")
    return key.replace("_", " ")


def subject_semester(key: str) -> str:
    m = ACADEMIC_SEM_RE.match(key)
    return m.group(1) if m else "기타"


def extract_front_list(front: str, key: str) -> list[str]:
    """frontmatter에서 key: [a, b] 또는 key: value 형태의 항목을 추출한다."""
    m = re.search(rf"^{key}:\s*(.+)$", front, re.M)
    if not m:
        return []
    raw = m.group(1).strip()
    if not raw:
        return []
    # 위키링크 형태 (예: courses: ["[[index#2-2_자료구조|자료구조]]"]) 우선 추출
    wiki_targets = [s.strip() for _, s in LINK.findall(raw) if s.strip()]
    if wiki_targets:
        return wiki_targets
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    out = []
    for part in raw.split(","):
        cleaned = part.strip().strip("\"'")
        if cleaned:
            out.append(cleaned)
    return out


def infer_folder_category(rel_parent: str) -> str:
    """일반 프로젝트·중첩 폴더 구조에서 과목/카테고리 ID를 추출한다.
    표준 위키 구조(concepts/courses/exams/questions 또는 wiki/courses 등)는 폴더명을 과목으로 오인하지 않는다."""
    if not rel_parent or rel_parent == ".":
        return ""
    parts = [p for p in rel_parent.split("/") if p]
    if not parts:
        return ""
    if parts[0].lower() == "wiki" and len(parts) > 1 and parts[1] in VALID_KINDS:
        parts = parts[1:]
    if parts[0] in VALID_KINDS:
        return "/".join(parts[1:]) if len(parts) > 1 else ""
    if parts[-1] in VALID_KINDS:
        return ""
    return "/".join(parts)


def extract_keywords(body: str, limit: int = 32) -> list[str]:
    """문서 본문의 소제목·강조(**...**)·코드(`...`)에서 검색용 핵심 하위 개념 키워드를 추출한다."""
    seen: set[str] = set()
    out: list[str] = []
    clean_parts = []
    for i, sec in enumerate(re.split(r"^## ", body, flags=re.M)):
        if i > 0:
            head = sec.partition("\n")[0]
            if "출처" in head or "참고" in head:
                continue
        clean_parts.append(sec)
    src = "\n".join(clean_parts)

    def add(raw: str):
        t = re.sub(r"^\d+\.\s*", "", raw).strip(" `:.,()[]*")
        if len(t) < 2 or len(t) > 24:
            return
        if t in {"한 줄 정의", "쉬운 비유", "원리", "왜 필요한가", "활용", "한계", "관련 개념", "출처", "참고", "복습"}:
            return
        low = t.lower()
        if low not in seen:
            seen.add(low)
            out.append(t)

    for m in re.finditer(r"^#{2,3}\s+(.+)$", src, flags=re.M):
        add(m.group(1))
    for m in re.finditer(r"`([^`\n]{2,20})`", src):
        cand = m.group(1).strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-+]*|[가-힣][가-힣0-9\s]{1,14}", cand):
            add(cand)
    for m in re.finditer(r"\*\*([^*\n]{2,20})\*\*", src):
        add(m.group(1))
    return out[:limit]


def build(wiki_dir: Path, sync_public: bool = False) -> dict:
    wiki_root = wiki_dir.expanduser().resolve()
    md_files = iter_wiki_markdown_files(wiki_root)
    resolved_files = resolve_page_ids(wiki_root, md_files)
    fp = compute_workspace_fingerprint(wiki_root)

    nodes: dict[str, dict] = {}
    bodies: dict[str, str] = {}
    stem_to_id: dict[str, str] = {}

    for page_id, path in resolved_files:
        if path.stem in SKIP:
            continue
        front, body = strip_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
        rel_path = path.relative_to(wiki_root).as_posix()
        rel_parent = path.parent.relative_to(wiki_root).as_posix()
        rel_parent = "" if rel_parent == "." else rel_parent
        parent_name = path.parent.name
        top_dir = rel_parent.split("/", 1)[0] if rel_parent else ""
        kind = parent_name if parent_name in VALID_KINDS else (top_dir if top_dir in VALID_KINDS else "concepts")
        title = next((l[2:].strip() for l in body.splitlines() if l.startswith("# ")), path.stem)

        if kind == "courses":
            m = re.search(r"^course:\s*(\S+)", front, re.M)
            subjects = [m.group(1)] if m else [path.stem.rsplit("_", 1)[0]]
        else:
            subjects = extract_front_list(front, "courses")
            if not subjects:
                subjects = extract_front_list(front, "category") or extract_front_list(front, "subject")
            if not subjects:
                folder_cat = infer_folder_category(rel_parent)
                if folder_cat:
                    subjects = [folder_cat]

        nodes[page_id] = {
            "id": page_id,
            "kind": kind,
            "title": title,
            "subjects": subjects,
            "relPath": rel_path,
            "folder": rel_parent,
        }
        bodies[page_id] = body
        stem_to_id.setdefault(path.stem, page_id)

    edges: set[tuple[str, str]] = set()
    for name, body in bodies.items():
        for raw_target in links(body):
            target = raw_target if raw_target in nodes else stem_to_id.get(raw_target)
            if target and target in nodes and target != name:
                edges.add(tuple(sorted((name, target))))

    degree = {n: 0 for n in nodes}
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1

    for n in nodes.values():
        n["degree"] = degree[n["id"]]
        years = {m.group(1) for s in n["subjects"] if (m := ACADEMIC_YEAR_RE.match(s))}
        n["year"] = "both" if len(years) > 1 else (years.pop() if years else "none")

    homonyms, bridges, words = [], [], []
    gloss_path = wiki_root / "용어사전.md"
    if not gloss_path.exists() and (wiki_root / "wiki" / "용어사전.md").exists():
        gloss_path = wiki_root / "wiki" / "용어사전.md"
    lower_bodies = [b.lower() for b in bodies.values()]
    if gloss_path.exists():
        gloss = gloss_path.read_text(encoding="utf-8", errors="replace")
        sections = re.split(r"^## ", gloss, flags=re.M)
        sec = {s.split("\n", 1)[0].strip(): s for s in sections}

        def table_rows(text: str):
            rows = []
            for line in text.splitlines():
                if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
                    cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
                    rows.append(cells)
            return rows[1:]

        part1 = next((v for k, v in sec.items() if k.startswith("1.")), "")
        for block in re.split(r"^### ", part1, flags=re.M)[1:]:
            head, rest = block.split("\n", 1)
            note = " ".join(l[1:].strip() for l in rest.splitlines() if l.startswith(">"))
            senses = [
                {"where": r[0], "meaning": r[1], "pages": [p for p in links(r[2]) if p in nodes]}
                for r in table_rows(rest) if len(r) >= 3
            ]
            homonyms.append({"term": head.strip(), "note": note, "senses": senses})

        part2 = next((v for k, v in sec.items() if k.startswith("2.")), "")
        for r in table_rows(part2):
            if len(r) >= 3:
                bridges.append({
                    "from": r[0],
                    "to": r[1],
                    "why": r[2],
                    "fromPages": [p for p in links(r[0]) if p in nodes],
                    "toPages": [p for p in links(r[1]) if p in nodes],
                })

        part3 = next((v for k, v in sec.items() if k.startswith("3.")), "")
        for r in table_rows(part3):
            ls = links(r[0])
            if ls and ls[0] in nodes:
                wid = ls[0]
                title = nodes[wid]["title"]
                raw_terms = [wid, title.split("(")[0].strip()]
                m_en = re.search(r"\(([^)]+)\)", title)
                if m_en:
                    raw_terms.append(m_en.group(1).strip())
                terms = []
                for t in raw_terms:
                    low = t.strip().lower()
                    if len(low) >= 2 and low not in terms:
                        terms.append(low)
                pat = re.compile("|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)))
                mentions, page_hits = 0, 0
                for txt in lower_bodies:
                    cnt = len(pat.findall(txt))
                    if cnt:
                        mentions += cnt
                        page_hits += 1
                words.append({
                    "id": wid,
                    "def": r[1],
                    "courses": r[2] if len(r) > 2 else "",
                    "mentions": mentions,
                    "pageHits": page_hits,
                    "keywords": extract_keywords(bodies[wid]),
                })
    else:
        for wid, n in nodes.items():
            first_line = next((l.strip() for l in bodies[wid].splitlines() if l.strip() and not l.startswith("#")), "")
            words.append({
                "id": wid,
                "def": first_line[:180] or f"{n['title']} 문서",
                "courses": ", ".join(subject_label(s) for s in n["subjects"]),
                "mentions": n["degree"],
                "pageHits": max(1, n["degree"]),
                "keywords": extract_keywords(bodies[wid]),
            })
        # 용어사전.md가 없는 일반 프로젝트 폴더에서도 서로 다른 폴더에 같은 개념 파일명이 있으면 자동으로 동음이의어 후보 구성
        by_stem: dict[str, list[dict]] = {}
        generic_stems = {"readme", "index", "changelog", "license", "todo", "notes", "summary"}
        for n in nodes.values():
            stem = Path(n.get("relPath", n["id"])).stem
            if stem.lower() in generic_stems or len(stem) < 2:
                continue
            by_stem.setdefault(stem.lower(), []).append(n)
        for group in by_stem.values():
            if len(group) < 2:
                continue
            term = Path(group[0].get("relPath", group[0]["id"])).stem
            senses = []
            for n in group:
                where = ", ".join(subject_label(s) for s in n["subjects"]) or n.get("folder") or "루트"
                meaning = next((l.strip() for l in bodies[n["id"]].splitlines() if l.strip() and not l.startswith("#")), n["title"])[:100]
                senses.append({"where": where, "meaning": meaning, "pages": [n["id"]]})
            homonyms.append({
                "term": term,
                "note": "자동 감지: 서로 다른 폴더/과목에 같은 이름의 개념 문서가 존재합니다.",
                "senses": senses,
            })

    existing_word_ids = {w["id"] for w in words}
    for wid, n in nodes.items():
        if n["kind"] == "concepts" and wid not in existing_word_ids:
            first_line = next((l.strip() for l in bodies[wid].splitlines() if l.strip() and not l.startswith("#")), "")
            words.append({
                "id": wid,
                "def": first_line[:180] or f"{n['title']} 개념 문서",
                "courses": ", ".join(subject_label(s) for s in n["subjects"]),
                "mentions": n["degree"],
                "pageHits": max(1, n["degree"]),
                "keywords": extract_keywords(bodies[wid]),
            })

    # 과목/카테고리 목록: 실제로 마크다운 문서가 속한 과목·폴더만 등록 (빈 하위 폴더로 목록 오염 방지)
    subj_keys = sorted({s for n in nodes.values() for s in n["subjects"]})

    shared: dict[tuple[str, str], list[str]] = {}
    for n in nodes.values():
        if n["kind"] != "concepts":
            continue
        ss = sorted(set(n["subjects"]))
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                shared.setdefault((ss[i], ss[j]), []).append(n["id"])
    cross: dict[tuple[str, str], int] = {}
    for a, b in edges:
        for sa in set(nodes[a]["subjects"]):
            for sb in set(nodes[b]["subjects"]):
                if sa != sb:
                    key = tuple(sorted((sa, sb)))
                    cross[key] = cross.get(key, 0) + 1

    subjects = [
        {
            "id": k,
            "label": subject_label(k),
            "semester": subject_semester(k),
            "pages": sum(1 for n in nodes.values() if k in n["subjects"]),
        }
        for k in subj_keys
    ]
    subject_links = [
        {
            "source": a,
            "target": b,
            "concepts": shared.get((a, b), []),
            "crossLinks": cross.get((a, b), 0),
        }
        for (a, b) in sorted(set(shared) | set(cross))
    ]

    node_list = list(nodes.values())
    if sync_public:
        bodies_dir = ROOT / "public" / "bodies"
        bodies_dir.mkdir(parents=True, exist_ok=True)
        for stale in bodies_dir.glob("*.md"):
            stale.unlink()
        for idx, n in enumerate(node_list):
            n["bodyIdx"] = idx
            (bodies_dir / f"{idx}.md").write_text(bodies[n["id"]], encoding="utf-8")

    data = {
        "nodes": node_list,
        "edges": [{"source": a, "target": b} for a, b in sorted(edges)],
        "homonyms": homonyms,
        "bridges": bridges,
        "words": words,
        "subjects": subjects,
        "subjectLinks": subject_links,
        "workspaceMeta": {
            "wikiDir": str(wiki_root),
            "workspaceId": get_workspace_id(wiki_root),
            "name": wiki_root.name or str(wiki_root),
            **fp,
        },
    }

    assert all(a in nodes and b in nodes for a, b in edges)
    assert all(l["source"] in subj_keys and l["target"] in subj_keys for l in subject_links)
    assert links("[[a\\|b]] [[c#d|e]] [[f]]") == ["a", "c", "f"]

    store_dir = get_workspace_store_dir(wiki_root)
    store_dir.mkdir(parents=True, exist_ok=True)
    out_store = store_dir / "data.json"
    out_store.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    if sync_public:
        out_pub = ROOT / "public" / "data.json"
        out_pub.parent.mkdir(exist_ok=True)
        out_pub.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    extra = f" + public/bodies/{len(node_list)}개" if sync_public else ""
    print(
        f"페이지 {len(nodes)} · 폴더 {fp['folderCount']} · 링크 {len(edges)} · 동음이의어 {len(homonyms)} · "
        f"과목/카테고리 {len(subjects)} → {out_store.relative_to(ROOT)}{extra}"
    )
    return data


def main():
    parser = argparse.ArgumentParser(description="위키 폴더 → 워크스페이스 독립 data.json 생성")
    parser.add_argument("wiki_dir", nargs="?", default=None, help="위키 폴더 경로")
    parser.add_argument("--sync-public", action="store_true", help="정적 오프라인 데모용 public/data.json + public/bodies/도 함께 갱신")
    args = parser.parse_args()

    wiki_dir = get_active_wiki_dir(args.wiki_dir)
    if not wiki_dir.exists():
        if args.wiki_dir:
            sys.exit(f"위키 폴더를 찾지 못했습니다: {wiki_dir}")
        ensure_wiki_dir(wiki_dir)
    if not wiki_dir.is_dir():
        sys.exit(f"위키 경로가 폴더가 아닙니다: {wiki_dir}")

    build(wiki_dir, sync_public=args.sync_public)


if __name__ == "__main__":
    main()
