"""위키 폴더를 읽어 시각화용 public/data.json을 만든다.
실행: python3 scripts/build_data.py [위키 폴더 경로]  (기본: ~/Documents/study-wiki/wiki)"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from workspace_util import NOINDEX_PAGES, ensure_wiki_dir, get_active_wiki_dir  # noqa: E402

WIKI = get_active_wiki_dir(sys.argv[1] if len(sys.argv) > 1 else None)
if not WIKI.exists():
    if len(sys.argv) > 1:
        sys.exit(f"위키 폴더를 찾지 못했습니다: {WIKI}")
    ensure_wiki_dir(WIKI)
if not WIKI.is_dir():
    sys.exit(f"위키 경로가 폴더가 아닙니다: {WIKI}")
SKIP = NOINDEX_PAGES | {"용어사전"}  # 허브 및 noindex 문서는 그래프·검색에서 제외
VALID_KINDS = {"concepts", "courses", "exams", "questions"}

LINK = re.compile(r"\[\[([^\]|#]*)(?:#([^\]|]*))?(?:\\?\|[^\]]*)?\]\]")


def split_front(text):
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[3:end], text[end + 4:].lstrip("\n")
    return "", text


def links(text):
    """[[페이지]], [[페이지#제목|별칭]], 표 안의 [[페이지\\|별칭]] → 페이지 이름 목록"""
    return [m.group(1).rstrip("\\").strip() for m in LINK.finditer(text)]


def subject_label(key):  # "2-2_데이터_분석_입문" → "데이터 분석 입문"
    return key.split("_", 1)[1].replace("_", " ") if "_" in key else key


def extract_keywords(body: str, limit: int = 32) -> list[str]:
    """문서 본문의 소제목·강조(**...**)·코드(`...`)에서 검색용 핵심 하위 개념 키워드를 추출한다."""
    seen: set[str] = set()
    out: list[str] = []
    # 출처/참고 섹션 제외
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


def build():
    nodes, bodies = {}, {}
    for path in sorted(WIKI.rglob("*.md")):
        name = path.stem
        if name in SKIP:
            continue
        front, body = split_front(path.read_text(encoding="utf-8"))
        raw_kind = path.parent.name  # concepts / courses / exams / questions
        kind = raw_kind if raw_kind in VALID_KINDS else "concepts"
        title = next((l[2:].strip() for l in body.splitlines() if l.startswith("# ")), name)
        if kind == "courses":
            m = re.search(r"^course:\s*(\S+)", front, re.M)
            subjects = [m.group(1)] if m else [name.rsplit("_", 1)[0]]
        else:
            # concepts의 courses: ["[[index#2-2_자료구조|자료구조]]", ...]
            line = re.search(r"^courses:(.*)$", front, re.M)
            subjects = [s for _, s in LINK.findall(line.group(1))] if line else []
            if not subjects and path.parent != WIKI and raw_kind not in VALID_KINDS:
                subjects = [raw_kind]
        nodes[name] = {"id": name, "kind": kind, "title": title, "subjects": subjects}
        bodies[name] = body

    edges = set()
    for name, body in bodies.items():
        for t in links(body):
            if t in nodes and t != name:
                edges.add(tuple(sorted((name, t))))
    degree = {n: 0 for n in nodes}
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1
    for n in nodes.values():
        n["degree"] = degree[n["id"]]
        years = {s[0] for s in n["subjects"]}
        n["year"] = "both" if len(years) > 1 else (years.pop() if years else "none")

    homonyms, bridges, words = [], [], []
    gloss_path = WIKI / "용어사전.md"
    lower_bodies = [b.lower() for b in bodies.values()]
    if gloss_path.exists():
        gloss = gloss_path.read_text(encoding="utf-8")
        sections = re.split(r"^## ", gloss, flags=re.M)
        sec = {s.split("\n", 1)[0].strip(): s for s in sections}

        def table_rows(text):
            rows = []
            for line in text.splitlines():
                if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
                    cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
                    rows.append(cells)
            return rows[1:]  # 머리글 제외

        # 1. 같은 말, 다른 뜻
        part1 = next((v for k, v in sec.items() if k.startswith("1.")), "")
        for block in re.split(r"^### ", part1, flags=re.M)[1:]:
            head, rest = block.split("\n", 1)
            note = " ".join(l[1:].strip() for l in rest.splitlines() if l.startswith(">"))
            senses = [
                {"where": r[0], "meaning": r[1], "pages": [p for p in links(r[2]) if p in nodes]}
                for r in table_rows(rest) if len(r) >= 3
            ]
            homonyms.append({"term": head.strip(), "note": note, "senses": senses})

        # 2. 과목을 넘나드는 같은 원리
        part2 = next((v for k, v in sec.items() if k.startswith("2.")), "")
        for r in table_rows(part2):
            if len(r) >= 3:
                bridges.append({"from": r[0], "to": r[1], "why": r[2],
                                "fromPages": [p for p in links(r[0]) if p in nodes],
                                "toPages": [p for p in links(r[1]) if p in nodes]})

        # 3. 전체 용어 (워드 클라우드 + 실제 본문 출현 빈도 랭킹)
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
                words.append({"id": wid, "def": r[1], "courses": r[2] if len(r) > 2 else "",
                              "mentions": mentions, "pageHits": page_hits,
                              "keywords": extract_keywords(bodies[wid])})
    else:
        # 용어사전.md가 없는 사용자 지정 폴더는 문서 제목/첫 줄로 용어사전을 자동 구성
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

    # 용어사전.md에 누락된 concepts 페이지도 자동으로 사전에 보강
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

    # 과목 연결: 두 과목이 함께 다루는 개념 수
    subj_keys = sorted({s for n in nodes.values() for s in n["subjects"]})
    shared = {}
    for n in nodes.values():
        if n["kind"] != "concepts":
            continue
        ss = sorted(set(n["subjects"]))
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                shared.setdefault((ss[i], ss[j]), []).append(n["id"])
    # 과목이 다른 페이지끼리 이어진 위키 링크 수
    cross = {}
    for a, b in edges:
        for sa in set(nodes[a]["subjects"]):
            for sb in set(nodes[b]["subjects"]):
                if sa != sb:
                    key = tuple(sorted((sa, sb)))
                    cross[key] = cross.get(key, 0) + 1
    subjects = [{"id": k, "label": subject_label(k), "semester": k.split("_")[0],
                 "pages": sum(1 for n in nodes.values() if k in n["subjects"])} for k in subj_keys]
    subject_links = [{"source": a, "target": b, "concepts": shared.get((a, b), []),
                      "crossLinks": cross.get((a, b), 0)}
                     for (a, b) in sorted(set(shared) | set(cross))]

    node_list = list(nodes.values())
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
    }

    # 자체 점검
    assert all(a in nodes and b in nodes for a, b in edges)
    assert all(l["source"] in subj_keys and l["target"] in subj_keys for l in subject_links)
    assert links("[[a\\|b]] [[c#d|e]] [[f]]") == ["a", "c", "f"]

    out = ROOT / "public" / "data.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"페이지 {len(nodes)} · 링크 {len(edges)} · 동음이의어 {len(homonyms)} · "
          f"과목 연결 {len(bridges)} · 용어 {len(words)} · 과목 {len(subjects)} → {out.name} + bodies/{len(node_list)}개")


if __name__ == "__main__":
    build()
