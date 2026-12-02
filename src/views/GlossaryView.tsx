import { memo, useEffect, useMemo, useState } from 'react';
import { BookOpen } from 'lucide-react';
import { Button } from '@astryxdesign/core/Button';
import { Divider } from '@astryxdesign/core/Divider';
import { Heading } from '@astryxdesign/core/Heading';
import { HStack } from '@astryxdesign/core/HStack';
import { Icon } from '@astryxdesign/core/Icon';
import { Link } from '@astryxdesign/core/Link';
import { Selector } from '@astryxdesign/core/Selector';
import { StackItem } from '@astryxdesign/core/Stack';
import { Table, pixel } from '@astryxdesign/core/Table';
import { Text } from '@astryxdesign/core/Text';
import { TextInput } from '@astryxdesign/core/TextInput';
import { Token } from '@astryxdesign/core/Token';
import { VStack } from '@astryxdesign/core/VStack';
import { COLOR, plain, type Homonym, type Sense, type Wiki, type WikiNode, type Word } from '../lib/data';
import { termRelations, type Relation } from '../lib/relations';
import { HOMONYM_COLOR, REL_COLOR } from './HomonymGraph';
import { PageLink, WikiMarkdown } from './panels';
import { findBest, type ViewProps } from './types';

type SortKey = 'homonym' | 'mentions' | 'pageHits' | 'alpha';
type FilterMode = 'all' | 'homonym';

export type GlossaryEntry = {
  id: string;
  label: string;
  def: string;
  courses: string;
  subjects: string[];
  keywords: string[];
  mentionsCount: number;
  pageHitsCount: number;
  degree: number;
  node?: WikiNode;
  word?: Word;
  homonym?: Homonym;
};

type KnVertex = { idx: number; label: string; sense: Sense; x: number; y: number; ang: number };
type KnRel = Relation & { aV: KnVertex; bV: KnVertex };

function normalizeTokens(raw: string): string[] {
  return raw
    .split(/[()/·,]/)
    .map(s => s.trim().toLowerCase())
    .filter(Boolean);
}

/** 위키 용어와 동음이의어를 하나의 통합 사전 목록으로 병합한다 (이름이 정확히 일치할 때만 동음이의어 결합) */
export function buildGlossaryEntries(wiki: Wiki): GlossaryEntry[] {
  const matchedHomonyms = new Set<Homonym>();

  const findHomonym = (word: Word, node?: WikiNode): Homonym | undefined => {
    const wid = word.id.trim().toLowerCase();
    const wtitle = (node?.title ?? word.id).replace(/\s*\(.*\)/, '').trim().toLowerCase();
    for (const h of wiki.homonyms) {
      if (matchedHomonyms.has(h)) continue;
      const tokens = normalizeTokens(h.term);
      if (tokens.includes(wid) || tokens.includes(wtitle)) {
        matchedHomonyms.add(h);
        return h;
      }
    }
    return undefined;
  };

  const entries: GlossaryEntry[] = wiki.words.map(w => {
    const node = wiki.byId.get(w.id);
    const homonym = findHomonym(w, node);
    return {
      id: w.id,
      label: node?.title ?? w.id,
      def: w.def,
      courses: w.courses,
      subjects: node?.subjects ?? [],
      keywords: w.keywords ?? [],
      mentionsCount: w.mentions ?? node?.degree ?? 0,
      pageHitsCount: w.pageHits ?? node?.degree ?? 0,
      degree: node?.degree ?? 0,
      node,
      word: w,
      homonym,
    };
  });

  // words에 정확히 대응되지 않은 동음이의어(예: 인덱스, 쿼리, 노드, 모델 등)는 독립 항목으로 추가
  for (const h of wiki.homonyms) {
    if (matchedHomonyms.has(h)) continue;
    const baseLabel = h.term.replace(/\s*\(.*\)/, '').trim();
    const sensePages = [...new Set(h.senses.flatMap(s => s.pages))];
    const subjSet = new Set<string>();
    let degSum = 0;
    for (const pid of sensePages) {
      const n = wiki.byId.get(pid);
      if (n) {
        degSum += n.degree;
        for (const s of n.subjects) subjSet.add(s);
      }
    }
    entries.push({
      id: `hom:${h.term}`,
      label: baseLabel,
      def: h.note || `${h.senses.length}개 분야에서 서로 다른 맥락으로 쓰이는 동음이의어입니다.`,
      courses: h.senses.map(s => plain(s.where)).join(', '),
      subjects: [...subjSet],
      keywords: normalizeTokens(h.term),
      mentionsCount: degSum,
      pageHitsCount: sensePages.length,
      degree: degSum,
      homonym: h,
    });
  }

  return entries;
}

/** 한국어 검색어 변형(예: "for문" → ["for문", "for"], "반복문" → ["반복문", "반복"])을 생성해 매칭률을 높인다 */
function expandQueryTerms(raw: string): string[] {
  const base = raw.trim().toLowerCase();
  if (!base) return [];
  const parts = base.split(/[\s,/]+/).filter(Boolean);
  const out = new Set<string>([base]);
  for (const p of parts) {
    out.add(p);
    const stripped = p.replace(/(이란|에서|으로|문|은|는|이|가|을|를|의|에|로)$/, '');
    if (stripped.length >= 2) out.add(stripped);
  }
  return [...out];
}

/** 단일 동음이의어의 정n각형 완전 그래프(K_n) + Union-Find 추이 폐포 시각화 */
const HomonymKnGraph = memo(function HomonymKnGraph({
  wiki,
  term,
  activeSense,
  onSelectSense,
  onStatus,
}: {
  wiki: Wiki;
  term: Homonym;
  activeSense: number | null;
  onSelectSense: (idx: number | null) => void;
  onStatus: (s: string | null) => void;
}) {
  const [hoverRel, setHoverRel] = useState<KnRel | null>(null);
  const [hoverVertex, setHoverVertex] = useState<number | null>(null);

  const { vertices, rels, W, H } = useMemo(() => {
    const W = 440;
    const H = 250;
    const cx = W / 2;
    const cy = H / 2;
    const n = term.senses.length;
    const r = n <= 2 ? 96 : Math.min(92, 76 + n * 4);
    const baseAngle = n === 2 ? 0 : -Math.PI / 2;

    const vertices: KnVertex[] = term.senses.map((s, si) => {
      const ang = n === 2 ? baseAngle + (si === 0 ? Math.PI : 0) : baseAngle + (si / n) * 2 * Math.PI;
      return {
        idx: si,
        label: plain(s.where),
        sense: s,
        x: cx + r * Math.cos(ang),
        y: cy + r * Math.sin(ang),
        ang,
      };
    });

    // Union-Find로 'same'(같은 원리) 추이적 폐포 구성
    const sameMap = new Map<string, Relation>();
    const group = vertices.map((_, i) => i);
    const find = (x: number): number => (group[x] === x ? x : (group[x] = find(group[x])));
    const groupWhy = new Map<number, string>();
    for (const rel of termRelations(wiki, term)) {
      if (rel.kind === 'same') {
        const key = rel.a < rel.b ? `${rel.a}-${rel.b}` : `${rel.b}-${rel.a}`;
        sameMap.set(key, rel);
        const ra = find(rel.a);
        const rb = find(rel.b);
        group[rb] = ra;
        if (rel.why) groupWhy.set(ra, rel.why);
      }
    }

    const rels: KnRel[] = [];
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const direct = sameMap.get(`${i}-${j}`);
        const sameGroup = find(i) === find(j);
        rels.push({
          a: i,
          b: j,
          kind: direct || sameGroup ? 'same' : 'name',
          why: direct?.why ?? (sameGroup ? groupWhy.get(find(i)) : undefined),
          aV: vertices[i],
          bV: vertices[j],
        });
      }
    }

    return { vertices, rels, W, H };
  }, [wiki, term]);

  const focusedIdx = hoverVertex ?? activeSense;

  return (
    <VStack gap={1.5}>
      <HStack hAlign="between" vAlign="center" wrap="wrap" gap={2}>
        <Text weight="semibold">과목별 의미 관계 (정{vertices.length}각형 K{vertices.length})</Text>
        <Text type="supporting" color="secondary">
          {hoverRel
            ? `${hoverRel.aV.label} ↔ ${hoverRel.bV.label}: ${hoverRel.kind === 'same' ? '같은 원리' : '이름만 같음'}${hoverRel.why ? ` · ${plain(hoverRel.why)}` : ''}`
            : '꼭짓점이나 선을 올리면 관계 설명이 표시됩니다'}
        </Text>
      </HStack>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{
          width: '100%',
          maxHeight: 250,
          display: 'block',
          background: COLOR.surface,
          borderRadius: 'var(--radius-md)',
          border: `1px solid ${COLOR.edge}`,
        }}
      >
        {rels.map((r, i) => {
          const isRelHover = hoverRel === r;
          const isAdj = focusedIdx === null || r.a === focusedIdx || r.b === focusedIdx;
          const opacity = isRelHover ? 1 : isAdj ? 0.9 : 0.2;
          return (
            <g
              key={i}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => {
                setHoverRel(r);
                onStatus(
                  `${term.term} · ${r.aV.label} ↔ ${r.bV.label} (${r.kind === 'same' ? '같은 원리' : '이름만 같음'})`,
                );
              }}
              onMouseLeave={() => {
                setHoverRel(null);
                onStatus(null);
              }}
            >
              {/* 클릭/호버 히트 영역 확보 */}
              <line x1={r.aV.x} y1={r.aV.y} x2={r.bV.x} y2={r.bV.y} stroke="transparent" strokeWidth={12} />
              <line
                x1={r.aV.x}
                y1={r.aV.y}
                x2={r.bV.x}
                y2={r.bV.y}
                stroke={REL_COLOR[r.kind]}
                strokeWidth={isRelHover ? 3 : r.kind === 'same' ? 2.2 : 1.8}
                strokeDasharray={r.kind === 'name' ? '5 4' : undefined}
                strokeOpacity={opacity}
              />
            </g>
          );
        })}

        {vertices.map(v => {
          const isFocused = focusedIdx === v.idx;
          const dimmed = focusedIdx !== null && !isFocused && !rels.some(r => (r.a === focusedIdx && r.b === v.idx) || (r.b === focusedIdx && r.a === v.idx));
          const cos = Math.cos(v.ang);
          const sin = Math.sin(v.ang);
          const lx = v.x + cos * 16;
          const ly = v.y + sin * 18 + (Math.abs(sin) < 0.3 ? 4 : sin > 0 ? 6 : -2);
          const anchor = Math.abs(cos) < 0.25 ? 'middle' : cos > 0 ? 'start' : 'end';

          return (
            <g
              key={v.idx}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => {
                setHoverVertex(v.idx);
                onStatus(`${v.label}: ${plain(v.sense.meaning)}`);
              }}
              onMouseLeave={() => {
                setHoverVertex(null);
                onStatus(null);
              }}
              onClick={() => onSelectSense(activeSense === v.idx ? null : v.idx)}
            >
              {isFocused && (
                <circle cx={v.x} cy={v.y} r={13} fill="none" stroke={HOMONYM_COLOR.sense} strokeWidth={2} strokeOpacity={0.5} />
              )}
              <circle
                cx={v.x}
                cy={v.y}
                r={8}
                fill={HOMONYM_COLOR.sense}
                fillOpacity={dimmed ? 0.28 : 1}
                stroke={COLOR.surface}
                strokeWidth={2}
              />
              <text
                x={lx}
                y={ly}
                textAnchor={anchor}
                fontSize={12}
                fontWeight={isFocused ? 700 : 500}
                fill={COLOR.text}
                fillOpacity={dimmed ? 0.35 : 1}
              >
                {v.label}
              </text>
            </g>
          );
        })}
      </svg>
    </VStack>
  );
});

const SORT_OPTIONS: { value: SortKey; label: string }[] = [
  { value: 'homonym', label: '동음이의어 우선' },
  { value: 'mentions', label: '언급 빈도순' },
  { value: 'pageHits', label: '등장 페이지순' },
  { value: 'alpha', label: '가나다순' },
];

const GlossaryView = memo(function GlossaryView({
  wiki,
  onOpen,
  onStatus,
  subject,
  search,
  onSearchDone,
}: ViewProps) {
  const [localQuery, setLocalQuery] = useState('');
  const [filterMode, setFilterMode] = useState<FilterMode>('all');
  const [sortKey, setSortKey] = useState<SortKey>('homonym');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [activeSense, setActiveSense] = useState<number | null>(null);

  const allEntries = useMemo(() => buildGlossaryEntries(wiki), [wiki]);
  const homonymCount = useMemo(() => allEntries.filter(e => !!e.homonym).length, [allEntries]);

  const filtered = useMemo(() => {
    const terms = expandQueryTerms(localQuery);
    let list = allEntries;
    if (subject) {
      list = list.filter(e => e.subjects.includes(subject));
    }
    if (filterMode === 'homonym') {
      list = list.filter(e => !!e.homonym);
    }

    const matchRank = (e: GlossaryEntry): number => {
      if (terms.length === 0) return 0;
      const lbl = e.label.toLowerCase();
      const homTerm = (e.homonym?.term ?? '').toLowerCase();
      const kwLow = e.keywords.map(k => k.toLowerCase());
      const defLow = e.def.toLowerCase();
      const coursesLow = e.courses.toLowerCase();
      const senseHit = e.homonym?.senses.some(s =>
        terms.some(t => s.where.toLowerCase().includes(t) || s.meaning.toLowerCase().includes(t)),
      ) ?? false;

      if (terms.some(t => lbl === t || normalizeTokens(homTerm).includes(t))) return 1;
      if (terms.some(t => lbl.includes(t) || homTerm.includes(t))) return 2;
      if (terms.some(t => kwLow.some(k => k === t || k.includes(t)))) return 3;
      if (terms.some(t => defLow.includes(t) || coursesLow.includes(t)) || senseHit) return 4;
      return 99;
    };

    const scored = terms.length
      ? list.map(e => ({ e, rank: matchRank(e) })).filter(x => x.rank < 99)
      : list.map(e => ({ e, rank: 0 }));

    scored.sort((a, b) => {
      if (a.rank !== b.rank) return a.rank - b.rank;
      if (sortKey === 'homonym') {
        const ha = a.e.homonym ? 1 : 0;
        const hb = b.e.homonym ? 1 : 0;
        if (hb !== ha) return hb - ha;
        return b.e.mentionsCount - a.e.mentionsCount;
      }
      if (sortKey === 'mentions') return b.e.mentionsCount - a.e.mentionsCount || b.e.degree - a.e.degree;
      if (sortKey === 'pageHits') return b.e.pageHitsCount - a.e.pageHitsCount || b.e.mentionsCount - a.e.mentionsCount;
      return a.e.label.localeCompare(b.e.label, 'ko');
    });
    return scored.map(x => x.e);
  }, [allEntries, subject, filterMode, localQuery, sortKey]);

  const selected = useMemo(
    () => filtered.find(e => e.id === selectedId) ?? filtered[0] ?? null,
    [filtered, selectedId],
  );

  // 선택 용어 변경 시 sense 하이라이트 초기화
  useEffect(() => {
    setActiveSense(null);
  }, [selected?.id]);

  // 사이드바 전역 검색 연동
  useEffect(() => {
    if (!search) return;
    const hit = findBest(allEntries, e => `${e.label} ${e.homonym?.term ?? ''}`, search.q);
    onSearchDone(!!hit);
    if (hit) {
      setFilterMode('all');
      setLocalQuery('');
      setSelectedId(hit.id);
    }
  }, [search, allEntries, onSearchDone]);

  // 일반 용어일 때 보여줄 위키 이웃 개념 목록
  const neighborNodes = useMemo(() => {
    if (!selected?.node) return [];
    const id = selected.node.id;
    const ids = new Set<string>();
    for (const e of wiki.edges) {
      if (e.source === id) ids.add(e.target);
      else if (e.target === id) ids.add(e.source);
    }
    return [...ids]
      .map(nid => wiki.byId.get(nid))
      .filter((n): n is WikiNode => !!n)
      .sort((a, b) => b.degree - a.degree)
      .slice(0, 15);
  }, [wiki, selected]);

  // 동음이의어일 때 같은 원리(same) 브리지 요약
  const sameRelations = useMemo(() => {
    if (!selected?.homonym) return [];
    return termRelations(wiki, selected.homonym).filter(r => r.kind === 'same');
  }, [wiki, selected]);

  return (
    <HStack height="100%" gap={0} style={{ minHeight: 0, overflow: 'hidden' }}>
      {/* 좌측: 검색 · 필터 · 정렬 · 용어 테이블 */}
      <VStack
        gap={2}
        padding={3}
        style={{
          width: 370,
          flexShrink: 0,
          height: '100%',
          minHeight: 0,
          overflow: 'hidden',
        }}
      >
        <TextInput
          label="용어사전 검색"
          isLabelHidden
          type="search"
          startIcon="search"
          placeholder="용어·과목·뜻 검색 (예: 스택, 정규화, Git)"
          value={localQuery}
          onChange={setLocalQuery}
          width="100%"
        />

        <HStack gap={1.5} vAlign="center" hAlign="between" wrap="wrap">
          <HStack gap={1} vAlign="center">
            <Button
              label={`전체 ${allEntries.length}`}
              size="sm"
              variant={filterMode === 'all' ? 'primary' : 'ghost'}
              onClick={() => setFilterMode('all')}
            />
            <Button
              label={`동음이의어 ${homonymCount}`}
              size="sm"
              variant={filterMode === 'homonym' ? 'primary' : 'ghost'}
              onClick={() => setFilterMode('homonym')}
            />
          </HStack>
          <Selector
            label="정렬"
            isLabelHidden
            size="sm"
            options={SORT_OPTIONS}
            value={sortKey}
            onChange={v => {
              if (v) setSortKey(v as SortKey);
            }}
            width={136}
          />
        </HStack>

        <StackItem size="fill" style={{ minHeight: 0, overflow: 'auto' }}>
          {filtered.length === 0 ? (
            <VStack gap={1} padding={4} vAlign="center" hAlign="center">
              <Text color="secondary">조건에 맞는 용어가 없습니다.</Text>
            </VStack>
          ) : (
            <Table
              data={filtered}
              idKey="id"
              density="compact"
              hasHover
              columns={[
                {
                  key: 'label',
                  header: '용어',
                  renderCell: row => (
                    <HStack gap={1.5} vAlign="center" wrap="wrap">
                      <Link onClick={() => setSelectedId(row.id)}>
                        <Text weight={selected?.id === row.id ? 'semibold' : undefined}>
                          {row.label}
                        </Text>
                      </Link>
                      {row.homonym && (
                        <Token
                          size="sm"
                          color="red"
                          label={`${row.homonym.senses.length}뜻`}
                        />
                      )}
                    </HStack>
                  ),
                },
                {
                  key: 'mentionsCount',
                  header: '언급',
                  align: 'end',
                  width: pixel(62),
                  renderCell: row => (
                    <Text type="supporting" color="secondary">
                      {row.mentionsCount}회
                    </Text>
                  ),
                },
                {
                  key: 'pageHitsCount',
                  header: '문서',
                  align: 'end',
                  width: pixel(54),
                  renderCell: row => (
                    <Text type="supporting" color="secondary">
                      {row.pageHitsCount}p
                    </Text>
                  ),
                },
              ]}
            />
          )}
        </StackItem>
      </VStack>

      <Divider orientation="vertical" />

      {/* 우측: 선택 용어 상세 + 동음이의어 K_n 비교 그래프 / 일반 용어 이웃 개념 */}
      <StackItem size="fill" style={{ minWidth: 0, minHeight: 0, overflow: 'auto' }}>
        {!selected ? (
          <VStack gap={2} padding={6} vAlign="center" hAlign="center" height="100%">
            <Icon icon={BookOpen} size="lg" />
            <Text color="secondary">좌측 목록에서 용어를 선택하세요.</Text>
          </VStack>
        ) : (
          <VStack gap={3} padding={4}>
            {/* 헤더 */}
            <HStack hAlign="between" vAlign="center" wrap="wrap" gap={2}>
              <HStack gap={2} vAlign="center" wrap="wrap">
                <Heading level={2}>{selected.homonym ? selected.homonym.term : selected.label}</Heading>
                {selected.homonym && (
                  <Token
                    size="sm"
                    color="red"
                    label={`동음이의어 · ${selected.homonym.senses.length}가지 뜻`}
                  />
                )}
              </HStack>
              {selected.node && (
                <Button
                  label="위키 그래프에서 보기"
                  size="sm"
                  variant="secondary"
                  onClick={() => onOpen(selected.node!.id)}
                />
              )}
            </HStack>

            {/* 요약 지표 + 과목 토큰 */}
            <HStack gap={2} vAlign="center" wrap="wrap">
              <Text type="supporting" color="secondary">
                본문 출현 {selected.mentionsCount}회 ({selected.pageHitsCount}개 페이지) · 위키 연결 {selected.degree}개
              </Text>
              {selected.subjects.map(sid => (
                <Token key={sid} size="sm" color="blue" label={wiki.subjectLabel(sid)} />
              ))}
            </HStack>

            {/* 정의 */}
            <WikiMarkdown wiki={wiki} text={selected.def} onOpen={onOpen} />

            {/* 문서 내 핵심 하위 개념 / 키워드 */}
            {selected.keywords.length > 0 && (
              <HStack gap={1} vAlign="center" wrap="wrap">
                <Text type="supporting" color="secondary">포함 개념:</Text>
                {selected.keywords.slice(0, 14).map(kw => (
                  <Token key={kw} size="sm" label={kw} />
                ))}
              </HStack>
            )}

            {selected.homonym ? (
              <>
                <Divider />
                {/* 인터랙티브 K_n 완전 그래프 */}
                <HomonymKnGraph
                  wiki={wiki}
                  term={selected.homonym}
                  activeSense={activeSense}
                  onSelectSense={setActiveSense}
                  onStatus={onStatus}
                />

                {selected.homonym.note && selected.homonym.note !== selected.def && (
                  <Text type="supporting" color="secondary">{selected.homonym.note}</Text>
                )}

                {sameRelations.length > 0 && (
                  <VStack gap={1}>
                    <Heading level={4}>같은 원리 연결 (빨간 실선)</Heading>
                    {sameRelations.map((r, i) => (
                      <Text key={i} type="supporting">
                        • {plain(selected.homonym!.senses[r.a].where)} ↔ {plain(selected.homonym!.senses[r.b].where)}
                        {r.why ? ` : ${plain(r.why)}` : ''}
                      </Text>
                    ))}
                  </VStack>
                )}

                <Divider />
                <Heading level={4}>과목별 뜻 대조표</Heading>
                <Table
                  data={selected.homonym.senses.map((s, idx) => ({ ...s, idx }))}
                  idKey="idx"
                  density="compact"
                  verticalAlign="top"
                  hasHover
                  columns={[
                    {
                      key: 'where',
                      header: '분야 / 과목',
                      width: pixel(150),
                      renderCell: s => (
                        <Link onClick={() => setActiveSense(activeSense === s.idx ? null : s.idx)}>
                          <Text weight={activeSense === s.idx ? 'semibold' : undefined}>
                            {plain(s.where)}
                          </Text>
                        </Link>
                      ),
                    },
                    {
                      key: 'meaning',
                      header: '뜻',
                      renderCell: s => <WikiMarkdown wiki={wiki} text={s.meaning} onOpen={onOpen} compact />,
                    },
                    {
                      key: 'pages',
                      header: '근거 페이지',
                      width: pixel(170),
                      renderCell: s => (
                        <VStack gap={0.5}>
                          {s.pages.map(pid => (
                            <PageLink key={pid} wiki={wiki} id={pid} onOpen={onOpen} />
                          ))}
                        </VStack>
                      ),
                    },
                  ]}
                />
              </>
            ) : (
              <>
                <Divider />
                <VStack gap={1.5}>
                  <Heading level={4}>연결된 위키 개념 ({neighborNodes.length}개)</Heading>
                  {neighborNodes.length === 0 ? (
                    <Text type="supporting" color="secondary">직접 연결된 위키 페이지가 아직 없습니다.</Text>
                  ) : (
                    <Table
                      data={neighborNodes}
                      idKey="id"
                      density="compact"
                      hasHover
                      columns={[
                        {
                          key: 'title',
                          header: '개념 / 강의',
                          renderCell: n => <PageLink wiki={wiki} id={n.id} onOpen={onOpen} />,
                        },
                        {
                          key: 'subjects',
                          header: '과목',
                          renderCell: n => n.subjects.map(wiki.subjectLabel).join(', ') || '-',
                        },
                        {
                          key: 'degree',
                          header: '연결',
                          align: 'end',
                          width: pixel(60),
                        },
                      ]}
                    />
                  )}
                </VStack>
              </>
            )}
          </VStack>
        )}
      </StackItem>
    </HStack>
  );
});

export default GlossaryView;
