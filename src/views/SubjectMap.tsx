import {memo, useEffect, useMemo, useRef, useState} from 'react';
import * as d3 from 'd3';
import {Heading} from '@astryxdesign/core/Heading';
import {Link} from '@astryxdesign/core/Link';
import {Table} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {HStack} from '@astryxdesign/core/HStack';
import {VStack} from '@astryxdesign/core/VStack';
import {COLOR, type Bridge, type Subject, type Wiki} from '../lib/data';
import {useSizeRef, useZoom} from '../lib/useZoom';
import {findBest, type ViewProps} from './types';
import {BridgeTable, PageLink} from './panels';

type S = Subject & {x: number; y: number; ang: number; r: number};
export type SLink = {source: string; target: string; key: string; concepts: string[]; crossLinks: number; weight: number};
type SubjectLinksResult = {links: SLink[]; bridgeByPair: Map<string, Bridge[]>; adj: Map<string, Set<string>>};

const pairKey = (a: string, b: string) => [a, b].sort().join('|');
const subjectColor = (s: Subject) => (s.semester[0] === '1' ? COLOR.c1 : COLOR.c2);
const subjectLinksCache = new WeakMap<Wiki, SubjectLinksResult>();

/** 과목 쌍별 연결과, 용어사전 "과목을 넘나드는 같은 원리" 표의 줄을 과목 쌍으로 묶은 것 */
export function useSubjectLinks(wiki: Wiki): SubjectLinksResult {
  return useMemo(() => {
    const cached = subjectLinksCache.get(wiki);
    if (cached) return cached;

    const bridgeByPair = new Map<string, Bridge[]>();
    wiki.bridges.forEach(b => {
      const A = new Set(b.fromPages.flatMap(p => wiki.byId.get(p)!.subjects));
      const B = new Set(b.toPages.flatMap(p => wiki.byId.get(p)!.subjects));
      A.forEach(a => B.forEach(c => {
        if (a === c) return;
        const k = pairKey(a, c), list = bridgeByPair.get(k) ?? [];
        if (!list.includes(b)) list.push(b);
        bridgeByPair.set(k, list);
      }));
    });
    const links: SLink[] = wiki.subjectLinks.map(l => ({...l, key: pairKey(l.source, l.target), weight: l.concepts.length + l.crossLinks}));
    const existingKeys = new Set(links.map(l => l.key));
    bridgeByPair.forEach((_, k) => {
      if (!existingKeys.has(k)) {
        const [a, b] = k.split('|');
        links.push({source: a, target: b, key: k, concepts: [], crossLinks: 0, weight: 1});
      }
    });
    links.sort((a, b) => a.weight - b.weight);
    const adj = new Map<string, Set<string>>();
    links.forEach(l => {
      if (!adj.has(l.source)) adj.set(l.source, new Set());
      if (!adj.has(l.target)) adj.set(l.target, new Set());
      adj.get(l.source)!.add(l.target);
      adj.get(l.target)!.add(l.source);
    });
    const result = {links, bridgeByPair, adj};
    subjectLinksCache.set(wiki, result);
    return result;
  }, [wiki]);
}

export function PairDetail({wiki, l, bridges, onOpen}: {wiki: Wiki; l: SLink; bridges: Bridge[]; onOpen: (id: string) => void}) {
  return (
    <VStack gap={2}>
      <Heading level={3}>{wiki.subjectLabel(l.source)} ↔ {wiki.subjectLabel(l.target)}</Heading>
      <Text>함께 다루는 개념 <Text weight="bold">{l.concepts.length}</Text>개 · 두 과목 페이지 사이 링크 <Text weight="bold">{l.crossLinks}</Text>개</Text>
      {l.concepts.length > 0 && (
        <VStack gap={1}>
          <Heading level={4}>함께 다루는 개념</Heading>
          <HStack gap={2} wrap="wrap">{l.concepts.map(c => <PageLink key={c} wiki={wiki} id={c} onOpen={onOpen} />)}</HStack>
        </VStack>
      )}
      {bridges.length > 0 && (
        <VStack gap={1}>
          <Heading level={4}>용어사전의 원리 연결</Heading>
          <BridgeTable wiki={wiki} rows={bridges} onOpen={onOpen} />
        </VStack>
      )}
    </VStack>
  );
}

export function PairTable({wiki, rows, onPick}: {wiki: Wiki; rows: SLink[]; onPick: (l: SLink) => void}) {
  return (
    <Table data={rows} idKey="key" density="compact" hasHover
      columns={[
        {key: 'pair', header: '과목 쌍', renderCell: l => <Link onClick={() => onPick(l)}>{wiki.subjectLabel(l.source)} ↔ {wiki.subjectLabel(l.target)}</Link>},
        {key: 'concepts', header: '공유 개념', align: 'end', renderCell: l => l.concepts.length},
        {key: 'crossLinks', header: '교차 링크', align: 'end'},
      ]} />
  );
}

const SubjectMap = memo(function SubjectMap({wiki, onOpen, onDetail, onStatus, subject, search, onSearchDone}: ViewProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const gRef = useRef<SVGGElement>(null);
  const zoom = useZoom(svgRef, gRef);
  const [hover, setHover] = useState<{link?: SLink; subj?: string} | null>(null);
  // 검색으로 고른 것: 과목 하나, 또는 개념 하나를 다루는 과목들
  const [picked, setPicked] = useState<{subj?: string; subjects?: Set<string>} | null>(null);
  const {links, bridgeByPair, adj} = useSubjectLinks(wiki);

  const R = 300; // 원 반지름 (화면 맞춤으로 크기를 조절한다)
  const subs: S[] = useMemo(() => wiki.subjects.map((s, i, a) => {
    const ang = -Math.PI / 2 + (i / a.length) * 2 * Math.PI;
    return {...s, ang, x: R * Math.cos(ang), y: R * Math.sin(ang), r: 6 + Math.sqrt(s.pages) * 1.6};
  }), [wiki]);
  const sMap = useMemo(() => new Map(subs.map(s => [s.id, s])), [subs]);
  const width = useMemo(() => d3.scaleSqrt().domain([1, d3.max(links, l => l.weight)!]).range([1, 12]), [links]);
  const fitPts = useMemo(() => subs.flatMap(s => [{x: s.x - 150, y: s.y}, {x: s.x + 150, y: s.y + 30}]), [subs]);

  const sizeRef = useSizeRef(svgRef, (w, h) => {
    zoom.fit(fitPts, w, h, 20);
  });
  useEffect(() => {
    const {w, h} = sizeRef.current;
    if (w) zoom.fit(fitPts, w, h, 20);
  }, [fitPts, zoom, sizeRef]);

  const arc = (l: SLink) => {
    const a = sMap.get(l.source)!, b = sMap.get(l.target)!;
    return `M${a.x},${a.y} Q${(a.x + b.x) * 0.15},${(a.y + b.y) * 0.15} ${b.x},${b.y}`;
  };
  const group = !hover && picked?.subjects; // 개념 검색: 그 개념을 다루는 과목들끼리의 선만 밝힌다
  const focusSubj = hover?.subj ?? (hover?.link ? undefined : picked?.subj ?? (subject || undefined));
  const linkOn = (l: SLink) => (hover?.link ? l === hover.link
    : group ? group.has(l.source) && group.has(l.target)
    : focusSubj ? l.source === focusSubj || l.target === focusSubj : false);
  const anyFocus = !!hover?.link || !!focusSubj || !!group;
  const focusAdj = focusSubj ? adj.get(focusSubj) : undefined;
  const subjOn = (s: S) => !anyFocus || (hover?.link ? s.id === hover.link.source || s.id === hover.link.target
    : group ? group.has(s.id)
    : s.id === focusSubj || !!focusAdj?.has(s.id));

  const pick = (l: SLink) => onDetail(<PairDetail wiki={wiki} l={l} bridges={bridgeByPair.get(l.key) ?? []} onOpen={onOpen} />);
  const showSubject = (s: S) => {
    const mine = links.filter(l => l.source === s.id || l.target === s.id).sort((a, b) => b.weight - a.weight);
    onDetail(
      <VStack gap={2}>
        <Heading level={3}>{s.label} ({s.semester})</Heading>
        <Text>연결된 과목 {mine.length}개. 과목 쌍을 누르면 자세히 봅니다.</Text>
        <PairTable wiki={wiki} rows={mine} onPick={pick} />
      </VStack>,
    );
  };

  // 검색: 과목 이름이면 그 과목을, 개념 이름이면 그 개념을 다루는 과목들을 골라 그 영역을 확대한다
  useEffect(() => {
    if (!search) return;
    const {w, h} = sizeRef.current;
    const sHit = findBest(subs, x => x.label, search.q);
    if (sHit) {
      setPicked({subj: sHit.id});
      const mine = links.filter(l => l.source === sHit.id || l.target === sHit.id);
      const pts = [sHit, ...mine.map(l => sMap.get(l.source === sHit.id ? l.target : l.source)!)];
      zoom.fit(pts, w, h, 90, 700, 1.6);
      showSubject(sHit);
      onSearchDone(true);
      return;
    }
    const cHit = findBest(wiki.nodes.filter(n => n.kind === 'concepts' && n.subjects.length), n => n.title, search.q);
    if (cHit) {
      const set = new Set(cHit.subjects);
      setPicked({subjects: set});
      zoom.fit(subs.filter(x => set.has(x.id)), w, h, 120, 700, 1.6);
      onDetail(
        <VStack gap={2}>
          <Heading level={3}>{cHit.title}</Heading>
          <Text>이 개념을 다루는 과목 {set.size}개: {[...set].map(wiki.subjectLabel).join(', ')}</Text>
          <PageLink wiki={wiki} id={cHit.id} onOpen={onOpen} />
        </VStack>,
      );
      onSearchDone(true);
      return;
    }
    onSearchDone(false);
  }, [search]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <svg ref={svgRef} width="100%" height="100%" role="img" aria-label="과목 간 연결 지도"
      style={{display: 'block', touchAction: 'none', userSelect: 'none', overscrollBehavior: 'contain', transform: 'translateZ(0)'}}
      onClick={e => { if (!e.defaultPrevented && e.target === svgRef.current) setPicked(null); }}>
      <g ref={gRef}>
        {links.map(l => {
          const bridge = bridgeByPair.has(l.key), on = linkOn(l);
          return (
            <path key={l.key} d={arc(l)} fill="none"
              stroke={bridge ? COLOR.c3 : COLOR.edgeStrong} strokeWidth={width(l.weight)} strokeLinecap="round"
              strokeOpacity={anyFocus ? (on ? 0.95 : 0.08) : bridge ? 0.7 : 0.35}
              style={{cursor: 'pointer'}}
              onMouseEnter={() => { if (zoom.isZooming.current) return; setHover({link: l}); onStatus(`${wiki.subjectLabel(l.source)} ↔ ${wiki.subjectLabel(l.target)} · 공유 개념 ${l.concepts.length} · 교차 링크 ${l.crossLinks}${bridge ? ' · 용어사전 원리 연결 있음' : ''}`); }}
              onMouseLeave={() => { setHover(null); onStatus(null); }}
              onClick={e => { e.stopPropagation(); pick(l); }} />
          );
        })}
        {subs.map(s => {
          const c = Math.cos(s.ang), sn = Math.sin(s.ang);
          const isHovered = hover?.subj === s.id;
          const alpha = subjOn(s) ? 1 : 0.22;
          return (
            <g key={s.id} transform={`translate(${s.x},${s.y})`}
              style={{cursor: 'pointer'}}
              onMouseEnter={() => { if (zoom.isZooming.current) return; setHover({subj: s.id}); onStatus(`${s.label} (${s.semester}) · 위키 페이지 ${s.pages}개`); }}
              onMouseLeave={() => { setHover(null); onStatus(null); }}
              onClick={e => { e.stopPropagation(); showSubject(s); }}>
              <circle r={s.r * (isHovered ? 1.25 : 1)} fillOpacity={alpha} strokeOpacity={alpha} style={{fill: subjectColor(s), stroke: COLOR.surface, strokeWidth: 2}} />
              <text fontSize={12} x={c * (s.r + 8)} y={sn * (s.r + 10) + 4}
                textAnchor={c > 0.2 ? 'start' : c < -0.2 ? 'end' : 'middle'}
                fillOpacity={alpha} strokeOpacity={alpha}
                style={{fill: COLOR.text, paintOrder: 'stroke', stroke: COLOR.surface, strokeWidth: 3, pointerEvents: 'none'}}>
                {s.label} ({s.semester})
              </text>
            </g>
          );
        })}
      </g>
    </svg>
  );
});

export default SubjectMap;
