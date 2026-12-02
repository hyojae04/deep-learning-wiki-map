import { memo, useEffect, useMemo, useRef, useState } from 'react';
import * as d3 from 'd3';
import { CATEGORY_PALETTE, COLOR, YEAR_COLOR, type Wiki, type WikiNode } from '../lib/data';
import { useSizeRef, useZoom } from '../lib/useZoom';
import type { RagHit } from './AskBar';
import { findBest, type ViewProps } from './types';

export type WikiLayoutMode = 'embedding' | 'subject';

export type WikiGraphFilters = {
  showConcepts: boolean;
  showCourses: boolean;
  showYear1: boolean;
  showYear2: boolean;
  showBoth: boolean;
  showClusters: boolean;
  onlyHomonyms: boolean;
  selectedSubjects: string[];
};

export const DEFAULT_WIKI_FILTERS: WikiGraphFilters = {
  showConcepts: true,
  showCourses: true,
  showYear1: true,
  showYear2: true,
  showBoth: true,
  showClusters: true,
  onlyHomonyms: false,
  selectedSubjects: [],
};

type N = WikiNode & d3.SimulationNodeDatum;
type E = { source: N; target: N; score?: number };
type Cluster = { id: string; label: string; hull: [number, number][] | null; pts: [number, number][]; cx: number; top: number };
type WikiLayout = { nodes: N[]; edges: E[]; nbr: Map<string, Set<string>>; top: Set<string>; clusters: Cluster[] };

const radius = (d: WikiNode) => (d.kind === 'concepts' ? 4 : 2.5) + Math.sqrt(d.degree) * 1.4;

const subjectLayoutCache = new WeakMap<Wiki, WikiLayout>();
const embeddingLayoutCache = new WeakMap<Wiki, WikiLayout>();

function computeSubjectLayout(wiki: Wiki): WikiLayout {
  const cached = subjectLayoutCache.get(wiki);
  if (cached) return cached;

  const R = 520;
  const anchor = new Map(wiki.subjects.map((s, i, a) => {
    const ang = -Math.PI / 2 + (i / a.length) * 2 * Math.PI;
    return [s.id, { x: R * Math.cos(ang), y: R * Math.sin(ang) }];
  }));
  const target = (d: WikiNode) => {
    const ps = d.subjects.map(s => anchor.get(s)).filter(Boolean) as { x: number; y: number }[];
    return ps.length ? { x: d3.mean(ps, p => p.x)!, y: d3.mean(ps, p => p.y)! } : { x: 0, y: 0 };
  };
  const nodes: N[] = wiki.nodes.map(d => ({ ...d, ...target(d) }));
  const goal = new Map(nodes.map(n => [n.id, target(n)]));
  const links = wiki.edges.map(e => ({ ...e }));
  d3.forceSimulation(nodes)
    .force('link', d3.forceLink(links).id(d => (d as N).id).distance(30).strength(0.04))
    .force('charge', d3.forceManyBody().strength(-26).distanceMax(160))
    .force('collide', d3.forceCollide<N>(d => radius(d) + 2))
    .force('x', d3.forceX<N>(d => goal.get(d.id)!.x).strength(0.22))
    .force('y', d3.forceY<N>(d => goal.get(d.id)!.y).strength(0.22))
    .stop().tick(300);

  const edges = links as unknown as E[];
  const nbr = new Map(nodes.map(n => [n.id, new Set<string>()]));
  edges.forEach(e => { nbr.get(e.source.id)!.add(e.target.id); nbr.get(e.target.id)!.add(e.source.id); });
  const top = new Set(nodes.filter(n => n.kind === 'concepts').sort((a, b) => b.degree - a.degree).slice(0, 25).map(n => n.id));
  const clusters: Cluster[] = wiki.subjects.map(s => {
    const pts = nodes.filter(n => n.subjects.length === 1 && n.subjects[0] === s.id).map(n => [n.x!, n.y!] as [number, number]);
    const hull = pts.length >= 3 ? d3.polygonHull(pts) : null;
    const cx = d3.mean(pts, p => p[0]) ?? anchor.get(s.id)!.x;
    const topY = d3.min(pts, p => p[1]) ?? anchor.get(s.id)!.y;
    return { id: s.id, label: s.label, hull, pts, cx, top: topY };
  });

  const result = { nodes, edges, nbr, top, clusters };
  subjectLayoutCache.set(wiki, result);
  return result;
}

/** 실제 1,024차원 nlpai-lab/KURE-v1 임베딩의 2D 코사인 t-SNE 좌표로 배치한다 */
function computeEmbeddingLayout(wiki: Wiki): WikiLayout {
  const cached = embeddingLayoutCache.get(wiki);
  if (cached) return cached;

  const hasEmb = wiki.nodes.some(n => Array.isArray(n.embPos));
  if (!hasEmb) return computeSubjectLayout(wiki);

  const nodes: N[] = wiki.nodes
    .filter(d => Array.isArray(d.embPos))
    .map(d => ({
      ...d,
      x: d.embPos![0],
      y: d.embPos![1],
    }));
  const byId = new Map(nodes.map(n => [n.id, n]));

  d3.forceSimulation(nodes)
    .force('x', d3.forceX<N>(d => d.embPos?.[0] ?? 0).strength(0.85))
    .force('y', d3.forceY<N>(d => d.embPos?.[1] ?? 0).strength(0.85))
    .force('collide', d3.forceCollide<N>(d => radius(d) + 2.5).iterations(2))
    .stop().tick(24);

  const rawEdges = wiki.embEdges?.length ? wiki.embEdges : wiki.edges;
  const edges: E[] = [];
  for (const e of rawEdges) {
    const s = byId.get(e.source);
    const t = byId.get(e.target);
    if (s && t) edges.push({ source: s, target: t, score: 'score' in e && typeof e.score === 'number' ? e.score : undefined });
  }

  const nbr = new Map(nodes.map(n => [n.id, new Set<string>()]));
  edges.forEach(e => { nbr.get(e.source.id)!.add(e.target.id); nbr.get(e.target.id)!.add(e.source.id); });
  const top = new Set(nodes.filter(n => n.kind === 'concepts').sort((a, b) => b.degree - a.degree).slice(0, 28).map(n => n.id));
  const clusters: Cluster[] = wiki.subjects.map(s => {
    const pts = nodes.filter(n => n.subjects.length === 1 && n.subjects[0] === s.id).map(n => [n.x!, n.y!] as [number, number]);
    const hull = pts.length >= 3 ? d3.polygonHull(pts) : null;
    const cx = d3.mean(pts, p => p[0]) ?? 0;
    const topY = d3.min(pts, p => p[1]) ?? 0;
    return { id: s.id, label: s.label, hull, pts, cx, top: topY };
  }).filter(c => c.pts.length > 0);

  const result = { nodes, edges, nbr, top, clusters };
  embeddingLayoutCache.set(wiki, result);
  return result;
}

const WikiGraph = memo(function WikiGraph({
  wiki,
  onOpen,
  onStatus,
  subject,
  focusId,
  onClearFocus,
  search,
  onSearchDone,
  layoutMode = 'embedding',
  filters = DEFAULT_WIKI_FILTERS,
  ragHits = [],
}: ViewProps & { layoutMode?: WikiLayoutMode; filters?: WikiGraphFilters; ragHits?: RagHit[]; onClearFocus?: () => void }) {
  const svgRef = useRef<SVGSVGElement>(null);
  const gRef = useRef<SVGGElement>(null);
  const zoom = useZoom(svgRef, gRef);
  const [hover, setHover] = useState<string | null>(null);

  const { nodes, edges, nbr, top, clusters } = useMemo(
    () => (layoutMode === 'embedding' ? computeEmbeddingLayout(wiki) : computeSubjectLayout(wiki)),
    [wiki, layoutMode],
  );

  const fittedForRef = useRef<N[] | null>(null);
  const sizeRef = useSizeRef(svgRef, (w, h) => {
    if (fittedForRef.current !== nodes) {
      if (zoom.fit(nodes as { x: number; y: number }[], w, h)) {
        fittedForRef.current = nodes;
      }
    }
  });
  useEffect(() => {
    const { w, h } = sizeRef.current;
    if (w && h && fittedForRef.current !== nodes) {
      if (zoom.fit(nodes as { x: number; y: number }[], w, h)) {
        fittedForRef.current = nodes;
      }
    }
  }, [nodes, zoom, sizeRef]);
  useEffect(() => {
    if (!focusId) return;
    const { w, h } = sizeRef.current;
    const d = nodes.find(n => n.id === focusId);
    if (d && w && h) zoom.to(d.x!, d.y!, 1.8, w, h);
  }, [focusId, nodes, zoom, sizeRef]);

  // 검색: 페이지 제목에서 찾아 그 노드를 고르고(본문 열기) 확대한다. 없으면 과목 이름으로 찾아 그 군집을 확대한다.
  useEffect(() => {
    if (!search) return;
    const { w, h } = sizeRef.current;
    const hit = findBest(nodes, n => n.title, search.q);
    if (hit) { onOpen(hit.id); zoom.to(hit.x!, hit.y!, 1.8, w, h); onSearchDone(true); return; }
    const c = findBest(clusters, c => c.label, search.q);
    if (c && c.pts.length) { zoom.fit(c.pts.map(([x, y]) => ({ x, y })), w, h, 60, 700, 2.5); onSearchDone(true); return; }
    onSearchDone(false);
  }, [search]); // eslint-disable-line react-hooks/exhaustive-deps

  const selectedSubjectSet = useMemo(
    () => (filters.selectedSubjects.length ? new Set(filters.selectedSubjects) : null),
    [filters.selectedSubjects],
  );

  // 각 노드가 어떤 동음이의어에 속하는지 매핑
  const homonymTermsByNode = useMemo(() => {
    const map = new Map<string, string[]>();
    const addTerm = (pid: string, label: string) => {
      const list = map.get(pid);
      if (!list) map.set(pid, [label]);
      else if (!list.includes(label)) list.push(label);
    };

    for (const h of wiki.homonyms) {
      const shortTerm = h.term.replace(/\s*\(.*\)/, '').trim();
      const tokens = new Set(h.term.split(/[()/·,]/).map(s => s.trim().toLowerCase()).filter(Boolean));
      for (const s of h.senses) {
        for (const pid of s.pages) addTerm(pid, shortTerm);
      }
      for (const n of wiki.nodes) {
        const idLow = n.id.trim().toLowerCase();
        const titleLow = n.title.replace(/\s*\(.*\)/, '').trim().toLowerCase();
        if (tokens.has(idLow) || tokens.has(titleLow)) addTerm(n.id, shortTerm);
      }
    }
    return map;
  }, [wiki]);

  const ragHitMap = useMemo(
    () => new Map(ragHits.map(h => [h.page, h])),
    [ragHits],
  );
  const hasRagHits = ragHitMap.size > 0;

  // RAG 검색 근거가 들어오면 해당 노드들이 한눈에 보이도록 자동으로 시점을 맞춘다
  useEffect(() => {
    if (!ragHits.length) return;
    const { w, h } = sizeRef.current;
    if (!w || !h) return;
    const hitNodes = ragHits
      .map(hit => nodes.find(n => n.id === hit.page))
      .filter((n): n is N => Boolean(n && n.x !== undefined && n.y !== undefined));
    if (hitNodes.length === 1) {
      zoom.to(hitNodes[0].x!, hitNodes[0].y!, 1.8, w, h);
    } else if (hitNodes.length > 1) {
      zoom.fit(hitNodes as { x: number; y: number }[], w, h, 90, 500, 2.2);
    }
  }, [ragHits, nodes, zoom, sizeRef]);

  const hasYears = useMemo(
    () => nodes.some(n => n.year === '1' || n.year === '2'),
    [nodes],
  );
  const subjectColorMap = useMemo(() => {
    const m = new Map<string, string>();
    wiki.subjects.forEach((s, idx) => {
      m.set(s.id, CATEGORY_PALETTE[idx % CATEGORY_PALETTE.length]);
    });
    return m;
  }, [wiki.subjects]);

  const visibleNodes = useMemo(() => {
    const filtered = nodes.filter(d => {
      if (ragHitMap.has(d.id)) return true;
      const kindOk = d.kind === 'concepts' ? filters.showConcepts : filters.showCourses;
      if (!kindOk) return false;
      if (hasYears) {
        if (d.year === '1' && !filters.showYear1) return false;
        if (d.year === '2' && !filters.showYear2) return false;
        if (d.year !== '1' && d.year !== '2' && !filters.showBoth) return false;
      }
      if (filters.onlyHomonyms && !homonymTermsByNode.has(d.id)) return false;
      if (selectedSubjectSet && !d.subjects.some(s => selectedSubjectSet.has(s))) return false;
      return true;
    });
    if (!hasRagHits) return filtered;
    // RAG hit 노드를 맨 위에 그려 노란색 포커스와 라벨이 가려지지 않게 한다
    return filtered.sort((a, b) => Number(ragHitMap.has(a.id)) - Number(ragHitMap.has(b.id)));
  }, [nodes, filters, hasYears, selectedSubjectSet, homonymTermsByNode, ragHitMap, hasRagHits]);

  const visibleClusters = useMemo(
    () => (selectedSubjectSet ? clusters.filter(c => selectedSubjectSet.has(c.id)) : clusters),
    [clusters, selectedSubjectSet],
  );

  const visibleIdSet = useMemo(() => new Set(visibleNodes.map(n => n.id)), [visibleNodes]);
  const visibleEdges = useMemo(
    () => edges.filter(e => visibleIdSet.has(e.source.id) && visibleIdSet.has(e.target.id)),
    [edges, visibleIdSet],
  );

  const active = hover ?? focusId;
  const activeNbr = active ? nbr.get(active) : undefined;
  const activeSubjects = active ? wiki.byId.get(active)?.subjects : undefined;
  const isOn = (id: string) => !active || id === active || !!activeNbr?.has(id);
  const inSubject = (d: WikiNode) => !subject || d.subjects.includes(subject);
  const lit = (d: WikiNode) => (active ? isOn(d.id) : hasRagHits ? ragHitMap.has(d.id) : inSubject(d));
  const edgeOn = (e: E) => !!active && (e.source.id === active || e.target.id === active);
  const edgeRagBoth = (e: E) => hasRagHits && ragHitMap.has(e.source.id) && ragHitMap.has(e.target.id);
  const edgeRagAny = (e: E) => hasRagHits && (ragHitMap.has(e.source.id) || ragHitMap.has(e.target.id));

  return (
    <svg ref={svgRef} width="100%" height="100%" role="img"
      aria-label={layoutMode === 'embedding' ? '실제 임베딩 공간 그래프' : '위키 전체 과목 군집 그래프'}
      style={{ display: 'block', touchAction: 'none', userSelect: 'none', overscrollBehavior: 'contain', transform: 'translateZ(0)' }}
      onClick={e => {
        if (e.defaultPrevented) return;
        if (e.target === svgRef.current) { setHover(null); onStatus(null); onClearFocus?.(); }
      }}>
      <g ref={gRef}>
        {filters.showClusters && visibleClusters.length > 0 && (
          <g style={{ pointerEvents: 'none' }}>
            {visibleClusters.map(c => {
              const on = subject ? c.id === subject : !active || !!activeSubjects?.includes(c.id);
              const hullOp = on ? (layoutMode === 'embedding' ? 0.28 : 0.55) : 0.1;
              return (
                <g key={c.id}>
                  {c.hull ? (
                    <path d={`M${c.hull.join('L')}Z`}
                      style={{ fill: 'var(--color-background-muted)', stroke: 'var(--color-background-muted)', strokeWidth: 44, strokeLinejoin: 'round', fillOpacity: hullOp, strokeOpacity: hullOp }} />
                  ) : c.pts.map((p, j) => (
                    <circle key={j} cx={p[0]} cy={p[1]} r={24} style={{ fill: 'var(--color-background-muted)', fillOpacity: hullOp }} />
                  ))}
                  <text x={c.cx} y={c.top - 30} textAnchor="middle" fontSize={15} fontWeight={700}
                    style={{ fill: COLOR.textMuted, fillOpacity: on ? 1 : 0.25, paintOrder: 'stroke', stroke: COLOR.surface, strokeOpacity: on ? 1 : 0.25, strokeWidth: 4 }}>
                    {c.label}
                  </text>
                </g>
              );
            })}
          </g>
        )}
        <g style={{ pointerEvents: 'none' }}>
          {visibleEdges.map((e, i) => {
            const bothRag = edgeRagBoth(e);
            const anyRag = edgeRagAny(e);
            return (
              <line key={i} x1={e.source.x} y1={e.source.y} x2={e.target.x} y2={e.target.y}
                stroke={bothRag ? COLOR.ragHit : COLOR.edge}
                strokeWidth={bothRag ? 2 : 1}
                strokeOpacity={
                  active
                    ? (edgeOn(e) ? 0 : 0.12)
                    : hasRagHits
                      ? (bothRag ? 0.85 : anyRag ? 0.24 : 0.07)
                      : (layoutMode === 'embedding' ? 0.35 : 0.55)
                } />
            );
          })}
        </g>
        <g style={{ pointerEvents: 'none' }}>
          {active && visibleEdges.filter(edgeOn).map((e, i) => (
            <line key={i} x1={e.source.x} y1={e.source.y} x2={e.target.x} y2={e.target.y}
              stroke={COLOR.edgeStrong} strokeWidth={1.6} strokeDasharray="6 4" />
          ))}
        </g>
        <g>
          {visibleNodes.map(d => {
            const isPdf = d.source === 'pdf';
            const homTerms = homonymTermsByNode.get(d.id);
            const ragHit = ragHitMap.get(d.id);
            const catColor = d.subjects.length ? (subjectColorMap.get(d.subjects[0]) ?? COLOR.c1) : COLOR.neutral;
            const color = isPdf ? COLOR.pdf : (hasYears ? (YEAR_COLOR[d.year] ?? COLOR.neutral) : catColor);
            const on = lit(d);
            const alpha = on ? 1 : hasRagHits ? 0.16 : 0.22;
            const isActive = d.id === active;
            const baseR = isPdf ? radius(d) + 2 : radius(d);
            const r = baseR * (isActive ? 1.45 : ragHit ? (ragHit.rank === 1 ? 1.45 : 1.25) : 1);
            const showLabel = Boolean(ragHit) || filters.onlyHomonyms || isPdf || top.has(d.id) || (!!active && isOn(d.id));
            const shortTitle = d.title.length > 18 ? d.title.slice(0, 17) + '…' : d.title;
            const displayLabel = ragHit
              ? `#${ragHit.rank} ${shortTitle} (${ragHit.score.toFixed(2)})`
              : filters.onlyHomonyms && homTerms?.length
                ? `${shortTitle} [${homTerms.slice(0, 2).join('·')}]`
                : shortTitle;
            return (
              <g key={d.id} transform={`translate(${d.x},${d.y})`}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => {
                  if (zoom.isZooming.current) return;
                  setHover(d.id);
                  const modeHint = layoutMode === 'embedding' ? `임베딩 이웃 ${nbr.get(d.id)?.size ?? 0}개` : `링크 ${d.degree}개`;
                  const ragTag = ragHit ? `[RAG 근거 #${ragHit.rank} · 유사도 ${ragHit.score.toFixed(2)}] ` : '';
                  const pdfTag = isPdf ? `[PDF 자료요약${d.summaryFile ? ` · ${d.summaryFile}` : ''}] ` : '';
                  const homTag = homTerms?.length ? `[동음이의어: ${homTerms.join(', ')}] ` : '';
                  onStatus(`${ragTag}${homTag}${pdfTag}${d.title} · ${d.subjects.map(wiki.subjectLabel).join(', ') || '과목 없음'} · ${modeHint}`);
                }}
                onMouseLeave={() => { setHover(null); onStatus(null); }}
                onClick={e => { e.stopPropagation(); setHover(null); onOpen(d.id); }}>
                {ragHit && (
                  <>
                    <circle r={r + 8} fill={COLOR.ragHit} fillOpacity={0.28 * alpha} style={{ pointerEvents: 'none' }} />
                    <circle r={r + 3.5} fill="none" stroke={COLOR.ragHit}
                      strokeWidth={ragHit.rank === 1 ? 3 : 2.4} strokeOpacity={0.95 * alpha}
                      style={{ pointerEvents: 'none' }} />
                  </>
                )}
                <circle r={r}
                  fillOpacity={alpha}
                  strokeOpacity={alpha}
                  style={{
                    fill: ragHit ? COLOR.ragHit : (d.kind === 'courses' && !isPdf ? COLOR.surface : color),
                    stroke: ragHit ? COLOR.text : isPdf ? COLOR.text : (d.kind === 'courses' ? color : COLOR.surface),
                    strokeWidth: isActive ? 2.8 : ragHit ? 2.2 : isPdf ? 2.2 : d.kind === 'courses' ? 2 : 1.5,
                  }} />
                {showLabel && (
                  <text x={r + (ragHit ? 6 : 3)} y={4} fontSize={ragHit ? 12 : 11}
                    fontWeight={ragHit ? 700 : 400}
                    fillOpacity={alpha}
                    strokeOpacity={alpha}
                    style={{
                      fill: COLOR.text,
                      paintOrder: 'stroke',
                      stroke: COLOR.surface,
                      strokeWidth: ragHit ? 3.5 : 3,
                      pointerEvents: 'none',
                    }}>
                    {displayLabel}
                  </text>
                )}
              </g>
            );
          })}
        </g>
      </g>
    </svg>
  );
});

export default WikiGraph;
