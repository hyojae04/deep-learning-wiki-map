import {memo, useEffect, useMemo, useRef, useState} from 'react';
import * as d3 from 'd3';
import {COLOR, plain, type Homonym, type Sense, type Wiki} from '../lib/data';
import {termRelations, type Relation} from '../lib/relations';
import {useSizeRef, useZoom} from '../lib/useZoom';
import {findBest, type ViewProps} from './types';
import {TermDetail} from './panels';

type SenseVertex = {id: string; idx: number; label: string; sense: Sense; x: number; y: number; ang: number};
type PolyRel = Relation & {aV: SenseVertex; bV: SenseVertex};
type HomonymPolygon = {
  id: string;
  label: string;
  term: Homonym;
  cx: number;
  cy: number;
  r: number;
  vertices: SenseVertex[];
  rels: PolyRel[];
};

export const HOMONYM_COLOR = {sense: COLOR.c2};
// 뜻 사이 관계선: 같은 원리 = 빨강 실선, 이름만 같음 = 초록 점선
export const REL_COLOR = {same: 'var(--color-data-categorical-red)', name: COLOR.c3};
const SENSE_R = 7;

const layoutCache = new WeakMap<Wiki, HomonymPolygon[]>();

/**
 * 동음이의어 n각형 완전 그래프의 유기적 무작위 배치:
 * - 각 n각형 중심을 무작위 분산 + 충돌 해제(forceCollide)로 자연스럽게 배치한다(격자 대신 겹침 없는 산점 배치).
 * - 뜻의 개수 n에 따라 정n각형 꼭짓점을 만들고, 모든 꼭짓점 쌍을 빨간 실선(같은 원리) / 초록 점선(이름만 같음)으로 연결한다.
 */
function computeHomonymPolygons(wiki: Wiki): HomonymPolygon[] {
  const cached = layoutCache.get(wiki);
  if (cached) return cached;

  const list = wiki.homonyms;
  const rng = d3.randomLcg(20261201);
  type CenterNode = d3.SimulationNodeDatum & {idx: number; polyR: number; boxR: number};
  const centers: CenterNode[] = list.map((t, idx) => {
    const n = t.senses.length;
    const polyR = n <= 2 ? 62 : 66 + Math.min(n - 3, 4) * 7;
    const angle = rng() * Math.PI * 2;
    const dist = 120 + rng() * 480;
    return {
      idx,
      polyR,
      boxR: polyR + 78,
      x: Math.cos(angle) * dist * 1.25,
      y: Math.sin(angle) * dist * 0.9,
    };
  });

  d3.forceSimulation(centers)
    .force('x', d3.forceX(0).strength(0.04))
    .force('y', d3.forceY(0).strength(0.05))
    .force('collide', d3.forceCollide<CenterNode>(d => d.boxR).iterations(4))
    .stop().tick(140);

  const polys: HomonymPolygon[] = list.map((t, ti) => {
    const c = centers[ti];
    const cx = c.x ?? 0;
    const cy = c.y ?? 0;
    const n = t.senses.length;
    const polyR = c.polyR;
    // n각형마다 약간씩 다른 시작 각도로 자연스럽게 회전
    const baseAngle = n === 2 ? (rng() - 0.5) * 0.45 : -Math.PI / 2 + (rng() - 0.5) * 0.35;

    const vertices: SenseVertex[] = t.senses.map((s, si) => {
      const ang = n === 2 ? baseAngle + (si === 0 ? Math.PI : 0) : baseAngle + (si / n) * 2 * Math.PI;
      return {
        id: `S:${ti}:${si}`,
        idx: si,
        label: plain(s.where),
        sense: s,
        x: cx + polyR * Math.cos(ang),
        y: cy + polyR * Math.sin(ang),
        ang,
      };
    });

    // termRelations의 'same'(같은 원리) 쌍을 Union-Find로 묶어 추이적 관계(A=B, A=C → B=C)도 모두 빨간 실선으로 연결
    const sameMap = new Map<string, Relation>();
    const group = vertices.map((_, i) => i);
    const find = (x: number): number => (group[x] === x ? x : (group[x] = find(group[x])));
    const groupWhy = new Map<number, string>();
    for (const r of termRelations(wiki, t)) {
      if (r.kind === 'same') {
        const key = r.a < r.b ? `${r.a}-${r.b}` : `${r.b}-${r.a}`;
        sameMap.set(key, r);
        const ra = find(r.a), rb = find(r.b);
        group[rb] = ra;
        if (r.why) groupWhy.set(ra, r.why);
      }
    }
    const rels: PolyRel[] = [];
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

    return {
      id: 'T:' + t.term,
      label: t.term.replace(/\s*\(.*\)/, ''),
      term: t,
      cx,
      cy,
      r: polyR,
      vertices,
      rels,
    };
  });

  layoutCache.set(wiki, polys);
  return polys;
}

const HomonymGraph = memo(function HomonymGraph({wiki, onOpen, onDetail, onStatus, search, onSearchDone}: ViewProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const gRef = useRef<SVGGElement>(null);
  const zoom = useZoom(svgRef, gRef);
  const [hoverPoly, setHoverPoly] = useState<string | null>(null);
  const [hoverVertex, setHoverVertex] = useState<string | null>(null);
  const [pickedPoly, setPickedPoly] = useState<string | null>(null);

  const polys = useMemo(() => computeHomonymPolygons(wiki), [wiki]);
  const fitPts = useMemo(
    () => polys.flatMap(p => [
      {x: p.cx - p.r - 55, y: p.cy - p.r - 30},
      {x: p.cx + p.r + 55, y: p.cy + p.r + 35},
    ]),
    [polys],
  );

  const fittedForRef = useRef<HomonymPolygon[] | null>(null);
  const sizeRef = useSizeRef(svgRef, (w, h) => {
    if (fittedForRef.current !== polys) {
      if (zoom.fit(fitPts, w, h, 36)) fittedForRef.current = polys;
    }
  });
  useEffect(() => {
    const {w, h} = sizeRef.current;
    if (w && h && fittedForRef.current !== polys) {
      if (zoom.fit(fitPts, w, h, 36)) fittedForRef.current = polys;
    }
  }, [polys, fitPts, zoom, sizeRef]);

  // 검색: 용어 → 분야별 뜻 순서로 찾아 해당 n각형으로 확대
  useEffect(() => {
    if (!search) return;
    const {w, h} = sizeRef.current;
    const pHit = findBest(polys, p => p.term.term, search.q)
      ?? findBest(polys, p => p.label, search.q)
      ?? polys.find(p => p.vertices.some(v => v.label.toLowerCase().includes(search.q.trim().toLowerCase())));
    onSearchDone(!!pHit);
    if (!pHit) return;
    setPickedPoly(pHit.id);
    if (w && h) zoom.to(pHit.cx, pHit.cy, 2.0, w, h, 450);
    onDetail(<TermDetail wiki={wiki} term={pHit.term} onOpen={onOpen} />);
  }, [search]); // eslint-disable-line react-hooks/exhaustive-deps

  const activePoly = hoverPoly ?? pickedPoly;

  return (
    <svg ref={svgRef} width="100%" height="100%" role="img" aria-label="동음이의어 n각형 관계 지도"
      style={{display: 'block', touchAction: 'none', userSelect: 'none', overscrollBehavior: 'contain', transform: 'translateZ(0)'}}
      onClick={e => { if (!e.defaultPrevented && e.target === svgRef.current) setPickedPoly(null); }}>
      <g ref={gRef}>
        {polys.map(p => {
          const isLit = !activePoly || activePoly === p.id;
          const polyAlpha = isLit ? 1 : 0.18;
          const n = p.vertices.length;
          const polyPoints = n >= 3 ? p.vertices.map(v => `${v.x},${v.y}`).join(' ') : null;
          return (
            <g key={p.id}>
              {polyPoints && (
                <polygon points={polyPoints}
                  style={{fill: COLOR.c1, fillOpacity: isLit ? 0.05 : 0.01, pointerEvents: 'none'}} />
              )}

              {/* 모든 꼭짓점 쌍 (i, j) 연결선: 빨간 실선 = 같은 원리, 초록 점선 = 이름만 같음 */}
              {p.rels.map((r, ri) => {
                const relLit = isLit && (!hoverVertex || hoverVertex === r.aV.id || hoverVertex === r.bV.id);
                const lineAlpha = relLit ? 0.95 : 0.15;
                return (
                  <g key={ri} style={{cursor: 'help'}}
                    onMouseEnter={() => {
                      if (zoom.isZooming.current) return;
                      setHoverPoly(p.id);
                      onStatus(r.kind === 'same'
                        ? `[${p.label}] 같은 원리: ${r.aV.label} ↔ ${r.bV.label} · ${plain(r.why ?? '')}`
                        : `[${p.label}] 이름만 같음: ${r.aV.label} ↔ ${r.bV.label}`);
                    }}
                    onMouseLeave={() => { setHoverPoly(null); onStatus(null); }}>
                    <line x1={r.aV.x} y1={r.aV.y} x2={r.bV.x} y2={r.bV.y}
                      stroke={REL_COLOR[r.kind]}
                      strokeOpacity={lineAlpha}
                      strokeWidth={r.kind === 'same' ? 2.6 : 2.0}
                      strokeLinecap="round"
                      strokeDasharray={r.kind === 'name' ? '5 4' : undefined} />
                    <line x1={r.aV.x} y1={r.aV.y} x2={r.bV.x} y2={r.bV.y} stroke="transparent" strokeWidth={14} />
                  </g>
                );
              })}

              {/* 용어 이름 라벨 */}
              <text x={p.cx} y={n === 2 ? p.cy - 18 : p.cy + 4} textAnchor="middle" fontSize={13} fontWeight={700}
                fillOpacity={polyAlpha}
                strokeOpacity={polyAlpha}
                style={{fill: COLOR.text, paintOrder: 'stroke', stroke: COLOR.surface, strokeWidth: 5, cursor: 'pointer'}}
                onMouseEnter={() => {
                  if (zoom.isZooming.current) return;
                  setHoverPoly(p.id);
                  onStatus(`${p.term.term} · 뜻 ${n}가지 (${n >= 3 ? `${n}각형` : '쌍'}) · 누르면 자세히`);
                }}
                onMouseLeave={() => { setHoverPoly(null); onStatus(null); }}
                onClick={e => {
                  e.stopPropagation();
                  setPickedPoly(p.id);
                  onDetail(<TermDetail wiki={wiki} term={p.term} onOpen={onOpen} />);
                }}>
                {p.label}
              </text>

              {/* n각형 꼭짓점: 분야별 뜻 */}
              {p.vertices.map(v => {
                const cos = Math.cos(v.ang);
                const sin = Math.sin(v.ang);
                const lx = cos * (SENSE_R + 7);
                const ly = sin * (SENSE_R + 11) + 4;
                const anchor = cos > 0.25 ? 'start' : cos < -0.25 ? 'end' : 'middle';
                const vActive = hoverVertex === v.id;
                return (
                  <g key={v.id} transform={`translate(${v.x},${v.y})`} style={{cursor: 'pointer'}}
                    onMouseEnter={() => {
                      if (zoom.isZooming.current) return;
                      setHoverPoly(p.id);
                      setHoverVertex(v.id);
                      onStatus(`[${p.label}] ${v.label}: ${plain(v.sense.meaning)}`);
                    }}
                    onMouseLeave={() => { setHoverPoly(null); setHoverVertex(null); onStatus(null); }}
                    onClick={e => {
                      e.stopPropagation();
                      setPickedPoly(p.id);
                      onDetail(<TermDetail wiki={wiki} term={p.term} onOpen={onOpen} />);
                    }}>
                    <circle r={SENSE_R * (vActive ? 1.35 : 1)}
                      fillOpacity={polyAlpha}
                      strokeOpacity={polyAlpha}
                      style={{fill: HOMONYM_COLOR.sense, stroke: COLOR.surface, strokeWidth: 1.8}} />
                    <text x={lx} y={ly} textAnchor={anchor} fontSize={10.5} fontWeight={vActive ? 700 : 500}
                      fillOpacity={polyAlpha}
                      strokeOpacity={polyAlpha}
                      style={{fill: COLOR.text, paintOrder: 'stroke', stroke: COLOR.surface, strokeWidth: 3, pointerEvents: 'none'}}>
                      {v.label.length > 14 ? v.label.slice(0, 13) + '…' : v.label}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
      </g>
    </svg>
  );
});

export default HomonymGraph;
