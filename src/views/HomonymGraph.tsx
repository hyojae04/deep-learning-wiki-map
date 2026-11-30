import {memo, useEffect, useMemo, useRef, useState} from 'react';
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
 * 동음이의어 n각형 완전 그래프 배치:
 * - 뜻의 개수 n에 따라 정n각형 꼭짓점에 분야별 뜻을 배치한다 (중앙 파란 점 없음).
 * - 모든 꼭짓점 쌍 (i, j)을 빠짐없이 선으로 연결해 같은 원리(빨간 실선) vs 이름만 같음(초록 점선)을 표시한다.
 */
function computeHomonymPolygons(wiki: Wiki): HomonymPolygon[] {
  const cached = layoutCache.get(wiki);
  if (cached) return cached;

  const list = wiki.homonyms;
  const cols = Math.max(1, Math.ceil(Math.sqrt(list.length * 1.45)));
  const cellW = 290;
  const cellH = 260;

  const polys: HomonymPolygon[] = list.map((t, ti) => {
    const col = ti % cols;
    const row = Math.floor(ti / cols);
    const cx = col * cellW;
    const cy = row * cellH;
    const n = t.senses.length;
    const polyR = n <= 2 ? 62 : 66 + Math.min(n - 3, 4) * 7;

    const vertices: SenseVertex[] = t.senses.map((s, si) => {
      const ang = n === 2 ? (si === 0 ? Math.PI : 0) : -Math.PI / 2 + (si / n) * 2 * Math.PI;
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
      fittedForRef.current = polys;
      zoom.fit(fitPts, w, h, 36);
    }
  });
  useEffect(() => {
    const {w, h} = sizeRef.current;
    if (w && fittedForRef.current !== polys) {
      fittedForRef.current = polys;
      zoom.fit(fitPts, w, h, 36);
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
    if (w) zoom.to(pHit.cx, pHit.cy, 2.0, w, h, 500);
    onDetail(<TermDetail wiki={wiki} term={pHit.term} onOpen={onOpen} />);
  }, [search]); // eslint-disable-line react-hooks/exhaustive-deps

  const activePoly = hoverPoly ?? pickedPoly;

  return (
    <svg ref={svgRef} width="100%" height="100%" role="img" aria-label="동음이의어 n각형 관계 지도"
      style={{display: 'block', touchAction: 'none', userSelect: 'none', overscrollBehavior: 'contain'}}
      onClick={e => { if (e.target === svgRef.current) setPickedPoly(null); }}>
      <g ref={gRef}>
        {polys.map(p => {
          const isLit = !activePoly || activePoly === p.id;
          const n = p.vertices.length;
          const polyPoints = n >= 3 ? p.vertices.map(v => `${v.x},${v.y}`).join(' ') : null;
          return (
            <g key={p.id} style={{opacity: isLit ? 1 : 0.16}}>
              {/* n≥3일 때 n각형 면 표시 */}
              {polyPoints && (
                <polygon points={polyPoints}
                  style={{fill: COLOR.c1, fillOpacity: 0.04, pointerEvents: 'none'}} />
              )}

              {/* 모든 꼭짓점 쌍 (i, j) 연결선: 빨간 실선 = 같은 원리, 초록 점선 = 이름만 같음 */}
              {p.rels.map((r, ri) => {
                const relLit = !hoverVertex || hoverVertex === r.aV.id || hoverVertex === r.bV.id;
                return (
                  <g key={ri} style={{cursor: 'help', opacity: relLit ? 0.95 : 0.16}}
                    onMouseEnter={() => {
                      if (zoom.isZooming.current) return;
                      setHoverPoly(p.id);
                      onStatus(r.kind === 'same'
                        ? `[${p.label}] 같은 원리: ${r.aV.label} ↔ ${r.bV.label} · ${plain(r.why ?? '')}`
                        : `[${p.label}] 이름만 같음: ${r.aV.label} ↔ ${r.bV.label}`);
                    }}
                    onMouseLeave={() => {
                      if (zoom.isZooming.current) return;
                      setHoverPoly(null);
                      onStatus(null);
                    }}>
                    <line x1={r.aV.x} y1={r.aV.y} x2={r.bV.x} y2={r.bV.y}
                      stroke={REL_COLOR[r.kind]}
                      strokeWidth={r.kind === 'same' ? 2.6 : 2.0}
                      strokeLinecap="round"
                      strokeDasharray={r.kind === 'name' ? '5 4' : undefined} />
                    <line x1={r.aV.x} y1={r.aV.y} x2={r.bV.x} y2={r.bV.y} stroke="transparent" strokeWidth={14} />
                  </g>
                );
              })}

              {/* 용어 이름 라벨 (파란 점 없이 중앙/상단 텍스트만 표시, 클릭 시 상세 열기) */}
              <text x={p.cx} y={n === 2 ? p.cy - 18 : p.cy + 4} textAnchor="middle" fontSize={13} fontWeight={700}
                style={{fill: COLOR.text, paintOrder: 'stroke', stroke: COLOR.surface, strokeWidth: 5, cursor: 'pointer'}}
                onMouseEnter={() => {
                  if (zoom.isZooming.current) return;
                  setHoverPoly(p.id);
                  onStatus(`${p.term.term} · 뜻 ${n}가지 (${n >= 3 ? `${n}각형` : '쌍'}) · 누르면 자세히`);
                }}
                onMouseLeave={() => {
                  if (zoom.isZooming.current) return;
                  setHoverPoly(null);
                  onStatus(null);
                }}
                onClick={() => {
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
                    onMouseLeave={() => {
                      if (zoom.isZooming.current) return;
                      setHoverPoly(null);
                      setHoverVertex(null);
                      onStatus(null);
                    }}
                    onClick={() => {
                      setPickedPoly(p.id);
                      onDetail(<TermDetail wiki={wiki} term={p.term} onOpen={onOpen} />);
                    }}>
                    <circle r={SENSE_R * (vActive ? 1.35 : 1)}
                      style={{fill: HOMONYM_COLOR.sense, stroke: COLOR.surface, strokeWidth: 1.8}} />
                    <text x={lx} y={ly} textAnchor={anchor} fontSize={10.5} fontWeight={vActive ? 700 : 500}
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
