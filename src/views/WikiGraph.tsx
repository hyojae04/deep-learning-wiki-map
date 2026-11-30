import {useEffect, useMemo, useRef, useState} from 'react';
import {motion} from 'motion/react';
import * as d3 from 'd3';
import {COLOR, YEAR_COLOR, type WikiNode} from '../lib/data';
import {useSize, useZoom} from '../lib/useZoom';
import {findBest, type ViewProps} from './types';

type N = WikiNode & d3.SimulationNodeDatum;
type E = {source: N; target: N};

const radius = (d: WikiNode) => (d.kind === 'concepts' ? 4 : 2.5) + Math.sqrt(d.degree) * 1.4;

export default function WikiGraph({wiki, onOpen, onStatus, subject, focusId, search, onSearchDone}: ViewProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const gRef = useRef<SVGGElement>(null);
  const {w, h} = useSize(svgRef);
  const zoom = useZoom(svgRef, gRef);
  const [hover, setHover] = useState<string | null>(null);

  // 과목별 군집: 과목마다 큰 원 위에 자리를 정하고, 각 노드를 자기 과목 자리로 끌어당긴다.
  // 여러 과목에 걸친 개념은 그 과목 자리들의 가운데로 가서 군집 사이 다리가 된다.
  // 힘 기반 배치는 미리 300번 계산해 두고 결과 좌표만 그린다.
  const {nodes, edges, nbr, top, clusters} = useMemo(() => {
    const R = 520;
    const anchor = new Map(wiki.subjects.map((s, i, a) => {
      const ang = -Math.PI / 2 + (i / a.length) * 2 * Math.PI;
      return [s.id, {x: R * Math.cos(ang), y: R * Math.sin(ang)}];
    }));
    const target = (d: WikiNode) => {
      const ps = d.subjects.map(s => anchor.get(s)).filter(Boolean) as {x: number; y: number}[];
      return ps.length ? {x: d3.mean(ps, p => p.x)!, y: d3.mean(ps, p => p.y)!} : {x: 0, y: 0};
    };
    const nodes: N[] = wiki.nodes.map(d => ({...d, ...target(d)}));
    const goal = new Map(nodes.map(n => [n.id, target(n)]));
    const links = wiki.edges.map(e => ({...e}));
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
    // 군집 영역: 한 과목에만 속한 노드들을 감싸는 볼록 껍질
    const clusters = wiki.subjects.map(s => {
      const pts = nodes.filter(n => n.subjects.length === 1 && n.subjects[0] === s.id).map(n => [n.x!, n.y!] as [number, number]);
      const hull = pts.length >= 3 ? d3.polygonHull(pts) : null;
      const cx = d3.mean(pts, p => p[0]) ?? anchor.get(s.id)!.x;
      const top = d3.min(pts, p => p[1]) ?? anchor.get(s.id)!.y;
      return {id: s.id, label: s.label, hull, pts, cx, top};
    });
    return {nodes, edges, nbr, top, clusters};
  }, [wiki]);

  useEffect(() => { if (w) zoom.fit(nodes as {x: number; y: number}[], w, h); }, [w, h, nodes]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const d = nodes.find(n => n.id === focusId);
    if (d && w) zoom.to(d.x!, d.y!, 1.8, w, h);
  }, [focusId, w]); // eslint-disable-line react-hooks/exhaustive-deps

  // 검색: 페이지 제목에서 찾아 그 노드를 고르고(본문 열기) 확대한다. 없으면 과목 이름으로 찾아 그 군집을 확대한다.
  useEffect(() => {
    if (!search) return;
    const hit = findBest(nodes, n => n.title, search.q);
    if (hit) { onOpen(hit.id); zoom.to(hit.x!, hit.y!, 1.8, w, h); onSearchDone(true); return; }
    const c = findBest(clusters, c => c.label, search.q);
    if (c && c.pts.length) { zoom.fit(c.pts.map(([x, y]) => ({x, y})), w, h, 60, 700, 2.5); onSearchDone(true); return; }
    onSearchDone(false);
  }, [search]); // eslint-disable-line react-hooks/exhaustive-deps

  const active = hover ?? focusId;
  const isOn = (id: string) => !active || id === active || nbr.get(active)?.has(id);
  const inSubject = (d: WikiNode) => !subject || d.subjects.includes(subject);
  const lit = (d: WikiNode) => (active ? isOn(d.id) : inSubject(d));
  const edgeOn = (e: E) => !!active && (e.source.id === active || e.target.id === active);

  return (
    <svg ref={svgRef} width="100%" height="100%" role="img" aria-label="위키 전체 연결 그래프">
      <g ref={gRef}>
        {/* 과목 군집 영역: 굵은 둥근 테두리로 껍질을 넓혀 노드를 여유 있게 감싼다 */}
        <g>
          {clusters.map((c, i) => {
            const on = subject ? c.id === subject : !active || wiki.byId.get(active)?.subjects.includes(c.id);
            return (
              <motion.g key={c.id} initial={{opacity: 0}} animate={{opacity: on ? 1 : 0.25}}
                transition={{opacity: {duration: 0.4, delay: hover ? 0 : 0.2 + i * 0.03}}}>
                {c.hull ? (
                  <path d={`M${c.hull.join('L')}Z`}
                    style={{fill: 'var(--color-background-muted)', stroke: 'var(--color-background-muted)', strokeWidth: 44, strokeLinejoin: 'round', opacity: 0.55}} />
                ) : c.pts.map((p, j) => (
                  <circle key={j} cx={p[0]} cy={p[1]} r={24} style={{fill: 'var(--color-background-muted)', opacity: 0.55}} />
                ))}
                <text x={c.cx} y={c.top - 30} textAnchor="middle" fontSize={15} fontWeight={700}
                  style={{fill: COLOR.textMuted, paintOrder: 'stroke', stroke: COLOR.surface, strokeWidth: 4, pointerEvents: 'none'}}>
                  {c.label}
                </text>
              </motion.g>
            );
          })}
        </g>
        <g>
          {edges.map((e, i) => (
            <line key={i} x1={e.source.x} y1={e.source.y} x2={e.target.x} y2={e.target.y}
              style={{stroke: COLOR.edge, opacity: active ? (edgeOn(e) ? 0 : 0.06) : 0.55, transition: 'opacity .25s'}} />
          ))}
        </g>
        {/* 고른 노드에 이어진 선은 위에 다시 그려 흐르는 점선으로 보여 준다 */}
        <g>
          {active && edges.filter(edgeOn).map((e, i) => (
            <motion.line key={active + i} x1={e.source.x} y1={e.source.y} x2={e.target.x} y2={e.target.y}
              stroke={COLOR.edgeStrong} strokeWidth={1.6} strokeDasharray="6 4"
              initial={{opacity: 0}} animate={{opacity: 1, strokeDashoffset: [0, -20]}}
              transition={{opacity: {duration: 0.2}, strokeDashoffset: {duration: 1, repeat: Infinity, ease: 'linear'}}} />
          ))}
        </g>
        <g>
          {nodes.map((d, i) => {
            const color = YEAR_COLOR[d.year];
            const on = lit(d);
            const showLabel = top.has(d.id) || (!!active && isOn(d.id));
            return (
              <g key={d.id} transform={`translate(${d.x},${d.y})`}
                style={{opacity: on ? 1 : 0.1, transition: 'opacity .25s', cursor: 'pointer'}}
                onMouseEnter={() => { setHover(d.id); onStatus(`${d.title} · ${d.subjects.map(wiki.subjectLabel).join(', ') || '과목 없음'} · 연결 ${d.degree}개`); }}
                onMouseLeave={() => { setHover(null); onStatus(null); }}
                onClick={() => onOpen(d.id)}>
                <motion.circle
                  initial={{r: 0}} animate={{r: radius(d) * (d.id === active ? 1.5 : 1)}}
                  transition={{type: 'spring', stiffness: 260, damping: 18, delay: Math.min(i * 0.002, 0.7)}}
                  style={{
                    fill: d.kind === 'courses' ? COLOR.surface : color,
                    stroke: d.kind === 'courses' ? color : COLOR.surface,
                    strokeWidth: d.kind === 'courses' ? 2 : 1.5,
                    filter: d.id === active ? `drop-shadow(0 0 6px ${color})` : undefined,
                  }} />
                {showLabel && (
                  <text x={radius(d) + 3} y={4} fontSize={11}
                    style={{fill: COLOR.text, paintOrder: 'stroke', stroke: COLOR.surface, strokeWidth: 3, pointerEvents: 'none'}}>
                    {d.title.length > 18 ? d.title.slice(0, 17) + '…' : d.title}
                  </text>
                )}
              </g>
            );
          })}
        </g>
      </g>
    </svg>
  );
}
