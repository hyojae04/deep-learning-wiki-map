import {useEffect, useMemo, useRef, useState} from 'react';
import {motion} from 'motion/react';
import * as d3 from 'd3';
import {COLOR, plain, type Homonym, type Sense} from '../lib/data';
import {termRelations, type Relation} from '../lib/relations';
import {useSize, useZoom} from '../lib/useZoom';
import {findBest, type ViewProps} from './types';
import {PageDetail, TermDetail} from './panels';

type Kind = 'term' | 'sense' | 'page';
type N = d3.SimulationNodeDatum & {id: string; type: Kind; label: string; term?: Homonym; sense?: Sense; page?: string};
type E = {source: N; target: N};
type Rel = Relation & {s: N; t: N; hub: N};

export const HOMONYM_COLOR: Record<Kind, string> = {term: COLOR.c1, sense: COLOR.c2, page: COLOR.neutral};
// 뜻 사이 관계선: 같은 원리 = 빨강 실선, 이름만 같음 = 초록 점선 (색 말고 선 모양으로도 구분)
export const REL_COLOR = {same: 'var(--color-data-categorical-red)', name: COLOR.c3};
const R: Record<Kind, number> = {term: 13, sense: 6, page: 5.5};

export default function HomonymGraph({wiki, onOpen, onDetail, onStatus, search, onSearchDone}: ViewProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const gRef = useRef<SVGGElement>(null);
  const {w, h} = useSize(svgRef);
  const zoom = useZoom(svgRef, gRef);
  const [hover, setHover] = useState<N | null>(null);
  const [picked, setPicked] = useState<N | null>(null); // 검색으로 고른 노드

  const {nodes, edges, nbr, rels} = useMemo(() => {
    const nodes: N[] = [], links: {source: string; target: string}[] = [], seen = new Map<string, N>();
    const pending: {tid: string; sids: string[]; rel: Relation}[] = [];
    const add = (n: N) => { if (!seen.has(n.id)) { seen.set(n.id, n); nodes.push(n); } };
    wiki.homonyms.forEach((t, ti) => {
      const tid = 'T:' + t.term;
      add({id: tid, type: 'term', label: t.term.replace(/\s*\(.*\)/, ''), term: t});
      t.senses.forEach((s, si) => {
        const sid = `S:${ti}:${si}`;
        add({id: sid, type: 'sense', label: plain(s.where), term: t, sense: s});
        links.push({source: tid, target: sid});
        s.pages.forEach(p => { add({id: 'P:' + p, type: 'page', label: wiki.byId.get(p)!.title, page: p}); links.push({source: sid, target: 'P:' + p}); });
      });
      const sids = t.senses.map((_, si) => `S:${ti}:${si}`);
      termRelations(wiki, t).forEach(rel => pending.push({tid, sids, rel}));
    });
    d3.forceSimulation(nodes)
      .force('link', d3.forceLink(links).id(d => (d as N).id).distance(l => ((l.source as N).type === 'term' ? 46 : 34)))
      .force('charge', d3.forceManyBody<N>().strength(d => (d.type === 'term' ? -260 : -70)))
      .force('collide', d3.forceCollide<N>(d => R[d.type] + 8))
      .force('x', d3.forceX(0).strength(0.06)).force('y', d3.forceY(0).strength(0.06))
      .stop().tick(300);
    const edges = links as unknown as E[];
    const nbr = new Map(nodes.map(n => [n.id, new Set<string>()]));
    edges.forEach(e => { nbr.get(e.source.id)!.add(e.target.id); nbr.get(e.target.id)!.add(e.source.id); });
    const rels: Rel[] = pending.map(({tid, sids, rel}) => ({...rel, s: seen.get(sids[rel.a])!, t: seen.get(sids[rel.b])!, hub: seen.get(tid)!}));
    return {nodes, edges, nbr, rels};
  }, [wiki]);

  useEffect(() => { if (w) zoom.fit(nodes as {x: number; y: number}[], w, h); }, [w, h, nodes]); // eslint-disable-line react-hooks/exhaustive-deps

  // 용어를 고르면 그 용어의 뜻과 페이지 전체, 그 밖에는 바로 이웃만 밝힌다
  const focus = hover ?? picked;
  const on = useMemo(() => {
    if (!focus) return null;
    const s = new Set([focus.id, ...nbr.get(focus.id)!]);
    if (focus.type === 'term') nbr.get(focus.id)!.forEach(x => nbr.get(x)!.forEach(p => s.add(p)));
    return s;
  }, [focus, nbr]);
  const edgeOn = (e: E) => !!on && on.has(e.source.id) && on.has(e.target.id) &&
    (focus!.type === 'term' || e.source.id === focus!.id || e.target.id === focus!.id);

  // 검색: 용어 → 분야별 뜻 → 근거 페이지 순서로 찾고, 찾은 노드와 이웃이 화면에 꽉 차게 확대한다
  useEffect(() => {
    if (!search) return;
    const of = (t: Kind) => nodes.filter(n => n.type === t);
    const hit = findBest(of('term'), n => n.term!.term, search.q) ?? findBest(of('term'), n => n.label, search.q)
      ?? findBest(of('sense'), n => n.label, search.q) ?? findBest(of('page'), n => n.label, search.q);
    onSearchDone(!!hit);
    if (!hit) return;
    setPicked(hit);
    const near = new Set([hit.id, ...nbr.get(hit.id)!]);
    if (hit.type === 'term') nbr.get(hit.id)!.forEach(x => nbr.get(x)!.forEach(p => near.add(p)));
    zoom.fit(nodes.filter(n => near.has(n.id)) as {x: number; y: number}[], w, h, 80, 700, 2.5);
    onDetail(hit.type === 'page' ? <PageDetail wiki={wiki} id={hit.page!} onOpen={onOpen} /> : <TermDetail wiki={wiki} term={hit.term!} onOpen={onOpen} />);
  }, [search]); // eslint-disable-line react-hooks/exhaustive-deps

  const status = (d: N) =>
    d.type === 'term' ? `${d.term!.term} · 뜻 ${d.term!.senses.length}가지`
      : d.type === 'sense' ? `${d.label}: ${plain(d.sense!.meaning)}`
      : `${d.label} · 근거 위키 페이지 (누르면 본문)`;

  return (
    <svg ref={svgRef} width="100%" height="100%" role="img" aria-label="동음이의어 연결 지도"
      onClick={e => { if (e.target === svgRef.current) setPicked(null); }}>
      <g ref={gRef}>
        {edges.map((e, i) => (
          <line key={i} x1={e.source.x} y1={e.source.y} x2={e.target.x} y2={e.target.y}
            style={{stroke: COLOR.edge, opacity: on ? (edgeOn(e) ? 0 : 0.08) : 0.7, transition: 'opacity .25s'}} />
        ))}
        {on && edges.filter(edgeOn).map((e, i) => (
          <motion.line key={focus!.id + i} x1={e.source.x} y1={e.source.y} x2={e.target.x} y2={e.target.y}
            stroke={COLOR.edgeStrong} strokeWidth={1.6} strokeDasharray="6 4"
            animate={{strokeDashoffset: [0, -20]}} transition={{duration: 1, repeat: Infinity, ease: 'linear'}} />
        ))}
        {/* 뜻 사이 관계선: 용어 중심에서 바깥으로 휘게 그려 용어→뜻 선과 겹치지 않게 한다 */}
        {rels.map((r, i) => {
          const mx = (r.s.x! + r.t.x!) / 2, my = (r.s.y! + r.t.y!) / 2;
          const cx = mx + (mx - r.hub.x!) * 0.9, cy = my + (my - r.hub.y!) * 0.9;
          const lit = !on || (on.has(r.s.id) && on.has(r.t.id));
          return (
            <g key={'rel' + i} style={{cursor: 'help'}}
              onMouseEnter={() => onStatus(r.kind === 'same'
                ? `같은 원리: ${r.s.label} ↔ ${r.t.label} · ${plain(r.why ?? '')}`
                : `이름만 같음: ${r.s.label} ↔ ${r.t.label}`)}
              onMouseLeave={() => onStatus(null)}>
              <motion.path d={`M${r.s.x},${r.s.y} Q${cx},${cy} ${r.t.x},${r.t.y}`} fill="none"
                stroke={REL_COLOR[r.kind]} strokeWidth={r.kind === 'same' ? 2.5 : 2} strokeLinecap="round"
                strokeDasharray={r.kind === 'name' ? '2 5' : undefined}
                // pathLength는 내부에서 점선 설정을 쓰므로 점선(이름만 같음)에는 쓰지 않는다
                initial={r.kind === 'same' ? {pathLength: 0, opacity: 0} : {opacity: 0}}
                animate={r.kind === 'same' ? {pathLength: 1, opacity: lit ? 0.9 : 0.08} : {opacity: lit ? 0.9 : 0.08}}
                transition={{pathLength: {duration: 0.8, delay: 0.6 + i * 0.02}, opacity: {duration: 0.25}}} />
              {/* 가는 선도 쉽게 올릴 수 있게 투명한 넓은 선을 겹친다 */}
              <path d={`M${r.s.x},${r.s.y} Q${cx},${cy} ${r.t.x},${r.t.y}`} fill="none" stroke="transparent" strokeWidth={12} />
            </g>
          );
        })}
        {nodes.map((d, i) => (
          <g key={d.id} transform={`translate(${d.x},${d.y})`}
            style={{opacity: !on || on.has(d.id) ? 1 : 0.12, transition: 'opacity .25s', cursor: 'pointer'}}
            onMouseEnter={() => { setHover(d); onStatus(status(d)); }}
            onMouseLeave={() => { setHover(null); onStatus(null); }}
            onClick={() => (d.type === 'page' ? onOpen(d.page!) : onDetail(<TermDetail wiki={wiki} term={d.term!} onOpen={onOpen} />))}>
            <motion.circle initial={{r: 0}} animate={{r: R[d.type] * (focus?.id === d.id ? 1.4 : 1)}}
              transition={{type: 'spring', stiffness: 260, damping: 18, delay: Math.min(i * 0.004, 0.6)}}
              style={{fill: HOMONYM_COLOR[d.type], stroke: COLOR.surface, strokeWidth: 1.5}} />
            <motion.text x={R[d.type] + 3} y={4} initial={{opacity: 0}} animate={{opacity: 1}} transition={{delay: 0.3 + Math.min(i * 0.004, 0.6)}}
              fontSize={d.type === 'term' ? 13 : d.type === 'page' ? 10 : 11} fontWeight={d.type === 'term' ? 700 : 400}
              style={{fill: d.type === 'page' ? COLOR.textMuted : COLOR.text, paintOrder: 'stroke', stroke: COLOR.surface, strokeWidth: 3, pointerEvents: 'none'}}>
              {d.label}
            </motion.text>
          </g>
        ))}
      </g>
    </svg>
  );
}
