import {memo, useEffect, useMemo, useRef, useState} from 'react';
import * as d3 from 'd3';
// @ts-expect-error d3-cloud는 타입 선언이 없다
import cloud from 'd3-cloud';
import {Heading} from '@astryxdesign/core/Heading';
import {Link} from '@astryxdesign/core/Link';
import {Text} from '@astryxdesign/core/Text';
import {VStack} from '@astryxdesign/core/VStack';
import {plain, type Wiki, type Word, type WikiNode} from '../lib/data';
import {useSize, useZoom} from '../lib/useZoom';
import {findBest, type ViewProps} from './types';
import {WikiMarkdown} from './panels';

type Placed = Word & {node: WikiNode; text: string; size: number; x: number; y: number};

// 연결 수가 많을수록 눈에 띄는 파랑 (테마의 순차 색 토큰 1=가장 옅음 … 5=가장 진함).
// 어두운 배경에서는 진한 쪽이 묻히므로 순서를 뒤집어 많을수록 밝게 한다.
const dark = typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches;
export const CLOUD_STEPS = (dark ? [4, 3, 2, 1] : [2, 3, 4, 5]).map(n => `var(--color-data-blue-${n})`);

// 같은 크기 뷰포트에서 탭 전환 시 d3-cloud 캔버스 충돌 계산을 반복하지 않도록 최근 배치 결과를 캐싱한다
const cloudCache = new WeakMap<Wiki, {key: string; placed: Placed[]}>();

const WordCloud = memo(function WordCloud({wiki, onOpen, onDetail, onStatus, subject, search, onSearchDone}: ViewProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const gRef = useRef<SVGGElement>(null);
  const {w, h} = useSize(svgRef);
  const zoom = useZoom(svgRef, gRef);
  const [placed, setPlaced] = useState<Placed[]>(() => cloudCache.get(wiki)?.placed ?? []);
  const [hover, setHover] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(null); // 검색으로 고른 단어

  const words = useMemo(() => wiki.words.map(x => ({...x, node: wiki.byId.get(x.id)!})), [wiki]);
  const ext = useMemo(() => d3.extent(words, d => d.node.degree) as [number, number], [words]);
  const step = useMemo(() => d3.scaleQuantize<string>().domain(ext).range(CLOUD_STEPS), [ext]);

  useEffect(() => {
    if (!w || !h) return;
    const key = `${Math.round(w / 20)}x${Math.round(h / 20)}`;
    const cached = cloudCache.get(wiki);
    if (cached && cached.key === key) {
      setPlaced(cached.placed);
      return;
    }
    let activeLayout: {stop: () => void} | null = null;
    const timer = window.setTimeout(() => {
      const fs = d3.scaleSqrt().domain(ext).range([12, Math.max(36, Math.min(64, w / 14))]);
      const layout = cloud()
        .size([w - 20, h - 40])
        .words(words.map(d => ({...d, text: d.node.title, size: fs(d.node.degree)})))
        .padding(3).rotate(0).font('sans-serif')
        .fontWeight((d: Placed) => (d.size > 26 ? 700 : 500)).fontSize((d: Placed) => d.size)
        .random(d3.randomLcg(42))
        .on('end', (out: Placed[]) => {
          cloudCache.set(wiki, {key, placed: out});
          setPlaced(out);
        });
      activeLayout = layout;
      layout.start();
    }, cached ? 120 : 0);
    return () => {
      window.clearTimeout(timer);
      activeLayout?.stop();
    };
  }, [w, h, words, ext, wiki]);

  const open = (d: Placed) => onDetail(
    <VStack gap={2}>
      <Heading level={3}>{d.text}</Heading>
      <WikiMarkdown wiki={wiki} text={d.def} onOpen={onOpen} compact />
      <Text type="supporting" color="secondary">{d.courses} · 연결 {d.node.degree}개</Text>
      <Link onClick={() => onOpen(d.id)}>위키 전체 그래프에서 이 개념 보기 →</Link>
    </VStack>,
  );

  // 검색: 단어를 찾아 그 단어만 밝히고 그 자리로 확대한다 (단어 좌표는 화면 가운데 기준)
  useEffect(() => {
    if (!search || !placed.length) return;
    const hit = findBest(placed, d => d.text, search.q);
    onSearchDone(!!hit);
    if (!hit) return;
    setPicked(hit.id);
    zoom.to(w / 2 + hit.x, h / 2 + hit.y, 2.2, w, h);
    open(hit);
  }, [search]); // eslint-disable-line react-hooks/exhaustive-deps

  const focus = hover ?? picked;

  return (
    <svg ref={svgRef} width="100%" height="100%" role="img" aria-label="용어 사전 워드 클라우드"
      style={{display: 'block', touchAction: 'none', userSelect: 'none', overscrollBehavior: 'contain'}}
      onClick={e => { if (e.target === svgRef.current) setPicked(null); }}>
      <g ref={gRef}>
        <g transform={`translate(${w / 2},${h / 2})`}>
          {placed.map(d => {
            const dim = focus ? focus !== d.id : !!subject && !d.node.subjects.includes(subject);
            const active = focus === d.id;
            return (
              <text key={d.id} textAnchor="middle" fontSize={d.size} fontWeight={d.size > 26 ? 700 : 500}
                transform={`translate(${d.x},${d.y})${active ? ' scale(1.12)' : ''}`}
                style={{
                  fill: step(d.node.degree),
                  cursor: 'pointer',
                  fontFamily: 'sans-serif', // 배치 계산과 같은 글꼴이어야 글자가 겹치지 않음
                  opacity: dim ? 0.15 : 1,
                  transition: 'opacity .2s, transform .15s ease',
                }}
                onMouseEnter={() => { if (zoom.isZooming.current) return; setHover(d.id); onStatus(`${d.text}: ${plain(d.def)}`); }}
                onMouseLeave={() => { if (zoom.isZooming.current) return; setHover(null); onStatus(null); }}
                onClick={() => open(d)}>
                {d.text}
              </text>
            );
          })}
        </g>
      </g>
    </svg>
  );
});

export default WordCloud;
