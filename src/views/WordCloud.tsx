import {memo, useCallback, useEffect, useMemo, useRef, useState} from 'react';
import * as d3 from 'd3';
// @ts-expect-error d3-cloud는 타입 선언이 없다
import cloud from 'd3-cloud';
import {Button} from '@astryxdesign/core/Button';
import {Heading} from '@astryxdesign/core/Heading';
import {HStack} from '@astryxdesign/core/HStack';
import {Link} from '@astryxdesign/core/Link';
import {Table, pixel} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {VStack} from '@astryxdesign/core/VStack';
import {COLOR, plain, type Wiki, type Word, type WikiNode} from '../lib/data';
import {useSize, useZoom} from '../lib/useZoom';
import {findBest, type ViewProps} from './types';
import {WikiMarkdown} from './panels';

export type CloudViewMode = 'cloud' | 'ranking';
type SortKey = 'mentions' | 'pageHits' | 'degree';
type EnrichedWord = Word & {node: WikiNode; text: string; mentionsCount: number; pageHitsCount: number};
type Placed = EnrichedWord & {size: number; x: number; y: number};

// 연결 수가 많을수록 눈에 띄는 파랑 (테마의 순차 색 토큰 1=가장 옅음 … 5=가장 진함).
// 어두운 배경에서는 진한 쪽이 묻히므로 순서를 뒤집어 많을수록 밝게 한다.
const dark = typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches;
export const CLOUD_STEPS = (dark ? [4, 3, 2, 1] : [2, 3, 4, 5]).map(n => `var(--color-data-blue-${n})`);

// 같은 크기 뷰포트에서 탭 전환 시 d3-cloud 캔버스 충돌 계산을 반복하지 않도록 최근 배치 결과를 캐싱한다
const cloudCache = new WeakMap<Wiki, {key: string; placed: Placed[]}>();

const WordCloud = memo(function WordCloud({
  wiki,
  onOpen,
  onDetail,
  onStatus,
  subject,
  search,
  onSearchDone,
  cloudMode = 'cloud',
}: ViewProps & {cloudMode?: CloudViewMode}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const gRef = useRef<SVGGElement>(null);
  const {w, h} = useSize(svgRef);
  const zoom = useZoom(svgRef, gRef);
  const [placed, setPlaced] = useState<Placed[]>(() => cloudCache.get(wiki)?.placed ?? []);
  const [hover, setHover] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<SortKey>('mentions');

  const words: EnrichedWord[] = useMemo(() => wiki.words.map(x => {
    const node = wiki.byId.get(x.id)!;
    return {
      ...x,
      node,
      text: node.title,
      mentionsCount: x.mentions ?? node.degree,
      pageHitsCount: x.pageHits ?? node.degree,
    };
  }), [wiki]);

  const ext = useMemo(() => d3.extent(words, d => d.node.degree) as [number, number], [words]);
  const step = useMemo(() => d3.scaleQuantize<string>().domain(ext).range(CLOUD_STEPS), [ext]);

  useEffect(() => {
    if (cloudMode !== 'cloud' || !w || !h) return;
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
        .words(words.map(d => ({...d, size: fs(d.node.degree)})))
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
  }, [cloudMode, w, h, words, ext, wiki]);

  const openWord = useCallback((d: EnrichedWord) => onDetail(
    <VStack gap={2}>
      <Heading level={3}>{d.text}</Heading>
      <WikiMarkdown wiki={wiki} text={d.def} onOpen={onOpen} compact />
      <Text type="supporting" color="secondary">
        본문 출현 {d.mentionsCount}회 ({d.pageHitsCount}개 페이지) · 위키 연결 {d.node.degree}개 · {d.courses}
      </Text>
      <Link onClick={() => onOpen(d.id)}>위키 전체 그래프에서 이 개념 보기 →</Link>
    </VStack>,
  ), [wiki, onDetail, onOpen]);

  const ranked = useMemo(() => {
    const filtered = subject ? words.filter(d => d.node.subjects.includes(subject)) : words;
    const val = (d: EnrichedWord) => (sortKey === 'mentions' ? d.mentionsCount : sortKey === 'pageHits' ? d.pageHitsCount : d.node.degree);
    return [...filtered]
      .sort((a, b) => val(b) - val(a) || b.node.degree - a.node.degree)
      .map((d, idx) => ({...d, rank: idx + 1, metric: val(d)}));
  }, [words, subject, sortKey]);

  const maxMetric = ranked[0]?.metric || 1;

  // 검색: 클라우드 모드에서는 확대, 랭킹 모드에서는 해당 용어 상세 열기
  useEffect(() => {
    if (!search) return;
    if (cloudMode === 'ranking') {
      const hit = findBest(ranked, d => d.text, search.q);
      onSearchDone(!!hit);
      if (hit) openWord(hit);
      return;
    }
    if (!placed.length) return;
    const hit = findBest(placed, d => d.text, search.q);
    onSearchDone(!!hit);
    if (!hit) return;
    setPicked(hit.id);
    zoom.to(w / 2 + hit.x, h / 2 + hit.y, 2.2, w, h);
    openWord(hit);
  }, [search]); // eslint-disable-line react-hooks/exhaustive-deps

  if (cloudMode === 'ranking') {
    return (
      <VStack height="100%" paddingInline={4} paddingBlock={3} gap={3} style={{overflowY: 'auto'}}>
        <HStack hAlign="between" vAlign="center" wrap="wrap" gap={2}>
          <VStack gap={0.5}>
            <Heading level={3}>용어 출현 빈도 랭킹 ({ranked.length}개)</Heading>
            <Text type="supporting" color="secondary">
              전체 위키 본문에서 가장 자주 등장하는 핵심 용어 순위입니다. 용어를 누르면 정의와 연결 페이지로 이동합니다.
            </Text>
          </VStack>
          <HStack gap={1}>
            <Button label="출현 횟수순" size="sm" variant={sortKey === 'mentions' ? 'primary' : 'ghost'} onClick={() => setSortKey('mentions')} />
            <Button label="등장 페이지순" size="sm" variant={sortKey === 'pageHits' ? 'primary' : 'ghost'} onClick={() => setSortKey('pageHits')} />
            <Button label="위키 연결순" size="sm" variant={sortKey === 'degree' ? 'primary' : 'ghost'} onClick={() => setSortKey('degree')} />
          </HStack>
        </HStack>

        <Table
          data={ranked}
          idKey="id"
          density="compact"
          hasHover
          columns={[
            {key: 'rank', header: '순위', align: 'end', width: pixel(52), renderCell: d => <Text weight={d.rank <= 3 ? 'bold' : 'normal'}>#{d.rank}</Text>},
            {key: 'text', header: '용어', renderCell: d => <Link onClick={() => openWord(d)}>{d.text}</Link>},
            {
              key: 'bar',
              header: '빈도 분포',
              width: pixel(160),
              renderCell: d => (
                <svg width="140" height="10" aria-hidden="true" style={{display: 'block'}}>
                  <rect x="0" y="1" width="140" height="8" rx="4" style={{fill: 'var(--color-background-muted)'}} />
                  <rect x="0" y="1" width={Math.max(4, Math.round((d.metric / maxMetric) * 140))} height="8" rx="4" style={{fill: COLOR.c1}} />
                </svg>
              ),
            },
            {key: 'mentionsCount', header: '출현 횟수', align: 'end', width: pixel(84), renderCell: d => `${d.mentionsCount}회`},
            {key: 'pageHitsCount', header: '등장 페이지', align: 'end', width: pixel(88), renderCell: d => `${d.pageHitsCount}p`},
            {key: 'degree', header: '연결', align: 'end', width: pixel(64), renderCell: d => d.node.degree},
            {key: 'courses', header: '과목'},
          ]}
        />
      </VStack>
    );
  }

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
                  fontFamily: 'sans-serif',
                  opacity: dim ? 0.15 : 1,
                }}
                onMouseEnter={() => { if (zoom.isZooming.current) return; setHover(d.id); onStatus(`${d.text} (출현 ${d.mentionsCount}회): ${plain(d.def)}`); }}
                onMouseLeave={() => { if (zoom.isZooming.current) return; setHover(null); onStatus(null); }}
                onClick={() => openWord(d)}>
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
