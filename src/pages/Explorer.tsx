import { forwardRef, memo, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState, type ComponentType, type ReactNode, type SVGProps } from 'react';
import { Circle, Cloud, FilePlus2, Network, Orbit, Split } from 'lucide-react';
import { Layout, LayoutContent, LayoutPanel } from '@astryxdesign/core/Layout';
import { SideNav, SideNavHeading, SideNavItem, SideNavSection } from '@astryxdesign/core/SideNav';
import { Button } from '@astryxdesign/core/Button';
import { IconButton } from '@astryxdesign/core/IconButton';
import { Icon } from '@astryxdesign/core/Icon';
import { HStack } from '@astryxdesign/core/HStack';
import { VStack } from '@astryxdesign/core/VStack';
import { StackItem } from '@astryxdesign/core/Stack';
import { Heading } from '@astryxdesign/core/Heading';
import { Text } from '@astryxdesign/core/Text';
import { Link } from '@astryxdesign/core/Link';
import { Table } from '@astryxdesign/core/Table';
import { TextInput } from '@astryxdesign/core/TextInput';
import { Selector } from '@astryxdesign/core/Selector';
import { COLOR, YEAR_COLOR, loadWiki, type Wiki } from '../lib/data';
import WikiGraph, { type WikiLayoutMode } from '../views/WikiGraph';
import HomonymGraph, { HOMONYM_COLOR, REL_COLOR } from '../views/HomonymGraph';
import SubjectMap, { PairDetail, PairTable, useSubjectLinks } from '../views/SubjectMap';
import WordCloud, { CLOUD_STEPS, type CloudViewMode } from '../views/WordCloud';
import { PageDetail, PageLink, TermDetail } from '../views/panels';
import type { SearchRequest } from '../views/types';
import AskBar from '../views/AskBar';
import PdfIngestPanel from '../views/PdfIngest';

type View = 'wiki' | 'homonym' | 'subject' | 'cloud';

const VIEWS: { value: View; label: string; icon: ComponentType<SVGProps<SVGSVGElement>> }[] = [
  { value: 'wiki', label: '위키 전체', icon: Network },
  { value: 'homonym', label: '동음이의어', icon: Split },
  { value: 'subject', label: '과목 연결', icon: Orbit },
  { value: 'cloud', label: '용어 클라우드', icon: Cloud },
];

const HINT: Record<View, string> = {
  wiki: '드래그·휠로 이동/확대 · 노드에 올리면 이웃 강조 · 누르면 본문',
  homonym: '용어에 올리면 분야별 뜻과 근거 페이지가 이어집니다',
  subject: '선이나 과목에 올리면 강조 · 누르면 자세히',
  cloud: '단어에 올리면 한 줄 정의 · 누르면 설명',
};

const LEGEND_BY_VIEW: Record<View, { color: string; label: string; ring?: boolean }[]> = {
  wiki: [{ color: YEAR_COLOR['1'], label: '1학년 과목' }, { color: YEAR_COLOR['2'], label: '2학년 과목' },
  { color: YEAR_COLOR.both, label: '1·2학년 모두' }, { color: COLOR.pdf, label: '추가된 PDF 요약' },
  { color: COLOR.textMuted, label: '속이 빈 원 = 강의 노트', ring: true },
  { color: COLOR.textMuted, label: '찬 원 = 개념' }],
  homonym: [{ color: HOMONYM_COLOR.sense, label: '분야별 뜻' },
  { color: REL_COLOR.same, label: '빨간 실선 = 같은 원리' }, { color: REL_COLOR.name, label: '초록 점선 = 이름만 같음' }],
  subject: [{ color: COLOR.c1, label: '1학년 과목' }, { color: COLOR.c2, label: '2학년 과목' },
  { color: COLOR.c3, label: '용어사전에 정리된 원리 연결' }, { color: COLOR.edgeStrong, label: '회색 선 굵기 = 공유 개념 + 교차 링크 수' }],
  cloud: [{ color: CLOUD_STEPS[0], label: '연결 적음' }, { color: CLOUD_STEPS[2], label: '보통' }, { color: CLOUD_STEPS[3], label: '연결 많음 (글자도 큼)' }],
};

/** 범례: 색 원 + 이름. 색만으로 구분하지 않도록 늘 글자를 붙인다 */
const Legend = memo(function Legend({ items }: { items: { color: string; label: string; ring?: boolean }[] }) {
  return (
    <HStack gap={4} wrap="wrap" paddingInline={3} paddingBlock={1.5} vAlign="center">
      {items.map(it => (
        <HStack key={it.label} gap={1} vAlign="center">
          {/* 그래프와 같은 데이터 색을 쓰려고 색만 지정한다 (Astryx Icon의 색 목록에는 데이터 색이 없음) */}
          <Icon icon={Circle} size="sm" fill={it.ring ? 'none' : 'currentColor'} style={{ color: it.color }} />
          <Text type="supporting" color="secondary">{it.label}</Text>
        </HStack>
      ))}
    </HStack>
  );
});

const Intro = memo(function Intro({ view, layoutMode, wiki, onOpen, onDetail }: { view: View; layoutMode: WikiLayoutMode; wiki: Wiki; onOpen: (id: string) => void; onDetail: (n: ReactNode) => void }) {
  const { links, bridgeByPair } = useSubjectLinks(wiki);
  const topConcepts = useMemo(
    () => [...wiki.nodes].filter(n => n.kind === 'concepts').sort((a, b) => b.degree - a.degree).slice(0, 15),
    [wiki],
  );
  const pdfNodes = useMemo(
    () => wiki.nodes.filter(n => n.source === 'pdf'),
    [wiki],
  );
  const sortedLinks = useMemo(() => [...links].sort((a, b) => b.weight - a.weight), [links]);
  const sortedWords = useMemo(
    () => [...wiki.words].sort((a, b) => wiki.byId.get(b.id)!.degree - wiki.byId.get(a.id)!.degree),
    [wiki],
  );

  if (view === 'wiki') {
    return (
      <VStack gap={2}>
        <Heading level={3}>{layoutMode === 'embedding' ? '실제 임베딩 공간 배치' : '위키 전체 연결 (과목 군집)'}</Heading>
        <Text>
          {layoutMode === 'embedding'
            ? `위키 페이지 ${wiki.nodes.length}개의 384차원 multilingual-e5-small 임베딩을 코사인 거리 기반 t-SNE로 2D 투영했습니다. 의미가 비슷한 개념끼리 가까이 모이고, 선은 임베딩 최근접 이웃(유사도 ≥ 0.80)을 잇습니다.`
            : `위키 페이지 ${wiki.nodes.length}개와 페이지 사이 링크 ${wiki.edges.length}개를 과목별 군집으로 그렸습니다. 큰 원일수록 연결이 많은 개념입니다.`}
        </Text>
        <Text type="supporting" color="secondary">
          {layoutMode === 'embedding'
            ? '오른쪽 상단 토글로 기존 "과목 군집 배치"와 비교해 볼 수 있습니다. 색은 그 페이지를 다룬 과목의 학년이며, 새로 추가한 PDF 요약은 노란색 노드로 표시됩니다.'
            : '노드는 과목별 군집(회색 영역)으로 모여 있습니다. 여러 과목에 걸친 개념은 그 과목들 사이 가운데에 놓여 군집을 잇는 다리가 됩니다.'}
        </Text>
        {pdfNodes.length > 0 && (
          <VStack gap={1}>
            <Heading level={4}>추가된 PDF 자료요약 ({pdfNodes.length}개 · 노란색 노드)</Heading>
            <Table data={pdfNodes} idKey="id" density="compact" hasHover columns={[
              { key: 'title', header: '요약 문서', renderCell: n => <PageLink wiki={wiki} id={n.id} onOpen={onOpen} /> },
              { key: 'summaryFile', header: '파일', renderCell: n => n.summaryFile ?? '-' },
              { key: 'degree', header: '연결', align: 'end' },
            ]} />
          </VStack>
        )}
        <Heading level={4}>연결이 많은 개념</Heading>
        <Table data={topConcepts} idKey="id" density="compact" hasHover columns={[
          { key: 'title', header: '개념', renderCell: n => <PageLink wiki={wiki} id={n.id} onOpen={onOpen} /> },
          { key: 'degree', header: '연결', align: 'end' },
          { key: 'subjects', header: '과목', renderCell: n => n.subjects.map(wiki.subjectLabel).join(', ') },
        ]} />
      </VStack>
    );
  }
  if (view === 'homonym') {
    return (
      <VStack gap={2}>
        <Heading level={3}>같은 말, 다른 뜻</Heading>
        <Text>용어사전의 동음이의어 {wiki.homonyms.length}개를 중앙 파란 노드(용어) 기준 정n각형(뜻의 수)으로 배치하고, 꼭짓점 사이의 선으로 관계를 표시했습니다.</Text>
        <Text type="supporting" color="secondary">뜻끼리 이은 빨간 실선은 같은 원리(예: 자료구조 스택 ↔ JS Call Stack), 초록 점선은 이름만 같은 경우(예: 자료구조 힙 ↔ 메모리 힙)입니다. 같은 원리 여부는 용어사전 "과목을 넘나드는 같은 원리" 표로 판단합니다.</Text>
        <Heading level={4}>용어 목록</Heading>
        <VStack gap={0.5}>
          {wiki.homonyms.map(t => (
            <Link key={t.term} onClick={() => onDetail(<TermDetail wiki={wiki} term={t} onOpen={onOpen} />)}>{t.term} · 뜻 {t.senses.length}가지</Link>
          ))}
        </VStack>
      </VStack>
    );
  }
  if (view === 'subject') {
    return (
      <VStack gap={2}>
        <Heading level={3}>실제 과목 간 연결</Heading>
        <Text>위키에서 계산한 과목 사이 연결 {links.length}쌍입니다. 선 굵기는 두 과목이 함께 다루는 개념 수와 두 과목 페이지 사이의 링크 수를 더한 값입니다.</Text>
        <Text type="supporting" color="secondary">초록 선은 용어사전 "과목을 넘나드는 같은 원리" 표({wiki.bridges.length}줄)에 정리된 연결입니다.</Text>
        <Heading level={4}>연결이 강한 과목 쌍</Heading>
        <PairTable wiki={wiki} rows={sortedLinks}
          onPick={l => onDetail(<PairDetail wiki={wiki} l={l} bridges={bridgeByPair.get(l.key) ?? []} onOpen={onOpen} />)} />
      </VStack>
    );
  }
  return (
    <VStack gap={2}>
      <Heading level={3}>용어 사전 클라우드</Heading>
      <Text>용어사전 "전체 용어" {wiki.words.length}개입니다. 글자 크기와 색은 그 개념이 위키에서 연결된 수입니다.</Text>
      <Text type="supporting" color="secondary">위의 "과목 강조"로 한 과목의 용어만 밝게 볼 수 있습니다.</Text>
      <Heading level={4}>전체 용어 (표)</Heading>
      <Table data={sortedWords} idKey="id" density="compact" hasHover columns={[
        { key: 'id', header: '용어', renderCell: d => <PageLink wiki={wiki} id={d.id} onOpen={onOpen} /> },
        { key: 'deg', header: '연결', align: 'end', renderCell: d => wiki.byId.get(d.id)!.degree },
        { key: 'courses', header: '과목' },
      ]} />
    </VStack>
  );
});

type StatusHandle = { set: (s: string | null) => void };

/** 상태 문구를 Explorer와 분리해 호버·줌 시 다른 컴포넌트가 재렌더되지 않게 한다 */
const StatusBar = memo(forwardRef<StatusHandle, {
  hint: string;
  isPanelOpen: boolean;
  onOpenPanel: () => void;
  showLayoutToggle: boolean;
  layoutMode: WikiLayoutMode;
  onLayoutModeChange: (m: WikiLayoutMode) => void;
  showCloudToggle: boolean;
  cloudMode: CloudViewMode;
  onCloudModeChange: (m: CloudViewMode) => void;
}>(
  function StatusBar({
    hint,
    isPanelOpen,
    onOpenPanel,
    showLayoutToggle,
    layoutMode,
    onLayoutModeChange,
    showCloudToggle,
    cloudMode,
    onCloudModeChange,
  }, ref) {
    const [status, setStatus] = useState<string | null>(null);
    useImperativeHandle(ref, () => ({ set: setStatus }), []);
    return (
      <HStack paddingInline={3} paddingBlock={1} vAlign="center" hAlign="between" gap={2} style={{ minHeight: 36, flexShrink: 0 }}>
        <StackItem size="fill" style={{ minWidth: 0, overflow: 'hidden' }}>
          <Text type="supporting" color={status ? 'primary' : 'secondary'} maxLines={1}>{status ?? hint}</Text>
        </StackItem>
        <HStack gap={1} vAlign="center">
          {showLayoutToggle && (
            <>
              <Button label="임베딩 배치" size="sm" variant={layoutMode === 'embedding' ? 'primary' : 'ghost'}
                onClick={() => onLayoutModeChange('embedding')} />
              <Button label="과목 군집" size="sm" variant={layoutMode === 'subject' ? 'primary' : 'ghost'}
                onClick={() => onLayoutModeChange('subject')} />
            </>
          )}
          {showCloudToggle && (
            <>
              <Button label="클라우드" size="sm" variant={cloudMode === 'cloud' ? 'primary' : 'ghost'}
                onClick={() => onCloudModeChange('cloud')} />
              <Button label="빈도 랭킹" size="sm" variant={cloudMode === 'ranking' ? 'primary' : 'ghost'}
                onClick={() => onCloudModeChange('ranking')} />
            </>
          )}
          {!isPanelOpen && (
            <IconButton label="설명 패널 펼치기" tooltip="설명 패널 펼치기" variant="ghost" size="sm"
              icon={<Icon icon="chevronsLeft" />} onClick={onOpenPanel} />
          )}
        </HStack>
      </HStack>
    );
  },
));

const Sidebar = memo(function Sidebar({
  view,
  query,
  subject,
  subjectOptions,
  isNavCollapsed,
  hasWiki,
  onNavCollapsedChange,
  onQueryChange,
  onSearch,
  onSubjectChange,
  onOpenIngest,
  onSwitchView,
}: {
  view: View;
  query: string;
  subject: string | null;
  subjectOptions: { value: string; label: string }[];
  isNavCollapsed: boolean;
  hasWiki: boolean;
  onNavCollapsedChange: (v: boolean) => void;
  onQueryChange: (v: string) => void;
  onSearch: () => void;
  onSubjectChange: (v: string | null) => void;
  onOpenIngest: () => void;
  onSwitchView: (v: string) => void;
}) {
  const collapsible = useMemo(
    () => ({ hasButton: true, buttonLabel: '사이드바 접기/펼치기', isCollapsed: isNavCollapsed, onCollapsedChange: onNavCollapsedChange }),
    [isNavCollapsed, onNavCollapsedChange],
  );
  return (
    <SideNav
      collapsible={collapsible}
      header={<SideNavHeading heading="과목 연결 지도" subheading="LLM Wiki 시각화" />}
      topContent={isNavCollapsed ? undefined : (
        <VStack gap={2}>
          <TextInput label="개념 검색" isLabelHidden type="search" startIcon="search" placeholder="이 화면에서 검색 (Enter)"
            value={query} onChange={onQueryChange} onEnter={onSearch} width="100%" />
          <Selector label="과목 강조" isLabelHidden placeholder="과목 강조: 전체" hasClear hasSearch
            options={subjectOptions} value={subject} onChange={onSubjectChange} width="100%" />
          <Button label="PDF 위키 추가" variant="secondary" size="sm"
            icon={<Icon icon={FilePlus2} size="sm" />} width="100%" isDisabled={!hasWiki} onClick={onOpenIngest} />
        </VStack>
      )}>
      <SideNavSection title="화면">
        {VIEWS.map(v => (
          <SideNavItem key={v.value} label={v.label} icon={v.icon} isSelected={view === v.value} onClick={() => onSwitchView(v.value)} />
        ))}
      </SideNavSection>
    </SideNav>
  );
});

export default function Explorer() {
  const [wiki, setWiki] = useState<Wiki | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<View>('wiki');
  const [layoutMode, setLayoutMode] = useState<WikiLayoutMode>('embedding');
  const [cloudMode, setCloudMode] = useState<CloudViewMode>('cloud');
  const [detail, setDetail] = useState<{ key: string; node: ReactNode } | null>(null);
  const statusRef = useRef<StatusHandle>(null);
  const [query, setQuery] = useState('');
  const [subject, setSubject] = useState<string | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [isPanelOpen, setPanelOpen] = useState(true);
  const [isNavCollapsed, setNavCollapsed] = useState(false);
  const [searchReq, setSearchReq] = useState<SearchRequest | null>(null);
  const searchReqRef = useRef<SearchRequest | null>(null);
  searchReqRef.current = searchReq;

  useEffect(() => { loadWiki().then(setWiki, e => setError(String(e))); }, []);

  const setStatus = useCallback((s: string | null) => { statusRef.current?.set(s); }, []);
  const openPanel = useCallback(() => setPanelOpen(true), []);
  const clearFocus = useCallback(() => setFocusId(null), []);

  // 무언가를 눌러 자세히 볼 때는 접어 둔 패널도 다시 연다 (콜백 참조를 고정해 hover/zoom 시 하위 그래프 재렌더 방지)
  const showDetail = useCallback((node: ReactNode, key = String(Date.now())) => {
    setDetail({ key, node });
    setPanelOpen(true);
  }, []);
  const handleDetail = useCallback((node: ReactNode, key?: string) => showDetail(node, key), [showDetail]);
  const openPage = useCallback((id: string) => {
    if (!wiki?.byId.has(id)) return;
    setView('wiki');
    setFocusId(id);
    showDetail(<PageDetail wiki={wiki} id={id} onOpen={openPage} />, id);
  }, [wiki, showDetail]);
  const reloadWiki = useCallback(async (focusNodeId: string) => {
    const fresh = await loadWiki(true);
    setWiki(fresh);
    setView('wiki');
    setFocusId(focusNodeId);
  }, []);
  const openIngest = useCallback(() => {
    if (!wiki) return;
    showDetail(<PdfIngestPanel wiki={wiki} onOpen={openPage} onReload={reloadWiki} />, 'pdf-ingest');
  }, [wiki, showDetail, openPage, reloadWiki]);
  const switchView = useCallback((v: string) => {
    setView(v as View);
    setDetail(null);
    setFocusId(null);
    statusRef.current?.set(null);
    setSearchReq(null);
  }, []);
  // 검색은 지금 보고 있는 화면에 맡긴다: 화면이 결과를 찾아 그 영역을 확대한다
  const search = useCallback(() => {
    if (query.trim()) setSearchReq({ q: query.trim(), n: Date.now() });
  }, [query]);
  const onSearchDone = useCallback((found: boolean) => {
    if (!found) showDetail(<Text>"{searchReqRef.current?.q}"에 맞는 항목이 이 화면에 없습니다.</Text>);
  }, [showDetail]);

  const subjectOptions = useMemo(
    () => (wiki?.subjects ?? []).map(s => ({ value: s.id, label: `${s.label} (${s.semester})` })), [wiki]);

  const viewProps = useMemo(() => wiki && ({
    wiki,
    onOpen: openPage,
    onDetail: handleDetail,
    onStatus: setStatus,
    subject: subject ?? '',
    focusId,
    search: searchReq,
    onSearchDone,
  }), [wiki, openPage, handleDetail, setStatus, subject, focusId, searchReq, onSearchDone]);

  if (error) return <Text>데이터를 불러오지 못했습니다: {error}. 먼저 npm run data를 실행하세요.</Text>;

  return (
    <Layout
      start={
        <Sidebar
          view={view}
          query={query}
          subject={subject}
          subjectOptions={subjectOptions}
          isNavCollapsed={isNavCollapsed}
          hasWiki={!!wiki}
          onNavCollapsedChange={setNavCollapsed}
          onQueryChange={setQuery}
          onSearch={search}
          onSubjectChange={setSubject}
          onOpenIngest={openIngest}
          onSwitchView={switchView}
        />
      }
      content={
        <LayoutContent padding={0} isScrollable={false} role="main">
          <VStack height="100%">
            <StatusBar
              ref={statusRef}
              hint={HINT[view]}
              isPanelOpen={isPanelOpen}
              onOpenPanel={openPanel}
              showLayoutToggle={view === 'wiki'}
              layoutMode={layoutMode}
              onLayoutModeChange={setLayoutMode}
              showCloudToggle={view === 'cloud'}
              cloudMode={cloudMode}
              onCloudModeChange={setCloudMode}
            />
            <StackItem size="fill" style={{ minHeight: 0, overflow: 'hidden' }}>
              {viewProps && view === 'wiki' && <WikiGraph {...viewProps} layoutMode={layoutMode} onClearFocus={clearFocus} />}
              {viewProps && view === 'homonym' && <HomonymGraph {...viewProps} />}
              {viewProps && view === 'subject' && <SubjectMap {...viewProps} />}
              {viewProps && view === 'cloud' && <WordCloud {...viewProps} cloudMode={cloudMode} />}
            </StackItem>
            <Legend items={LEGEND_BY_VIEW[view]} />
            {wiki && <AskBar wiki={wiki} onOpen={openPage} onDetail={handleDetail} onReload={reloadWiki} />}
          </VStack>
        </LayoutContent>
      }
      end={isPanelOpen ? (
        <LayoutPanel width={400} hasDivider padding={3} label="자세히">
          <HStack hAlign="end">
            <IconButton label="설명 패널 접기" tooltip="설명 패널 접기" variant="ghost" size="sm"
              icon={<Icon icon="chevronsRight" />} onClick={() => setPanelOpen(false)} />
          </HStack>
          {wiki && (
            <StackItem key={detail?.key ?? 'intro-' + view}>
              {detail?.node ?? <Intro view={view} layoutMode={layoutMode} wiki={wiki} onOpen={openPage} onDetail={handleDetail} />}
            </StackItem>
          )}
        </LayoutPanel>
      ) : undefined}
    />
  );
}
