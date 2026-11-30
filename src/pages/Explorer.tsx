import {memo, useCallback, useEffect, useMemo, useRef, useState, type ComponentType, type ReactNode, type SVGProps} from 'react';
import {Circle, Cloud, FilePlus2, Network, Orbit, Split} from 'lucide-react';
import {AnimatePresence, motion} from 'motion/react';
import {Layout, LayoutContent, LayoutPanel} from '@astryxdesign/core/Layout';
import {SideNav, SideNavHeading, SideNavItem, SideNavSection} from '@astryxdesign/core/SideNav';
import {Button} from '@astryxdesign/core/Button';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Icon} from '@astryxdesign/core/Icon';
import {HStack} from '@astryxdesign/core/HStack';
import {VStack} from '@astryxdesign/core/VStack';
import {StackItem} from '@astryxdesign/core/Stack';
import {Heading} from '@astryxdesign/core/Heading';
import {Text} from '@astryxdesign/core/Text';
import {Link} from '@astryxdesign/core/Link';
import {Table} from '@astryxdesign/core/Table';
import {TextInput} from '@astryxdesign/core/TextInput';
import {Selector} from '@astryxdesign/core/Selector';
import {COLOR, YEAR_COLOR, loadWiki, type Wiki} from '../lib/data';
import WikiGraph from '../views/WikiGraph';
import HomonymGraph, {HOMONYM_COLOR, REL_COLOR} from '../views/HomonymGraph';
import SubjectMap, {PairDetail, PairTable, useSubjectLinks} from '../views/SubjectMap';
import WordCloud, {CLOUD_STEPS} from '../views/WordCloud';
import {PageDetail, PageLink, TermDetail} from '../views/panels';
import type {SearchRequest} from '../views/types';
import AskBar from '../views/AskBar';
import PdfIngestPanel from '../views/PdfIngest';

type View = 'wiki' | 'homonym' | 'subject' | 'cloud';

const VIEWS: {value: View; label: string; icon: ComponentType<SVGProps<SVGSVGElement>>}[] = [
  {value: 'wiki', label: '위키 전체', icon: Network},
  {value: 'homonym', label: '동음이의어', icon: Split},
  {value: 'subject', label: '과목 연결', icon: Orbit},
  {value: 'cloud', label: '용어 클라우드', icon: Cloud},
];

const HINT: Record<View, string> = {
  wiki: '드래그·휠로 이동/확대 · 노드에 올리면 이웃 강조 · 누르면 본문',
  homonym: '용어에 올리면 분야별 뜻과 근거 페이지가 이어집니다',
  subject: '선이나 과목에 올리면 강조 · 누르면 자세히',
  cloud: '단어에 올리면 한 줄 정의 · 누르면 설명',
};

const LEGEND_BY_VIEW: Record<View, {color: string; label: string; ring?: boolean}[]> = {
  wiki: [{color: YEAR_COLOR['1'], label: '1학년 과목'}, {color: YEAR_COLOR['2'], label: '2학년 과목'},
    {color: YEAR_COLOR.both, label: '1·2학년 모두'}, {color: COLOR.textMuted, label: '속이 빈 원 = 강의 노트', ring: true},
    {color: COLOR.textMuted, label: '찬 원 = 개념'}],
  homonym: [{color: HOMONYM_COLOR.term, label: '용어'}, {color: HOMONYM_COLOR.sense, label: '분야별 뜻'}, {color: HOMONYM_COLOR.page, label: '근거 위키 페이지'},
    {color: REL_COLOR.same, label: '빨간 실선 = 같은 원리'}, {color: REL_COLOR.name, label: '초록 점선 = 이름만 같음'}],
  subject: [{color: COLOR.c1, label: '1학년 과목'}, {color: COLOR.c2, label: '2학년 과목'},
    {color: COLOR.c3, label: '용어사전에 정리된 원리 연결'}, {color: COLOR.edgeStrong, label: '회색 선 굵기 = 공유 개념 + 교차 링크 수'}],
  cloud: [{color: CLOUD_STEPS[0], label: '연결 적음'}, {color: CLOUD_STEPS[2], label: '보통'}, {color: CLOUD_STEPS[3], label: '연결 많음 (글자도 큼)'}],
};

/** 범례: 색 원 + 이름. 색만으로 구분하지 않도록 늘 글자를 붙인다 */
const Legend = memo(function Legend({items}: {items: {color: string; label: string; ring?: boolean}[]}) {
  return (
    <HStack gap={4} wrap="wrap" paddingInline={3} paddingBlock={1.5} vAlign="center">
      {items.map(it => (
        <HStack key={it.label} gap={1} vAlign="center">
          {/* 그래프와 같은 데이터 색을 쓰려고 색만 지정한다 (Astryx Icon의 색 목록에는 데이터 색이 없음) */}
          <Icon icon={Circle} size="sm" fill={it.ring ? 'none' : 'currentColor'} style={{color: it.color}} />
          <Text type="supporting" color="secondary">{it.label}</Text>
        </HStack>
      ))}
    </HStack>
  );
});

const Intro = memo(function Intro({view, wiki, onOpen, onDetail}: {view: View; wiki: Wiki; onOpen: (id: string) => void; onDetail: (n: ReactNode) => void}) {
  const {links, bridgeByPair} = useSubjectLinks(wiki);
  const topConcepts = useMemo(
    () => [...wiki.nodes].filter(n => n.kind === 'concepts').sort((a, b) => b.degree - a.degree).slice(0, 15),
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
        <Heading level={3}>위키 전체 연결</Heading>
        <Text>위키 페이지 {wiki.nodes.length}개와 페이지 사이 링크 {wiki.edges.length}개를 그렸습니다. 큰 원일수록 연결이 많은 개념입니다.</Text>
        <Text type="supporting" color="secondary">노드는 과목별 군집(회색 영역)으로 모여 있습니다. 여러 과목에 걸친 개념은 그 과목들 사이 가운데에 놓여 군집을 잇는 다리가 됩니다. 색은 그 페이지를 다룬 과목의 학년입니다.</Text>
        <Heading level={4}>연결이 많은 개념</Heading>
        <Table data={topConcepts} idKey="id" density="compact" hasHover columns={[
          {key: 'title', header: '개념', renderCell: n => <PageLink wiki={wiki} id={n.id} onOpen={onOpen} />},
          {key: 'degree', header: '연결', align: 'end'},
          {key: 'subjects', header: '과목', renderCell: n => n.subjects.map(wiki.subjectLabel).join(', ')},
        ]} />
      </VStack>
    );
  }
  if (view === 'homonym') {
    return (
      <VStack gap={2}>
        <Heading level={3}>같은 말, 다른 뜻</Heading>
        <Text>용어사전의 동음이의어 {wiki.homonyms.length}개를 용어 → 분야별 뜻 → 근거 페이지 순서로 그렸습니다.</Text>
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
        {key: 'id', header: '용어', renderCell: d => <PageLink wiki={wiki} id={d.id} onOpen={onOpen} />},
        {key: 'deg', header: '연결', align: 'end', renderCell: d => wiki.byId.get(d.id)!.degree},
        {key: 'courses', header: '과목'},
      ]} />
    </VStack>
  );
});

export default function Explorer() {
  const [wiki, setWiki] = useState<Wiki | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<View>('wiki');
  const [detail, setDetail] = useState<{key: string; node: ReactNode} | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [subject, setSubject] = useState<string | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [isPanelOpen, setPanelOpen] = useState(true);
  const [isNavCollapsed, setNavCollapsed] = useState(false);
  const [searchReq, setSearchReq] = useState<SearchRequest | null>(null);
  const searchReqRef = useRef<SearchRequest | null>(null);
  searchReqRef.current = searchReq;

  useEffect(() => { loadWiki().then(setWiki, e => setError(String(e))); }, []);

  // 무언가를 눌러 자세히 볼 때는 접어 둔 패널도 다시 연다 (콜백 참조를 고정해 hover 시 하위 그래프 재렌더 방지)
  const showDetail = useCallback((node: ReactNode, key = String(Date.now())) => {
    setDetail({key, node});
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
    setStatus(null);
    setSearchReq(null);
  }, []);
  // 검색은 지금 보고 있는 화면에 맡긴다: 화면이 결과를 찾아 그 영역을 확대한다
  const search = useCallback(() => {
    if (query.trim()) setSearchReq({q: query.trim(), n: Date.now()});
  }, [query]);
  const onSearchDone = useCallback((found: boolean) => {
    if (!found) showDetail(<Text>"{searchReqRef.current?.q}"에 맞는 항목이 이 화면에 없습니다.</Text>);
  }, [showDetail]);

  const subjectOptions = useMemo(
    () => (wiki?.subjects ?? []).map(s => ({value: s.id, label: `${s.label} (${s.semester})`})), [wiki]);

  const viewProps = useMemo(() => wiki && ({
    wiki,
    onOpen: openPage,
    onDetail: handleDetail,
    onStatus: setStatus,
    subject: subject ?? '',
    focusId,
    search: searchReq,
    onSearchDone,
  }), [wiki, openPage, handleDetail, subject, focusId, searchReq, onSearchDone]);

  if (error) return <Text>데이터를 불러오지 못했습니다: {error}. 먼저 npm run data를 실행하세요.</Text>;

  return (
    <Layout
      start={
        <SideNav
          collapsible={{hasButton: true, buttonLabel: '사이드바 접기/펼치기', isCollapsed: isNavCollapsed, onCollapsedChange: setNavCollapsed}}
          header={<SideNavHeading heading="과목 연결 지도" subheading="LLM Wiki 시각화" />}
          topContent={isNavCollapsed ? undefined : (
            <VStack gap={2}>
              <TextInput label="개념 검색" isLabelHidden type="search" startIcon="search" placeholder="이 화면에서 검색 (Enter)"
                value={query} onChange={setQuery} onEnter={search} width="100%" />
              <Selector label="과목 강조" isLabelHidden placeholder="과목 강조: 전체" hasClear hasSearch
                options={subjectOptions} value={subject} onChange={setSubject} width="100%" />
              <Button label="PDF 위키 추가" variant="secondary" size="sm"
                icon={<Icon icon={FilePlus2} size="sm" />} width="100%" isDisabled={!wiki} onClick={openIngest} />
            </VStack>
          )}>
          <SideNavSection title="화면">
            {VIEWS.map(v => (
              <SideNavItem key={v.value} label={v.label} icon={v.icon} isSelected={view === v.value} onClick={() => switchView(v.value)} />
            ))}
          </SideNavSection>
        </SideNav>
      }
      content={
        <LayoutContent padding={0} isScrollable={false} role="main">
          <VStack height="100%">
            <HStack paddingInline={3} paddingBlock={1} vAlign="center" hAlign="between" gap={2}>
              <Text type="supporting" color={status ? 'primary' : 'secondary'} maxLines={1}>{status ?? HINT[view]}</Text>
              {!isPanelOpen && (
                <IconButton label="설명 패널 펼치기" tooltip="설명 패널 펼치기" variant="ghost" size="sm"
                  icon={<Icon icon="chevronsLeft" />} onClick={() => setPanelOpen(true)} />
              )}
            </HStack>
            {/* 화면을 바꿀 때 이전 그래프가 사라지고 새 그래프가 나타난다 */}
            <AnimatePresence mode="wait">
              <StackItem as={motion.section} key={view} size="fill"
                initial={{opacity: 0}} animate={{opacity: 1}} exit={{opacity: 0}} transition={{duration: 0.15}}>
                {viewProps && view === 'wiki' && <WikiGraph {...viewProps} />}
                {viewProps && view === 'homonym' && <HomonymGraph {...viewProps} />}
                {viewProps && view === 'subject' && <SubjectMap {...viewProps} />}
                {viewProps && view === 'cloud' && <WordCloud {...viewProps} />}
              </StackItem>
            </AnimatePresence>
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
            <AnimatePresence mode="wait">
              <StackItem as={motion.section} key={detail?.key ?? 'intro-' + view}
                initial={{opacity: 0, x: 16}} animate={{opacity: 1, x: 0}} exit={{opacity: 0, x: -16}} transition={{duration: 0.15}}>
                {detail?.node ?? <Intro view={view} wiki={wiki} onOpen={openPage} onDetail={handleDetail} />}
              </StackItem>
            </AnimatePresence>
          )}
        </LayoutPanel>
      ) : undefined}
    />
  );
}
