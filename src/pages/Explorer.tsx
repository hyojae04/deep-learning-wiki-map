import { forwardRef, memo, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState, type ComponentType, type ReactNode, type SVGProps } from 'react';
import { BookOpen, Circle, FilePlus2, FolderOpen, KeyRound, Network, Orbit, SlidersHorizontal } from 'lucide-react';
import { Layout, LayoutContent, LayoutPanel } from '@astryxdesign/core/Layout';
import { SideNav, SideNavHeading, SideNavItem, SideNavSection } from '@astryxdesign/core/SideNav';
import { Button } from '@astryxdesign/core/Button';
import { CheckboxInput } from '@astryxdesign/core/CheckboxInput';
import { Dialog } from '@astryxdesign/core/Dialog';
import { Divider } from '@astryxdesign/core/Divider';
import { IconButton } from '@astryxdesign/core/IconButton';
import { Icon } from '@astryxdesign/core/Icon';
import { HStack } from '@astryxdesign/core/HStack';
import { VStack } from '@astryxdesign/core/VStack';
import { StackItem } from '@astryxdesign/core/Stack';
import { Heading } from '@astryxdesign/core/Heading';
import { Text } from '@astryxdesign/core/Text';
import { Link } from '@astryxdesign/core/Link';
import { MultiSelector } from '@astryxdesign/core/MultiSelector';
import { Popover } from '@astryxdesign/core/Popover';
import { Table } from '@astryxdesign/core/Table';
import { TextInput } from '@astryxdesign/core/TextInput';
import { Selector } from '@astryxdesign/core/Selector';
import { COLOR, YEAR_COLOR, loadWiki, type Wiki } from '../lib/data';
import {
  DEFAULT_MODEL,
  MODEL_OPTIONS,
  getStoredApiKey,
  getStoredModel,
  setStoredApiKey,
  setStoredModel,
} from '../lib/apiKey';
import WikiGraph, { DEFAULT_WIKI_FILTERS, type WikiGraphFilters, type WikiLayoutMode } from '../views/WikiGraph';
import { HOMONYM_COLOR, REL_COLOR } from '../views/HomonymGraph';
import SubjectMap, { PairDetail, PairTable, useSubjectLinks } from '../views/SubjectMap';
import GlossaryView from '../views/GlossaryView';
import { PageDetail, PageLink, TermDetail } from '../views/panels';
import type { SearchRequest } from '../views/types';
import AskBar, { type AskBarHandle, type RagHit } from '../views/AskBar';
import PdfIngestPanel from '../views/PdfIngest';

type View = 'wiki' | 'subject' | 'glossary';

const VIEWS: { value: View; label: string; icon: ComponentType<SVGProps<SVGSVGElement>> }[] = [
  { value: 'wiki', label: '위키 전체', icon: Network },
  { value: 'subject', label: '과목 연결', icon: Orbit },
  { value: 'glossary', label: '용어사전', icon: BookOpen },
];

const HINT: Record<View, string> = {
  wiki: '드래그·휠로 이동/확대 · 노드에 올리면 이웃 강조 · 누르면 본문',
  subject: '선이나 과목에 올리면 강조 · 누르면 자세히',
  glossary: '좌측에서 용어를 검색·정렬해 선택 · 동음이의어는 우측 정n각형(Kₙ)과 뜻 대조표로 비교',
};

const LEGEND_BY_VIEW: Record<View, { color: string; label: string; ring?: boolean }[]> = {
  wiki: [{ color: YEAR_COLOR['1'], label: '1학년 과목' }, { color: YEAR_COLOR['2'], label: '2학년 과목' },
  { color: YEAR_COLOR.both, label: '1·2학년 모두' }, { color: COLOR.ragHit, label: 'RAG 검색 근거 / PDF 요약' },
  { color: COLOR.textMuted, label: '속이 빈 원 = 강의 노트', ring: true },
  { color: COLOR.textMuted, label: '찬 원 = 개념' }],
  subject: [{ color: COLOR.c1, label: '1학년 과목' }, { color: COLOR.c2, label: '2학년 과목' },
  { color: COLOR.c3, label: '용어사전에 정리된 원리 연결' }, { color: COLOR.edgeStrong, label: '회색 선 굵기 = 공유 개념 + 교차 링크 수' }],
  glossary: [{ color: HOMONYM_COLOR.sense, label: '분야별 뜻 (꼭짓점)' },
  { color: REL_COLOR.same, label: '빨간 실선 = 같은 원리' }, { color: REL_COLOR.name, label: '초록 점선 = 이름만 같음' }],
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

  if (view === 'wiki') {
    return (
      <VStack gap={2}>
        <Heading level={3}>{layoutMode === 'embedding' ? '실제 임베딩 공간 배치' : '위키 전체 연결 (과목 군집)'}</Heading>
        <Text>
          {layoutMode === 'embedding'
            ? `위키 페이지 ${wiki.nodes.length}개의 1,024차원 nlpai-lab/KURE-v1 임베딩을 코사인 거리 기반 t-SNE로 2D 투영했습니다. 의미가 비슷한 개념끼리 가까이 모이고, 선은 임베딩 최근접 이웃(유사도 ≥ 0.62)을 잇습니다.`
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
      <Heading level={3}>통합 용어사전</Heading>
      <Text>전체 용어 {wiki.words.length}개와 동음이의어 {wiki.homonyms.length}개를 2단 사전으로 통합했습니다. 좌측에서 검색·정렬해 고르면 우측에서 정의, 정n각형(Kₙ) 의미 비교, 근거 페이지를 바로 확인할 수 있습니다.</Text>
      <Text type="supporting" color="secondary">빨간 실선은 같은 원리로 이어진 뜻, 초록 점선은 이름만 같은 뜻입니다.</Text>
      <Heading level={4}>동음이의어 바로 보기 ({wiki.homonyms.length}개)</Heading>
      <VStack gap={0.5}>
        {wiki.homonyms.map(t => (
          <Link key={t.term} onClick={() => onDetail(<TermDetail wiki={wiki} term={t} onOpen={onOpen} />)}>{t.term} · 뜻 {t.senses.length}가지</Link>
        ))}
      </VStack>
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
}>(
  function StatusBar({
    hint,
    isPanelOpen,
    onOpenPanel,
    showLayoutToggle,
    layoutMode,
    onLayoutModeChange,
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
  hasCustomKey,
  onNavCollapsedChange,
  onQueryChange,
  onSearch,
  onSubjectChange,
  onOpenIngest,
  onOpenApiKey,
  onOpenFolder,
  onSwitchView,
}: {
  view: View;
  query: string;
  subject: string | null;
  subjectOptions: { value: string; label: string }[];
  isNavCollapsed: boolean;
  hasWiki: boolean;
  hasCustomKey: boolean;
  onNavCollapsedChange: (v: boolean) => void;
  onQueryChange: (v: string) => void;
  onSearch: () => void;
  onSubjectChange: (v: string | null) => void;
  onOpenIngest: () => void;
  onOpenApiKey: () => void;
  onOpenFolder: () => void;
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
          <Button
            label={hasCustomKey ? '개인 API 키 사용 중' : 'API 키 설정'}
            variant={hasCustomKey ? 'primary' : 'ghost'}
            size="sm"
            icon={<Icon icon={KeyRound} size="sm" />}
            width="100%"
            onClick={onOpenApiKey}
          />
          <Button
            label="위키 폴더 관리"
            variant="ghost"
            size="sm"
            icon={<Icon icon={FolderOpen} size="sm" />}
            width="100%"
            onClick={onOpenFolder}
          />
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
  const [graphFilters, setGraphFilters] = useState<WikiGraphFilters>(DEFAULT_WIKI_FILTERS);
  const [detail, setDetail] = useState<{ key: string; node: ReactNode } | null>(null);
  const statusRef = useRef<StatusHandle>(null);
  const [query, setQuery] = useState('');
  const [subject, setSubject] = useState<string | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [ragHits, setRagHits] = useState<RagHit[]>([]);
  const [ragTurnCount, setRagTurnCount] = useState(0);
  const askBarRef = useRef<AskBarHandle>(null);
  const [isPanelOpen, setPanelOpen] = useState(true);
  const [isNavCollapsed, setNavCollapsed] = useState(false);
  const [apiKeyOpen, setApiKeyOpen] = useState(false);
  const [apiKeyDraft, setApiKeyDraft] = useState('');
  const [modelDraft, setModelDraft] = useState<string>(DEFAULT_MODEL);
  const [hasCustomKey, setHasCustomKey] = useState(() => Boolean(getStoredApiKey()));
  const [folderOpen, setFolderOpen] = useState(false);
  const [folderDraft, setFolderDraft] = useState('');
  const [defaultFolder, setDefaultFolder] = useState('');
  const [folderMdCount, setFolderMdCount] = useState<number | null>(null);
  const [folderBusy, setFolderBusy] = useState(false);
  const [folderPicking, setFolderPicking] = useState(false);
  const [folderError, setFolderError] = useState<string | null>(null);
  const [searchReq, setSearchReq] = useState<SearchRequest | null>(null);
  const searchReqRef = useRef<SearchRequest | null>(null);
  searchReqRef.current = searchReq;

  useEffect(() => { loadWiki().then(setWiki, e => setError(String(e))); }, []);

  const setStatus = useCallback((s: string | null) => { statusRef.current?.set(s); }, []);
  const openPanel = useCallback(() => setPanelOpen(true), []);
  const clearDetail = useCallback(() => setDetail(null), []);
  const clearFocus = useCallback(() => { setFocusId(null); setRagHits([]); }, []);
  const handleRagHits = useCallback((hits: RagHit[]) => {
    setRagHits(hits);
    if (hits.length > 0) setView('wiki');
  }, []);

  // 무언가를 눌러 자세히 볼 때는 접어 둔 패널도 다시 연다 (콜백 참조를 고정해 hover/zoom 시 하위 그래프 재렌더 방지)
  const showDetail = useCallback((node: ReactNode, key = String(Date.now())) => {
    setDetail({ key, node });
    setPanelOpen(true);
  }, []);
  const handleDetail = useCallback((node: ReactNode, key?: string) => showDetail(node, key), [showDetail]);
  const handleDeleted = useCallback(async (_deletedId: string, title: string, deletedFiles: string[]) => {
    const fresh = await loadWiki(true);
    setWiki(fresh);
    setFocusId(null);
    showDetail(
      <VStack gap={2}>
        <Heading level={3}>문서 삭제 완료</Heading>
        <Text>"{title}" 문서를 그래프·RAG 색인 및 로컬에서 삭제했습니다.</Text>
        {deletedFiles.length > 0 && (
          <VStack gap={0.5}>
            <Text type="supporting" color="secondary">삭제된 로컬 파일 ({deletedFiles.length}개):</Text>
            {deletedFiles.map(f => (
              <Text key={f} type="supporting" color="secondary">• {f}</Text>
            ))}
          </VStack>
        )}
      </VStack>,
      `deleted-${Date.now()}`,
    );
  }, [showDetail]);
  const openPage = useCallback((id: string) => {
    if (!wiki?.byId.has(id)) return;
    setView('wiki');
    setFocusId(id);
    showDetail(<PageDetail wiki={wiki} id={id} onOpen={openPage} onDeleted={handleDeleted} />, id);
  }, [wiki, showDetail, handleDeleted]);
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
    const next = v as View;
    setView(next);
    setDetail(null);
    setFocusId(null);
    statusRef.current?.set(null);
    setSearchReq(null);
    // 2단 용어사전은 자체 상세 영역이 있으므로 우측 설명 패널을 기본으로 접어 넓은 작업 공간을 확보한다
    setPanelOpen(next !== 'glossary');
  }, []);
  // 검색은 지금 보고 있는 화면에 맡긴다: 화면이 결과를 찾아 그 영역을 확대한다
  const search = useCallback(() => {
    if (query.trim()) setSearchReq({ q: query.trim(), n: Date.now() });
  }, [query]);
  const onSearchDone = useCallback((found: boolean) => {
    if (!found) showDetail(<Text>"{searchReqRef.current?.q}"에 맞는 항목이 이 화면에 없습니다.</Text>);
  }, [showDetail]);

  const openApiKeyModal = useCallback(() => {
    setApiKeyDraft(getStoredApiKey());
    setModelDraft(getStoredModel());
    setApiKeyOpen(true);
  }, []);
  const saveApiKeySettings = useCallback(() => {
    setStoredApiKey(apiKeyDraft);
    setStoredModel(modelDraft);
    setHasCustomKey(Boolean(apiKeyDraft.trim()));
    setApiKeyOpen(false);
  }, [apiKeyDraft, modelDraft]);
  const clearApiKeySettings = useCallback(() => {
    setApiKeyDraft('');
    setModelDraft(DEFAULT_MODEL);
    setStoredApiKey('');
    setStoredModel(DEFAULT_MODEL);
    setHasCustomKey(false);
  }, []);

  const openFolderModal = useCallback(async () => {
    setFolderOpen(true);
    setFolderError(null);
    try {
      const r = await fetch('/api/workspace');
      if (!r.ok) throw new Error(`서버 응답 ${r.status}`);
      const info = await r.json();
      setFolderDraft(info.wikiDir ?? '');
      setDefaultFolder(info.defaultDir ?? '');
      setFolderMdCount(typeof info.mdCount === 'number' ? info.mdCount : null);
    } catch (e) {
      setFolderError(`현재 폴더 정보를 불러오지 못했습니다 (${String(e)}).`);
    }
  }, []);

  const pickFolderNative = useCallback(async () => {
    if (folderPicking || folderBusy) return;
    setFolderPicking(true);
    setFolderError(null);
    try {
      const r = await fetch('/api/workspace/pick', { method: 'POST' });
      const payload = await r.json();
      if (!r.ok) throw new Error(payload?.detail || `서버 응답 ${r.status}`);
      if (!payload.cancelled && payload.wikiDir) {
        setFolderDraft(payload.wikiDir);
        setFolderMdCount(typeof payload.mdCount === 'number' ? payload.mdCount : null);
      }
    } catch (e) {
      setFolderError(`폴더 선택 실패: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setFolderPicking(false);
    }
  }, [folderPicking, folderBusy]);

  const applyFolderSelection = useCallback(async () => {
    const dir = folderDraft.trim();
    if (!dir || folderBusy) return;
    setFolderBusy(true);
    setFolderError(null);
    try {
      const r = await fetch('/api/workspace/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ wikiDir: dir }),
      });
      const payload = await r.json();
      if (!r.ok) throw new Error(payload?.detail || `서버 응답 ${r.status}`);
      const fresh = await loadWiki(true);
      setWiki(fresh);
      setFocusId(null);
      setFolderOpen(false);
      showDetail(
        <VStack gap={2}>
          <Heading level={3}>위키 폴더 변경 완료</Heading>
          <Text>"{payload.wikiDir}" 폴더를 불러와 그래프와 RAG 색인을 갱신했습니다.</Text>
          <Text type="supporting" color="secondary">
            문서 {payload.nodes}개 · 링크 {payload.edges}개 · RAG 청크 {payload.chunks}개
          </Text>
        </VStack>,
        `workspace-${Date.now()}`,
      );
    } catch (e) {
      setFolderError(`폴더 적용 실패: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setFolderBusy(false);
    }
  }, [folderDraft, folderBusy, showDetail]);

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
    <>
      <Layout
        start={
          <Sidebar
            view={view}
            query={query}
            subject={subject}
            subjectOptions={subjectOptions}
            isNavCollapsed={isNavCollapsed}
            hasWiki={!!wiki}
            hasCustomKey={hasCustomKey}
            onNavCollapsedChange={setNavCollapsed}
            onQueryChange={setQuery}
            onSearch={search}
            onSubjectChange={setSubject}
            onOpenIngest={openIngest}
            onOpenApiKey={openApiKeyModal}
            onOpenFolder={openFolderModal}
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
              />
              {/* contain: 용어사전 표가 자연 너비를 약 1,000,000px로 보고해 사이드바·패널을 0으로 밀어내던 문제 차단 */}
              <StackItem size="fill" style={{ minHeight: 0, overflow: 'hidden', contain: 'inline-size' }}>
                {viewProps && view === 'wiki' && (
                  <WikiGraph {...viewProps} layoutMode={layoutMode} filters={graphFilters} ragHits={ragHits} onClearFocus={clearFocus} />
                )}
                {viewProps && view === 'subject' && <SubjectMap {...viewProps} />}
                {viewProps && view === 'glossary' && <GlossaryView {...viewProps} />}
              </StackItem>
              <HStack hAlign="between" vAlign="center" gap={2} paddingInline={3} wrap="wrap" style={{ flexShrink: 0 }}>
                <Legend items={LEGEND_BY_VIEW[view]} />
                {view === 'wiki' && (
                  <HStack gap={1.5} vAlign="center" wrap="wrap">
                    <Popover
                      label="그래프 표시 필터"
                      placement="above"
                      alignment="end"
                      width={260}
                      padding={3}
                      content={
                        <VStack gap={2}>
                          <HStack hAlign="between" vAlign="center">
                            <Text weight="semibold">표시 항목</Text>
                            <Button
                              label="초기화"
                              size="sm"
                              variant="ghost"
                              onClick={() => setGraphFilters(DEFAULT_WIKI_FILTERS)}
                            />
                          </HStack>
                          <VStack gap={1}>
                            <Text type="supporting" color="secondary">문서 유형</Text>
                            <HStack gap={3} wrap="wrap">
                              <CheckboxInput
                                label="개념"
                                size="sm"
                                value={graphFilters.showConcepts}
                                onChange={checked => setGraphFilters(f => ({ ...f, showConcepts: checked }))}
                              />
                              <CheckboxInput
                                label="강의 노트"
                                size="sm"
                                value={graphFilters.showCourses}
                                onChange={checked => setGraphFilters(f => ({ ...f, showCourses: checked }))}
                              />
                            </HStack>
                          </VStack>
                          <Divider />
                          <VStack gap={1}>
                            <Text type="supporting" color="secondary">학년</Text>
                            <HStack gap={3} wrap="wrap">
                              <CheckboxInput
                                label="1학년"
                                size="sm"
                                value={graphFilters.showYear1}
                                onChange={checked => setGraphFilters(f => ({ ...f, showYear1: checked }))}
                              />
                              <CheckboxInput
                                label="2학년"
                                size="sm"
                                value={graphFilters.showYear2}
                                onChange={checked => setGraphFilters(f => ({ ...f, showYear2: checked }))}
                              />
                              <CheckboxInput
                                label="공통"
                                size="sm"
                                value={graphFilters.showBoth}
                                onChange={checked => setGraphFilters(f => ({ ...f, showBoth: checked }))}
                              />
                            </HStack>
                          </VStack>
                          <Divider />
                          <VStack gap={1}>
                            <Text type="supporting" color="secondary">영역 · 특수 필터</Text>
                            <CheckboxInput
                              label="과목 범위 (군집 영역)"
                              size="sm"
                              value={graphFilters.showClusters}
                              onChange={checked => setGraphFilters(f => ({ ...f, showClusters: checked }))}
                            />
                            <CheckboxInput
                              label="동음이의어 노드만 보기"
                              size="sm"
                              value={graphFilters.onlyHomonyms}
                              onChange={checked => setGraphFilters(f => ({ ...f, onlyHomonyms: checked }))}
                            />
                          </VStack>
                        </VStack>
                      }
                    >
                      <Button
                        label={
                          [
                            !graphFilters.showConcepts,
                            !graphFilters.showCourses,
                            !graphFilters.showYear1,
                            !graphFilters.showYear2,
                            !graphFilters.showBoth,
                            !graphFilters.showClusters,
                            graphFilters.onlyHomonyms,
                          ].some(Boolean)
                            ? '표시 필터 (적용 중)'
                            : '표시 필터'
                        }
                        size="sm"
                        variant="secondary"
                        icon={<Icon icon={SlidersHorizontal} size="sm" />}
                      />
                    </Popover>
                    <MultiSelector
                      label="세부 과목 선택"
                      isLabelHidden
                      size="sm"
                      variant="secondary"
                      placeholder="세부 과목: 전체"
                      searchPlaceholder="과목 검색..."
                      selectAllLabel="전체 과목 선택"
                      hasSearch
                      hasSelectAll
                      hasClear
                      options={subjectOptions}
                      value={graphFilters.selectedSubjects}
                      onChange={vals => setGraphFilters(f => ({ ...f, selectedSubjects: vals }))}
                      formatValue={items => (items.length ? `세부 과목 (${items.length})` : '세부 과목: 전체')}
                      width={180}
                    />
                  </HStack>
                )}
              </HStack>
              {wiki && (
                <AskBar
                  ref={askBarRef}
                  wiki={wiki}
                  onOpen={openPage}
                  onDetail={handleDetail}
                  onClearDetail={clearDetail}
                  onRagHits={handleRagHits}
                  onSessionCount={setRagTurnCount}
                />
              )}
            </VStack>
          </LayoutContent>
        }
        end={
          isPanelOpen ? (
            <LayoutPanel width={400} hasDivider padding={3} label="자세히">
              <HStack hAlign={ragTurnCount > 0 && detail?.key !== 'rag-session' ? 'between' : 'end'} vAlign="center">
                {ragTurnCount > 0 && detail?.key !== 'rag-session' && (
                  <Button
                    label={`← RAG 대화 (${ragTurnCount})`}
                    size="sm"
                    variant="ghost"
                    onClick={() => askBarRef.current?.openSession()}
                  />
                )}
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
      <Dialog
        isOpen={apiKeyOpen}
        aria-label="개인 OpenAI API 키 설정"
        onOpenChange={setApiKeyOpen}
        width={440}
        padding={4}
        purpose="form"
      >
        <VStack gap={3}>
          <Heading level={3}>개인 OpenAI API 키 설정</Heading>
          <Text type="supporting" color="secondary">
            입력한 키는 이 브라우저(localStorage)에만 저장되며, RAG 답변·PDF 정리·질의 위키 생성 요청 시에만 로컬 서버를 거쳐 OpenAI API로 전달됩니다. 비워 두면 서버 .env 기본값을 사용합니다.
          </Text>
          <TextInput
            label="OpenAI API Key"
            type="password"
            placeholder="sk-..."
            value={apiKeyDraft}
            onChange={setApiKeyDraft}
            onEnter={saveApiKeySettings}
            width="100%"
          />
          <Selector
            label="사용할 모델"
            options={MODEL_OPTIONS}
            value={modelDraft}
            onChange={v => { if (v) setModelDraft(v); }}
            width="100%"
          />
          <HStack gap={2} hAlign="between" vAlign="center">
            <Button
              label="초기화"
              variant="ghost"
              size="sm"
              isDisabled={!apiKeyDraft && !hasCustomKey}
              onClick={clearApiKeySettings}
            />
            <HStack gap={1.5}>
              <Button label="취소" variant="ghost" onClick={() => setApiKeyOpen(false)} />
              <Button label="저장" variant="primary" onClick={saveApiKeySettings} />
            </HStack>
          </HStack>
        </VStack>
      </Dialog>
      <Dialog
        isOpen={folderOpen}
        aria-label="위키 로컬 폴더 관리"
        onOpenChange={open => { if (!open && !folderBusy) setFolderOpen(false); }}
        width={500}
        padding={4}
        purpose="form"
      >
        <VStack gap={3}>
          <Heading level={3}>위키 로컬 폴더 관리</Heading>
          <Text type="supporting" color="secondary">
            마크다운(.md) 문서가 들어 있는 로컬 폴더를 선택하면, 해당 폴더를 기준으로 그래프·용어사전·RAG 색인을 자동으로 갱신합니다. 웹에서 문서를 추가하거나 삭제할 때도 이 폴더에 동기화됩니다.
          </Text>
          <HStack gap={1.5} vAlign="end">
            <StackItem size="fill">
              <TextInput
                label="위키 폴더 경로"
                placeholder="로컬 위키 폴더 경로 (예: ./wiki)"
                value={folderDraft}
                onChange={setFolderDraft}
                isDisabled={folderBusy}
                width="100%"
              />
            </StackItem>
            <Button
              label={folderPicking ? '선택 중…' : '폴더 찾아보기'}
              variant="secondary"
              isLoading={folderPicking}
              isDisabled={folderBusy}
              onClick={pickFolderNative}
            />
          </HStack>
          {folderMdCount !== null && (
            <Text type="supporting" color="secondary">
              감지된 마크다운 문서: {folderMdCount}개
            </Text>
          )}
          {folderError && <Text type="supporting" color="accent">{folderError}</Text>}
          <HStack gap={2} hAlign="between" vAlign="center">
            <Button
              label="기본 폴더로"
              variant="ghost"
              size="sm"
              isDisabled={folderBusy || !defaultFolder || folderDraft === defaultFolder}
              onClick={() => setFolderDraft(defaultFolder)}
            />
            <HStack gap={1.5}>
              <Button label="취소" variant="ghost" isDisabled={folderBusy} onClick={() => setFolderOpen(false)} />
              <Button
                label={folderBusy ? '폴더 적용 및 재색인 중…' : '폴더 적용 및 재색인'}
                variant="primary"
                isLoading={folderBusy}
                isDisabled={!folderDraft.trim()}
                onClick={applyFolderSelection}
              />
            </HStack>
          </HStack>
        </VStack>
      </Dialog>
    </>
  );
}
