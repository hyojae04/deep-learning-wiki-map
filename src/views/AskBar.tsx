import {memo, useState, type ReactNode} from 'react';
import {FilePlus2} from 'lucide-react';
import {Button} from '@astryxdesign/core/Button';
import {ChatComposer} from '@astryxdesign/core/Chat';
import {Dialog} from '@astryxdesign/core/Dialog';
import {Heading} from '@astryxdesign/core/Heading';
import {HStack} from '@astryxdesign/core/HStack';
import {Icon} from '@astryxdesign/core/Icon';
import {Link} from '@astryxdesign/core/Link';
import {Markdown} from '@astryxdesign/core/Markdown';
import {Selector} from '@astryxdesign/core/Selector';
import {Table, pixel} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {VStack} from '@astryxdesign/core/VStack';
import type {Wiki, WikiNode} from '../lib/data';
import {apiAuthHeaders} from '../lib/apiKey';
import {WikiMarkdown} from './panels';

type Source = {id: string; title: string; page: string; section: string; score: number; via: string; text: string};
type Answer = {answer: string | null; note?: string; model?: string; sources: Source[]; streaming?: boolean; missingInWiki?: boolean};
type RelatedItem = {id: string; title: string; score: number; via: string};
type QueryIngestResult = {
  node: WikiNode;
  linkedIds: string[];
  edgesAdded: number;
  chunksAdded: number;
  markdown: string;
  related: RelatedItem[];
  usedLlm: boolean;
  note?: string | null;
};

function AnswerPanel({
  wiki,
  q,
  res,
  onOpen,
  onRequestAddWiki,
}: {
  wiki: Wiki;
  q: string;
  res: Answer;
  onOpen: (id: string) => void;
  onRequestAddWiki: (question: string) => void;
}) {
  const rows = res.sources.map((s, i) => ({...s, n: i + 1}));
  return (
    <VStack gap={2}>
      <Text type="supporting" color="secondary">
        RAG 질문 · 위키 검색{res.model ? ` · ${res.model}` : ''}{res.streaming ? ' · 생성 중…' : ''}
      </Text>
      <Heading level={3}>{q}</Heading>
      {res.answer
        ? <Markdown density="compact" contentWidth="100%">{res.answer}</Markdown>
        : <Text color="secondary">{res.note ?? (res.streaming ? '답변을 생성하는 중…' : '')}</Text>}
      {!res.streaming && (
        <VStack gap={1}>
          {res.missingInWiki && (
            <Text type="supporting" color="secondary">
              기존 위키에 충분한 근거가 없는 주제입니다. 새 위키 문서로 정리해 그래프에 연결할 수 있습니다.
            </Text>
          )}
          <Button
            label="이 질의로 새 위키 추가"
            variant={res.missingInWiki ? 'primary' : 'secondary'}
            size="sm"
            icon={<Icon icon={FilePlus2} size="sm" />}
            onClick={() => onRequestAddWiki(q)}
          />
        </VStack>
      )}
      <Heading level={4}>근거 ({rows.length})</Heading>
      <Table data={rows} idKey="n" density="compact" verticalAlign="top" columns={[
        {key: 'n', header: '#', width: pixel(32)},
        {key: 'title', header: '근거', renderCell: s => (
          <VStack gap={0.5}>
            {wiki.byId.has(s.page)
              ? <Link onClick={() => onOpen(s.page)}>{s.title}{s.section ? ` › ${s.section}` : ''}</Link>
              : <Text>{s.title}</Text>}
            <Text type="supporting" color="secondary" maxLines={2}>{s.via} · {s.text}</Text>
          </VStack>
        )},
        {key: 'score', header: '유사도', align: 'end', width: pixel(64)},
      ]} />
    </VStack>
  );
}

function CreatedWikiPanel({wiki, res, onOpen}: {wiki: Wiki; res: QueryIngestResult; onOpen: (id: string) => void}) {
  return (
    <VStack gap={2}>
      <Text type="supporting" color="secondary">
        질의 기반 위키 생성 완료 · 연결된 기존 개념 {res.linkedIds.length}개 (+{res.edgesAdded} 엣지) · RAG 색인 +{res.chunksAdded} 청크
      </Text>
      <Heading level={3}>{res.node.title}</Heading>
      {res.note && <Text type="supporting" color="secondary">{res.note}</Text>}
      <Link onClick={() => onOpen(res.node.id)}>그래프에서 새 개념 보기 →</Link>
      {res.related.length > 0 && (
        <VStack gap={1}>
          <Heading level={4}>연결된 기존 개념 ({res.related.length})</Heading>
          <Table
            data={res.related}
            idKey="id"
            density="compact"
            hasHover
            columns={[
              {key: 'title', header: '개념', renderCell: r => <Link onClick={() => onOpen(r.id)}>{r.title}</Link>},
              {key: 'via', header: '근거'},
              {key: 'score', header: '유사도', align: 'end', width: pixel(64)},
            ]}
          />
        </VStack>
      )}
      <Heading level={4}>생성된 위키 본문</Heading>
      <WikiMarkdown wiki={wiki} text={res.markdown} onOpen={onOpen} compact />
    </VStack>
  );
}

/** 화면 아래 RAG 질문창: SSE 스트리밍(/api/ask/stream) + 문서에 없는 질의 시 위키 추가 확인 팝업 제공 */
const AskBar = memo(function AskBar({
  wiki,
  onDetail,
  onOpen,
  onReload,
}: {
  wiki: Wiki;
  onDetail: (n: ReactNode, key?: string) => void;
  onOpen: (id: string) => void;
  onReload: (focusNodeId: string) => Promise<void>;
}) {
  const [draft, setDraft] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // 질의 기반 위키 추가 확인 팝업 상태
  const [pendingQuery, setPendingQuery] = useState<string | null>(null);
  const [customTitle, setCustomTitle] = useState('');
  const [customSubject, setCustomSubject] = useState<string | null>(null);
  const [addingWiki, setAddingWiki] = useState(false);
  const [addError, setAddError] = useState<string | null>(null);

  const subjectOptions = wiki.subjects.map(s => ({value: s.id, label: `${s.label} (${s.semester})`}));

  const openConfirmPopup = (question: string) => {
    setPendingQuery(question);
    setCustomTitle('');
    setCustomSubject(null);
    setAddError(null);
  };

  const confirmAddWiki = async () => {
    if (!pendingQuery || addingWiki) return;
    setAddingWiki(true);
    setAddError(null);
    try {
      const r = await fetch('/api/ingest/query', {
        method: 'POST',
        headers: {'Content-Type': 'application/json', ...apiAuthHeaders()},
        body: JSON.stringify({
          question: pendingQuery,
          title: customTitle.trim(),
          subject: customSubject ?? '',
          kind: 'concepts',
        }),
      });
      const payload = await r.json();
      if (!r.ok) throw new Error(payload?.detail || `서버 응답 ${r.status}`);
      const res = payload as QueryIngestResult;
      setPendingQuery(null);
      await onReload(res.node.id);
      onDetail(<CreatedWikiPanel wiki={wiki} res={res} onOpen={onOpen} />, `created-${res.node.id}`);
    } catch (e) {
      setAddError(`위키 추가에 실패했습니다 (${String(e)}).`);
    } finally {
      setAddingWiki(false);
    }
  };

  const submit = async (value: string) => {
    const q = value.trim();
    if (!q || busy) return;
    const panelKey = `ask-${Date.now()}`;
    setBusy(true);
    setError(null);
    onDetail(<Text color="secondary">"{q}" 근거를 찾는 중…</Text>, panelKey);

    try {
      const r = await fetch('/api/ask/stream', {
        method: 'POST',
        headers: {'Content-Type': 'application/json', ...apiAuthHeaders()},
        body: JSON.stringify({question: q}),
      });
      if (r.status === 404) {
        const fallback = await fetch('/api/ask', {
          method: 'POST',
          headers: {'Content-Type': 'application/json', ...apiAuthHeaders()},
          body: JSON.stringify({question: q}),
        });
        if (!fallback.ok) throw new Error(`서버 응답 ${fallback.status}`);
        const res: Answer = await fallback.json();
        onDetail(<AnswerPanel wiki={wiki} q={q} res={res} onOpen={onOpen} onRequestAddWiki={openConfirmPopup} />, panelKey);
        if (res.missingInWiki) openConfirmPopup(q);
        setDraft('');
        return;
      }
      if (!r.ok || !r.body) throw new Error(`서버 응답 ${r.status}`);

      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let state: Answer = {answer: '', sources: [], streaming: true};
      let raf = 0;

      const flush = () => {
        raf = 0;
        const snapshot = {...state};
        onDetail(<AnswerPanel wiki={wiki} q={q} res={snapshot} onOpen={onOpen} onRequestAddWiki={openConfirmPopup} />, panelKey);
      };
      const scheduleFlush = () => {
        if (!raf) raf = requestAnimationFrame(flush);
      };

      while (true) {
        const {done, value: chunk} = await reader.read();
        if (done) break;
        buf += decoder.decode(chunk, {stream: true});
        let sep = buf.indexOf('\n\n');
        while (sep !== -1) {
          const raw = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          let ev = 'message';
          let dataLine = '';
          for (const line of raw.split('\n')) {
            if (line.startsWith('event:')) ev = line.slice(6).trim();
            else if (line.startsWith('data:')) dataLine += line.slice(5).trim();
          }
          if (dataLine) {
            const payload = JSON.parse(dataLine);
            if (ev === 'sources') {
              state = {...state, sources: payload.sources ?? [], model: payload.model ?? undefined};
              flush();
            } else if (ev === 'delta') {
              state = {...state, answer: (state.answer ?? '') + (payload.text ?? '')};
              scheduleFlush();
            } else if (ev === 'error' || ev === 'done') {
              state = {
                ...state,
                streaming: false,
                answer: state.answer || null,
                note: payload.note ?? state.note,
                missingInWiki: payload.missingInWiki ?? state.missingInWiki,
              };
            }
          }
          sep = buf.indexOf('\n\n');
        }
      }
      if (raf) cancelAnimationFrame(raf);
      state = {...state, streaming: false, answer: state.answer || null};
      flush();
      if (state.missingInWiki) openConfirmPopup(q);
      setDraft('');
    } catch (e) {
      setError(`RAG 서버에 연결하지 못했습니다 (${String(e)}). 'npm run server'를 먼저 실행하세요.`);
      onDetail(<Text color="secondary">질문을 처리하지 못했습니다.</Text>, panelKey);
    } finally {
      setBusy(false);
    }
  };

  return (
    <VStack paddingInline={3} paddingBlock={2}>
      <ChatComposer value={draft} onChange={setDraft} onSubmit={submit} isDisabled={busy} density="compact"
        placeholder="강의 내용을 질문하세요 (위키에 없는 주제도 새 위키로 정리할 수 있습니다)"
        status={error ? {type: 'error', message: error} : undefined} />

      <Dialog
        isOpen={pendingQuery !== null}
        onOpenChange={open => { if (!open && !addingWiki) setPendingQuery(null); }}
        width={440}
        padding={4}
        purpose="form"
      >
        <VStack gap={3}>
          <Heading level={3}>해당 문서에 대해 위키를 추가할까요?</Heading>
          <Text>
            "{pendingQuery}" 주제를 새 위키 문서(한 줄 정의 · 쉬운 비유 · 원리 · 왜 필요한가 · 활용 · 한계 · 관련 개념 · 출처)로 정리하고, 기존 위키 개념과 자동으로 연결합니다.
          </Text>
          <TextInput
            label="위키 제목 (선택)"
            placeholder="비우면 질의 내용으로 자동 생성"
            value={customTitle}
            onChange={setCustomTitle}
            isDisabled={addingWiki}
            width="100%"
          />
          <Selector
            label="과목 (선택)"
            placeholder="비우면 연관 개념에서 자동 추론"
            hasClear
            hasSearch
            options={subjectOptions}
            value={customSubject}
            onChange={setCustomSubject}
            isDisabled={addingWiki}
            width="100%"
          />
          {addError && <Text type="supporting" color="accent">{addError}</Text>}
          <HStack gap={2} hAlign="end">
            <Button
              label="취소"
              variant="ghost"
              isDisabled={addingWiki}
              onClick={() => setPendingQuery(null)}
            />
            <Button
              label={addingWiki ? '위키 생성 및 연결 중…' : '허용 (위키 추가)'}
              variant="primary"
              isLoading={addingWiki}
              onClick={confirmAddWiki}
            />
          </HStack>
        </VStack>
      </Dialog>
    </VStack>
  );
});

export default AskBar;
