import {useState, type ReactNode} from 'react';
import {ChatComposer} from '@astryxdesign/core/Chat';
import {Heading} from '@astryxdesign/core/Heading';
import {Link} from '@astryxdesign/core/Link';
import {Markdown} from '@astryxdesign/core/Markdown';
import {Table} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {VStack} from '@astryxdesign/core/VStack';
import type {Wiki} from '../lib/data';

type Source = {id: string; title: string; page: string; section: string; score: number; via: string; text: string};
type Answer = {answer: string | null; note?: string; model?: string; sources: Source[]};

function AnswerPanel({wiki, q, res, onOpen}: {wiki: Wiki; q: string; res: Answer; onOpen: (id: string) => void}) {
  const rows = res.sources.map((s, i) => ({...s, n: i + 1}));
  return (
    <VStack gap={2}>
      <Text type="supporting" color="secondary">RAG 질문 · 위키 검색{res.model ? ` · ${res.model}` : ''}</Text>
      <Heading level={3}>{q}</Heading>
      {res.answer
        ? <Markdown density="compact" contentWidth="100%">{res.answer}</Markdown>
        : <Text color="secondary">{res.note}</Text>}
      <Heading level={4}>근거 ({rows.length})</Heading>
      <Table data={rows} idKey="n" density="compact" verticalAlign="top" columns={[
        {key: 'n', header: '#', width: 32},
        {key: 'title', header: '근거', renderCell: s => (
          <VStack gap={0.5}>
            {wiki.byId.has(s.page)
              ? <Link onClick={() => onOpen(s.page)}>{s.title}{s.section ? ` › ${s.section}` : ''}</Link>
              : <Text>{s.title}</Text>}
            <Text type="supporting" color="secondary" maxLines={2}>{s.via} · {s.text}</Text>
          </VStack>
        )},
        {key: 'score', header: '유사도', align: 'end', width: 64},
      ]} />
    </VStack>
  );
}

/** 화면 아래 RAG 질문창: 질문을 로컬 서버(/api/ask)로 보내고 답과 근거를 오른쪽 패널에 보여 준다 */
export default function AskBar({wiki, onDetail, onOpen}: {wiki: Wiki; onDetail: (n: ReactNode) => void; onOpen: (id: string) => void}) {
  const [draft, setDraft] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (value: string) => {
    const q = value.trim();
    if (!q || busy) return;
    setBusy(true); setError(null);
    onDetail(<Text color="secondary">"{q}" 근거를 찾는 중…</Text>);
    try {
      const r = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: q})});
      if (!r.ok) throw new Error(`서버 응답 ${r.status}`);
      const res: Answer = await r.json();
      onDetail(<AnswerPanel wiki={wiki} q={q} res={res} onOpen={onOpen} />);
      setDraft('');
    } catch (e) {
      setError(`RAG 서버에 연결하지 못했습니다 (${String(e)}). 'npm run server'를 먼저 실행하세요.`);
      onDetail(<Text color="secondary">질문을 처리하지 못했습니다.</Text>);
    } finally {
      setBusy(false);
    }
  };

  return (
    <VStack paddingInline={3} paddingBlock={2}>
      <ChatComposer value={draft} onChange={setDraft} onSubmit={submit} isDisabled={busy} density="compact"
        placeholder="강의 내용을 질문하세요 (예: 자료구조의 스택은 실제로 어디에 쓰여?)"
        status={error ? {type: 'error', message: error} : undefined} />
    </VStack>
  );
}
