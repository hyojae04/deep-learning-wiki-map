import { memo, useState, type ReactNode } from 'react';
import { Button } from '@astryxdesign/core/Button';
import { ChatComposer } from '@astryxdesign/core/Chat';
import { Heading } from '@astryxdesign/core/Heading';
import { HStack } from '@astryxdesign/core/HStack';
import { Link } from '@astryxdesign/core/Link';
import { Markdown } from '@astryxdesign/core/Markdown';
import { Table, pixel } from '@astryxdesign/core/Table';
import { Text } from '@astryxdesign/core/Text';
import { VStack } from '@astryxdesign/core/VStack';
import type { Wiki } from '../lib/data';
import { apiAuthHeaders } from '../lib/apiKey';

export type RagHit = { page: string; rank: number; score: number };
type Source = { id: string; title: string; page: string; section: string; score: number; via: string; text: string };
type Answer = { answer: string | null; note?: string; model?: string; sources: Source[]; streaming?: boolean; missingInWiki?: boolean };

function extractRagHits(wiki: Wiki, sources: Source[]): RagHit[] {
  const seen = new Set<string>();
  const hits: RagHit[] = [];
  for (const s of sources) {
    if (!s.page || seen.has(s.page) || !wiki.byId.has(s.page)) continue;
    seen.add(s.page);
    hits.push({ page: s.page, rank: hits.length + 1, score: s.score });
  }
  return hits;
}

function AnswerPanel({
  wiki,
  q,
  res,
  onOpen,
}: {
  wiki: Wiki;
  q: string;
  res: Answer;
  onOpen: (id: string) => void;
}) {
  const rows = res.sources.map((s, i) => ({ ...s, n: i + 1 }));
  const hitDocs = extractRagHits(wiki, res.sources).map(h => ({
    ...h,
    title: wiki.byId.get(h.page)?.title ?? h.page,
  }));
  return (
    <VStack gap={2}>
      <Text type="supporting" color="secondary">
        RAG 질문 · 위키 검색{res.model ? ` · ${res.model}` : ''}{res.streaming ? ' · 생성 중…' : ''}
      </Text>
      <Heading level={3}>{q}</Heading>
      {hitDocs.length > 0 && (
        <VStack gap={1}>
          <Text type="supporting" color="secondary">
            Hit된 문서 ({hitDocs.length}개 · 그래프 노란색 포커스)
          </Text>
          <HStack gap={1} wrap="wrap">
            {hitDocs.map(h => (
              <Button
                key={h.page}
                label={`#${h.rank} ${h.title} (${h.score.toFixed(2)})`}
                size="sm"
                variant={h.rank === 1 ? 'primary' : 'secondary'}
                onClick={() => onOpen(h.page)}
              />
            ))}
          </HStack>
        </VStack>
      )}
      {res.answer
        ? <Markdown density="compact" contentWidth="100%">{res.answer}</Markdown>
        : <Text color="secondary">{res.note ?? (res.streaming ? '답변을 생성하는 중…' : '')}</Text>}
      {!res.streaming && rows.length === 0 && (
        <Text type="supporting" color="secondary">
          기존 위키에서 유사한 근거 문서를 찾지 못했습니다.
        </Text>
      )}
      {rows.length > 0 && (
        <>
          <Heading level={4}>근거 ({rows.length})</Heading>
          <Table data={rows} idKey="n" density="compact" verticalAlign="top" columns={[
            { key: 'n', header: '#', width: pixel(32) },
            {
              key: 'title', header: '근거', renderCell: s => (
                <VStack gap={0.5}>
                  {wiki.byId.has(s.page)
                    ? <Link onClick={() => onOpen(s.page)}>{s.title}{s.section ? ` › ${s.section}` : ''}</Link>
                    : <Text>{s.title}</Text>}
                  <Text type="supporting" color="secondary" maxLines={2}>{s.via} · {s.text}</Text>
                </VStack>
              )
            },
            { key: 'score', header: '유사도', align: 'end', width: pixel(64) },
          ]} />
        </>
      )}
    </VStack>
  );
}

/** 화면 아래 RAG 질문창: SSE 스트리밍(/api/ask/stream)으로 근거 검색 및 답변 표시 */
const AskBar = memo(function AskBar({
  wiki,
  onDetail,
  onOpen,
  onRagHits,
}: {
  wiki: Wiki;
  onDetail: (n: ReactNode, key?: string) => void;
  onOpen: (id: string) => void;
  onRagHits?: (hits: RagHit[]) => void;
}) {
  const [draft, setDraft] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (value: string) => {
    const q = value.trim();
    if (!q || busy) return;
    const panelKey = `ask-${Date.now()}`;
    setBusy(true);
    setError(null);
    onRagHits?.([]);
    onDetail(<Text color="secondary">"{q}" 근거를 찾는 중…</Text>, panelKey);

    try {
      const r = await fetch('/api/ask/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...apiAuthHeaders() },
        body: JSON.stringify({ question: q }),
      });
      if (r.status === 404) {
        const fallback = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...apiAuthHeaders() },
          body: JSON.stringify({ question: q }),
        });
        if (!fallback.ok) throw new Error(`서버 응답 ${fallback.status}`);
        const res: Answer = await fallback.json();
        onRagHits?.(extractRagHits(wiki, res.sources));
        onDetail(<AnswerPanel wiki={wiki} q={q} res={res} onOpen={onOpen} />, panelKey);
        setDraft('');
        return;
      }
      if (!r.ok || !r.body) throw new Error(`서버 응답 ${r.status}`);

      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let state: Answer = { answer: '', sources: [], streaming: true };
      let raf = 0;

      const flush = () => {
        raf = 0;
        const snapshot = { ...state };
        onDetail(<AnswerPanel wiki={wiki} q={q} res={snapshot} onOpen={onOpen} />, panelKey);
      };
      const scheduleFlush = () => {
        if (!raf) raf = requestAnimationFrame(flush);
      };

      while (true) {
        const { done, value: chunk } = await reader.read();
        if (done) break;
        buf += decoder.decode(chunk, { stream: true });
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
              const srcs: Source[] = payload.sources ?? [];
              state = { ...state, sources: srcs, model: payload.model ?? undefined };
              onRagHits?.(extractRagHits(wiki, srcs));
              flush();
            } else if (ev === 'delta') {
              state = { ...state, answer: (state.answer ?? '') + (payload.text ?? '') };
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
      state = { ...state, streaming: false, answer: state.answer || null };
      flush();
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
        placeholder="강의 내용을 질문하세요 (위키 근거와 연결된 개념을 찾아 답합니다)"
        status={error ? { type: 'error', message: error } : undefined} />
    </VStack>
  );
});

export default AskBar;
