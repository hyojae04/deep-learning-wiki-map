import { forwardRef, memo, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState, type ReactNode } from 'react';
import { Button } from '@astryxdesign/core/Button';
import { ChatComposer } from '@astryxdesign/core/Chat';
import { Divider } from '@astryxdesign/core/Divider';
import { Heading } from '@astryxdesign/core/Heading';
import { HStack } from '@astryxdesign/core/HStack';
import { Link } from '@astryxdesign/core/Link';
import { Markdown } from '@astryxdesign/core/Markdown';
import { MultiSelector } from '@astryxdesign/core/MultiSelector';
import { StackItem } from '@astryxdesign/core/Stack';
import { Table, pixel } from '@astryxdesign/core/Table';
import { Text } from '@astryxdesign/core/Text';
import { VStack } from '@astryxdesign/core/VStack';
import type { Wiki } from '../lib/data';
import { apiAuthHeaders } from '../lib/apiKey';

export type RagHit = { page: string; rank: number; score: number };
export type AskBarHandle = { openSession: () => void };

type Source = { id: string; title: string; page: string; section: string; score: number; via: string; text: string };
type RagTurn = {
  id: string;
  question: string;
  answer: string | null;
  note?: string;
  model?: string;
  subjects?: string[];
  sources: Source[];
  streaming?: boolean;
  missingInWiki?: boolean;
};

const LEGACY_SESSION_KEY = 'wiki_rag_session_v1';

function sessionKeyFor(workspaceId?: string): string {
  return workspaceId ? `${LEGACY_SESSION_KEY}:${workspaceId}` : LEGACY_SESSION_KEY;
}

function loadSavedTurns(workspaceId?: string): RagTurn[] {
  try {
    const key = sessionKeyFor(workspaceId);
    const raw = localStorage.getItem(key) ?? (!workspaceId ? localStorage.getItem(LEGACY_SESSION_KEY) : null);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.map((t: RagTurn) => ({ ...t, streaming: false }));
  } catch {
    return [];
  }
}

function saveTurns(turns: RagTurn[], workspaceId?: string) {
  try {
    const key = sessionKeyFor(workspaceId);
    const clean = turns.map(t => ({ ...t, streaming: false }));
    if (clean.length) localStorage.setItem(key, JSON.stringify(clean));
    else localStorage.removeItem(key);
  } catch {
    // localStorage 사용 불가 환경 무시
  }
}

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

function SessionPanel({
  wiki,
  turns,
  onOpen,
  onFocusHits,
  onReset,
}: {
  wiki: Wiki;
  turns: RagTurn[];
  onOpen: (id: string) => void;
  onFocusHits: (hits: RagHit[]) => void;
  onReset: () => void;
}) {
  return (
    <VStack gap={3}>
      <HStack hAlign="between" vAlign="center" gap={2}>
        <Text type="supporting" color="secondary">
          RAG 대화 세션 · {turns.length}턴 유지 중
        </Text>
        <Button label="새 대화" size="sm" variant="ghost" onClick={onReset} />
      </HStack>

      {[...turns].reverse().map((turn, revIdx) => {
        const turnNum = turns.length - revIdx;
        const isLatest = revIdx === 0;
        const rows = turn.sources.map((s, i) => ({ ...s, n: i + 1 }));
        const hitDocs = extractRagHits(wiki, turn.sources).map(h => ({
          ...h,
          title: wiki.byId.get(h.page)?.title ?? h.page,
        }));
        return (
          <VStack key={turn.id} gap={2}>
            {revIdx > 0 && <Divider />}
            <Text type="supporting" color="secondary">
              Q{turnNum}
              {turn.subjects?.length ? ` · 범위: ${turn.subjects.map(wiki.subjectLabel).join(', ')}` : ''}
              {turn.model ? ` · ${turn.model}` : ''}
              {turn.streaming ? ' · 생성 중…' : ''}
            </Text>
            <Heading level={3}>{turn.question}</Heading>
            {hitDocs.length > 0 && (
              <VStack gap={1}>
                <HStack hAlign="between" vAlign="center" gap={1}>
                  <Text type="supporting" color="secondary">
                    Hit된 문서 ({hitDocs.length}개 · 노란색 포커스)
                  </Text>
                  {!isLatest && (
                    <Link onClick={() => onFocusHits(hitDocs.map(({ page, rank, score }) => ({ page, rank, score })))}>
                      그래프 강조
                    </Link>
                  )}
                </HStack>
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
            {turn.answer
              ? <Markdown density="compact" contentWidth="100%">{turn.answer}</Markdown>
              : <Text color="secondary">{turn.note ?? (turn.streaming ? '답변을 생성하는 중…' : '')}</Text>}
            {!turn.streaming && rows.length === 0 && (
              <Text type="supporting" color="secondary">
                기존 위키에서 유사한 근거 문서를 찾지 못했습니다.
              </Text>
            )}
            {isLatest && rows.length > 0 && (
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
      })}
    </VStack>
  );
}

/** 화면 아래 RAG 질문창: 멀티턴 세션 유지(localStorage + 과목 범위 필터) + SSE 스트리밍 */
const AskBar = memo(forwardRef<AskBarHandle, {
  wiki: Wiki;
  selectedSubjects?: string[];
  onSelectedSubjectsChange?: (subjects: string[]) => void;
  onDetail: (n: ReactNode, key?: string) => void;
  onClearDetail?: () => void;
  onOpen: (id: string) => void;
  onRagHits?: (hits: RagHit[]) => void;
  onSessionCount?: (count: number) => void;
}>(function AskBar({
  wiki,
  selectedSubjects: controlledSubjects,
  onSelectedSubjectsChange,
  onDetail,
  onClearDetail,
  onOpen,
  onRagHits,
  onSessionCount,
}, ref) {
  const [draft, setDraft] = useState('');
  const [internalSubjects, setInternalSubjects] = useState<string[]>([]);
  const selectedSubjects = controlledSubjects ?? internalSubjects;
  const setSelectedSubjects = onSelectedSubjectsChange ?? setInternalSubjects;
  const selectedSubjectsRef = useRef<string[]>(selectedSubjects);
  selectedSubjectsRef.current = selectedSubjects;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const workspaceId = wiki.workspaceMeta?.workspaceId;
  const turnsRef = useRef<RagTurn[]>(loadSavedTurns(workspaceId));

  const subjectOptions = useMemo(
    () => wiki.subjects.map(s => ({
      value: s.id,
      label: s.semester && s.semester !== '기타' ? `${s.label} (${s.semester})` : s.label,
    })),
    [wiki.subjects],
  );

  // 워크스페이스 변경 시 존재하지 않는 과목 선택값 정리
  useEffect(() => {
    if (controlledSubjects !== undefined) return;
    const valid = new Set(wiki.subjects.map(s => s.id));
    setInternalSubjects(prev => {
      const next = prev.filter(s => valid.has(s));
      return next.length === prev.length ? prev : next;
    });
  }, [wiki.subjects, controlledSubjects]);

  const renderSession = useCallback((nextTurns: RagTurn[], persist = true) => {
    turnsRef.current = nextTurns;
    if (persist) saveTurns(nextTurns, workspaceId);
    onSessionCount?.(nextTurns.length);
    if (!nextTurns.length) {
      onRagHits?.([]);
      onClearDetail?.();
      return;
    }
    onDetail(
      <SessionPanel
        wiki={wiki}
        turns={nextTurns}
        onOpen={onOpen}
        onFocusHits={hits => onRagHits?.(hits)}
        onReset={() => renderSession([], true)}
      />,
      'rag-session',
    );
  }, [wiki, workspaceId, onDetail, onClearDetail, onOpen, onRagHits, onSessionCount]);

  useImperativeHandle(ref, () => ({
    openSession: () => {
      if (turnsRef.current.length > 0) {
        renderSession(turnsRef.current, false);
        const last = turnsRef.current[turnsRef.current.length - 1];
        onRagHits?.(extractRagHits(wiki, last.sources));
      }
    },
  }), [renderSession, wiki, onRagHits]);

  // 워크스페이스가 바뀔 때마다 해당 워크스페이스 전용 RAG 대화 세션을 복원한다
  const restoredWsRef = useRef<string | undefined>(undefined);
  useEffect(() => {
    const wsKey = workspaceId ?? '__default__';
    if (restoredWsRef.current === wsKey) return;
    const isSwitch = restoredWsRef.current !== undefined;
    restoredWsRef.current = wsKey;
    const saved = loadSavedTurns(workspaceId);
    turnsRef.current = saved;
    onSessionCount?.(saved.length);
    if (saved.length > 0) {
      renderSession(saved, false);
      const last = saved[saved.length - 1];
      const hits = extractRagHits(wiki, last.sources);
      onRagHits?.(hits);
    } else if (isSwitch) {
      onRagHits?.([]);
    }
  }, [wiki, workspaceId, renderSession, onRagHits, onSessionCount]);

  const submit = async (value: string) => {
    const q = value.trim();
    if (!q || busy) return;
    setBusy(true);
    setError(null);

    const prevTurns = turnsRef.current;
    const scopedSubjects = [...selectedSubjectsRef.current];
    const scopeKey = [...scopedSubjects].sort().join('|');
    // 동일한 과목 범위에서 나눈 대화만 히스토리로 전달해, 다른 과목의 이전 답변이 섞이거나 반복되는 현상을 차단한다
    const history = prevTurns
      .filter(t => [...(t.subjects ?? [])].sort().join('|') === scopeKey)
      .flatMap(t => {
        const items: { role: 'user' | 'assistant'; content: string }[] = [{ role: 'user', content: t.question }];
        if (t.answer && t.sources.length > 0) items.push({ role: 'assistant', content: t.answer });
        return items;
      });

    const turnId = `turn-${Date.now()}`;
    let currentTurn: RagTurn = {
      id: turnId,
      question: q,
      answer: '',
      subjects: scopedSubjects.length ? scopedSubjects : undefined,
      sources: [],
      streaming: true,
    };
    const updateCurrent = (nextTurn: RagTurn, persist = false) => {
      currentTurn = nextTurn;
      renderSession([...prevTurns, currentTurn], persist);
    };

    onRagHits?.([]);
    updateCurrent(currentTurn, false);

    try {
      const r = await fetch('/api/ask/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...apiAuthHeaders() },
        body: JSON.stringify({ question: q, history, subjects: scopedSubjects }),
      });
      if (r.status === 404) {
        const fallback = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...apiAuthHeaders() },
          body: JSON.stringify({ question: q, history, subjects: scopedSubjects }),
        });
        if (!fallback.ok) throw new Error(`서버 응답 ${fallback.status}`);
        const res = await fallback.json();
        const doneTurn: RagTurn = {
          id: turnId,
          question: q,
          answer: res.answer ?? null,
          note: res.note,
          model: res.model,
          subjects: scopedSubjects.length ? scopedSubjects : undefined,
          sources: res.sources ?? [],
          missingInWiki: res.missingInWiki,
          streaming: false,
        };
        onRagHits?.(extractRagHits(wiki, doneTurn.sources));
        updateCurrent(doneTurn, true);
        setDraft('');
        return;
      }
      if (!r.ok || !r.body) throw new Error(`서버 응답 ${r.status}`);

      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let raf = 0;

      const flush = () => {
        raf = 0;
        updateCurrent({ ...currentTurn }, false);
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
              currentTurn = { ...currentTurn, sources: srcs, model: payload.model ?? undefined };
              onRagHits?.(extractRagHits(wiki, srcs));
              flush();
            } else if (ev === 'delta') {
              currentTurn = { ...currentTurn, answer: (currentTurn.answer ?? '') + (payload.text ?? '') };
              scheduleFlush();
            } else if (ev === 'error' || ev === 'done') {
              currentTurn = {
                ...currentTurn,
                streaming: false,
                answer: currentTurn.answer || null,
                note: payload.note ?? currentTurn.note,
                missingInWiki: payload.missingInWiki ?? currentTurn.missingInWiki,
              };
            }
          }
          sep = buf.indexOf('\n\n');
        }
      }
      if (raf) cancelAnimationFrame(raf);
      updateCurrent({ ...currentTurn, streaming: false, answer: currentTurn.answer || null }, true);
      setDraft('');
    } catch (e) {
      setError(`RAG 서버에 연결하지 못했습니다 (${String(e)}). 'npm run server'를 먼저 실행하세요.`);
      updateCurrent({
        ...currentTurn,
        streaming: false,
        answer: null,
        note: '질문을 처리하지 못했습니다.',
      }, false);
    } finally {
      setBusy(false);
    }
  };

  const scopeSummary = selectedSubjects.length
    ? selectedSubjects.length === 1
      ? wiki.subjectLabel(selectedSubjects[0])
      : `${wiki.subjectLabel(selectedSubjects[0])} 외 ${selectedSubjects.length - 1}개`
    : null;

  return (
    <VStack paddingInline={3} paddingBlock={2} gap={1.5}>
      <HStack gap={2} vAlign="end">
        {subjectOptions.length > 0 && (
          <MultiSelector
            label="질문 과목 범위"
            isLabelHidden
            size="sm"
            variant="secondary"
            placeholder="질문 범위: 전체 과목"
            searchPlaceholder="과목 검색..."
            selectAllLabel="전체 선택"
            hasSearch
            hasSelectAll
            hasClear
            options={subjectOptions}
            value={selectedSubjects}
            onChange={setSelectedSubjects}
            formatValue={items => (
              items.length
                ? items.length === 1
                  ? `범위: ${wiki.subjectLabel(items[0].value)}`
                  : `질문 범위 (${items.length})`
                : '질문 범위: 전체 과목'
            )}
            width={190}
          />
        )}
        <StackItem size="fill" style={{ minWidth: 0 }}>
          <ChatComposer value={draft} onChange={setDraft} onSubmit={submit} isDisabled={busy} density="compact"
            placeholder={
              scopeSummary
                ? `[${scopeSummary}] 범위 문서에서만 질문하세요 (이어서 질문 시 맥락 유지)`
                : '강의 내용을 질문하세요 (이어서 질문하면 이전 대화 맥락이 유지됩니다)'
            }
            status={error ? { type: 'error', message: error } : undefined} />
        </StackItem>
      </HStack>
    </VStack>
  );
}));

export default AskBar;
