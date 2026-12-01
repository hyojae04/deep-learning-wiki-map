import {useEffect, useState} from 'react';
import {Trash2} from 'lucide-react';
import {Button} from '@astryxdesign/core/Button';
import {Dialog} from '@astryxdesign/core/Dialog';
import {Heading} from '@astryxdesign/core/Heading';
import {HStack} from '@astryxdesign/core/HStack';
import {Icon} from '@astryxdesign/core/Icon';
import {Link} from '@astryxdesign/core/Link';
import {Markdown} from '@astryxdesign/core/Markdown';
import {Table} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {VStack} from '@astryxdesign/core/VStack';
import {getCachedBody, loadBody, wikiToMarkdown, type Bridge, type Homonym, type Wiki} from '../lib/data';
import {termRelations} from '../lib/relations';

type Open = (id: string) => void;

/** 위키 Markdown을 그리고, 안의 [[링크]]를 누르면 그 페이지로 이동한다 */
export function WikiMarkdown({wiki, text, onOpen, compact}: {wiki: Wiki; text: string; onOpen: Open; compact?: boolean}) {
  return (
    <Markdown density={compact ? 'compact' : 'default'} headingLevelStart={3} contentWidth="100%"
      onLinkClick={(href, e) => {
        if (!href.startsWith('#wiki=')) return;
        e.preventDefault();
        onOpen(decodeURIComponent(href.slice(6)));
        return false;
      }}>
      {wikiToMarkdown(text, wiki.byId)}
    </Markdown>
  );
}

export function PageLink({wiki, id, onOpen}: {wiki: Wiki; id: string; onOpen: Open}) {
  return <Link onClick={() => onOpen(id)}>{wiki.byId.get(id)?.title ?? id}</Link>;
}

export function PageDetail({
  wiki,
  id,
  onOpen,
  onDeleted,
}: {
  wiki: Wiki;
  id: string;
  onOpen: Open;
  onDeleted?: (deletedId: string, title: string, deletedFiles: string[]) => Promise<void> | void;
}) {
  const n = wiki.byId.get(id);
  const [body, setBody] = useState<string | undefined>(() => getCachedBody(wiki, id));
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  useEffect(() => {
    setConfirmOpen(false);
    setDeleteError(null);
    const cached = getCachedBody(wiki, id);
    if (cached !== undefined) {
      setBody(cached);
      return;
    }
    let alive = true;
    setBody(undefined);
    loadBody(wiki, id).then(text => { if (alive) setBody(text); });
    return () => { alive = false; };
  }, [wiki, id]);

  if (!n) return null;
  const kind = n.kind === 'concepts' ? '개념' : n.kind === 'courses' ? '강의 노트' : '시험 대비';

  const handleConfirmDelete = async () => {
    if (deleting) return;
    setDeleting(true);
    setDeleteError(null);
    try {
      const r = await fetch('/api/wiki/delete', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id}),
      });
      const payload = await r.json();
      if (!r.ok) throw new Error(payload?.detail || `서버 응답 ${r.status}`);
      setConfirmOpen(false);
      await onDeleted?.(id, payload.title ?? n.title, payload.deletedFiles ?? []);
    } catch (e) {
      setDeleteError(`삭제 실패: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setDeleting(false);
    }
  };

  return (
    <VStack gap={2}>
      <HStack hAlign="between" vAlign="center" gap={2} wrap="wrap">
        <Text type="supporting" color="secondary">
          {kind} · 연결 {n.degree}개 · {n.subjects.map(wiki.subjectLabel).join(', ') || '과목 없음'}
        </Text>
        {onDeleted && (
          <Button
            label="문서 삭제"
            size="sm"
            variant="ghost"
            icon={<Icon icon={Trash2} size="sm" />}
            onClick={() => {
              setDeleteError(null);
              setConfirmOpen(true);
            }}
          />
        )}
      </HStack>
      {body === undefined
        ? <Text color="secondary">본문을 불러오는 중…</Text>
        : <WikiMarkdown wiki={wiki} text={body} onOpen={onOpen} />}

      <Dialog
        isOpen={confirmOpen}
        onOpenChange={open => { if (!open && !deleting) setConfirmOpen(false); }}
        width={420}
        padding={4}
      >
        <VStack gap={3}>
          <Heading level={3}>"{n.title}" 문서를 삭제할까요?</Heading>
          <Text>
            웹 위키 그래프·RAG 검색 색인뿐만 아니라 로컬 마크다운 파일(`wiki_uploads/` 및 `study-wiki/wiki/`)에서도 함께 삭제됩니다. 이 작업은 되돌릴 수 없습니다.
          </Text>
          {deleteError && <Text type="supporting" color="accent">{deleteError}</Text>}
          <HStack gap={2} hAlign="end">
            <Button label="취소" variant="ghost" isDisabled={deleting} onClick={() => setConfirmOpen(false)} />
            <Button
              label={deleting ? '삭제 중…' : '로컬 포함 삭제'}
              variant="primary"
              isLoading={deleting}
              onClick={handleConfirmDelete}
            />
          </HStack>
        </VStack>
      </Dialog>
    </VStack>
  );
}

export function TermDetail({wiki, term, onOpen}: {wiki: Wiki; term: Homonym; onOpen: Open}) {
  const rels = termRelations(wiki, term);
  const where = (i: number) => term.senses[i].where.replace(/\*\*/g, '');
  const same = rels.filter(r => r.kind === 'same');
  return (
    <VStack gap={2}>
      <Heading level={3}>{term.term}</Heading>
      {term.note && <WikiMarkdown wiki={wiki} text={'> ' + term.note} onOpen={onOpen} compact />}
      <VStack gap={1}>
        <Text weight="semibold">뜻 사이 관계</Text>
        {same.length === 0
          ? <Text color="secondary">모든 뜻이 이름만 같습니다 (초록 점선).</Text>
          : same.map((r, i) => (
            <VStack key={i} gap={0.5}>
              <Text>같은 원리 (빨간 선): {where(r.a)} ↔ {where(r.b)}</Text>
              {r.why && <WikiMarkdown wiki={wiki} text={r.why} onOpen={onOpen} compact />}
            </VStack>
          ))}
        {same.length > 0 && rels.some(r => r.kind === 'name') && (
          <Text color="secondary">나머지 뜻은 이름만 같습니다 (초록 점선).</Text>
        )}
      </VStack>
      <Table data={term.senses.map((s, i) => ({...s, i}))} idKey="i" density="compact" verticalAlign="top"
        columns={[
          {key: 'where', header: '어디서', renderCell: s => <WikiMarkdown wiki={wiki} text={s.where} onOpen={onOpen} compact />},
          {key: 'meaning', header: '뜻', renderCell: s => <WikiMarkdown wiki={wiki} text={s.meaning} onOpen={onOpen} compact />},
          {key: 'pages', header: '페이지', renderCell: s => (
            <VStack gap={0.5}>{s.pages.map(p => <PageLink key={p} wiki={wiki} id={p} onOpen={onOpen} />)}</VStack>
          )},
        ]} />
    </VStack>
  );
}

export function BridgeTable({wiki, rows, onOpen}: {wiki: Wiki; rows: Bridge[]; onOpen: Open}) {
  return (
    <Table data={rows.map((b, i) => ({...b, i}))} idKey="i" density="compact" verticalAlign="top"
      columns={[
        {key: 'from', header: '원래 개념', renderCell: b => <WikiMarkdown wiki={wiki} text={b.from} onOpen={onOpen} compact />},
        {key: 'to', header: '다시 나오는 곳', renderCell: b => <WikiMarkdown wiki={wiki} text={b.to} onOpen={onOpen} compact />},
        {key: 'why', header: '연결', renderCell: b => <WikiMarkdown wiki={wiki} text={b.why} onOpen={onOpen} compact />},
      ]} />
  );
}
