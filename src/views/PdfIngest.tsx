import {useRef, useState} from 'react';
import {FileUp} from 'lucide-react';
import {Button} from '@astryxdesign/core/Button';
import {Heading} from '@astryxdesign/core/Heading';
import {HStack} from '@astryxdesign/core/HStack';
import {Icon} from '@astryxdesign/core/Icon';
import {Link} from '@astryxdesign/core/Link';
import {Selector} from '@astryxdesign/core/Selector';
import {Table, pixel} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {VStack} from '@astryxdesign/core/VStack';
import type {Wiki, WikiNode} from '../lib/data';
import {apiAuthHeaders} from '../lib/apiKey';
import {WikiMarkdown} from './panels';

type RelatedItem = {id: string; title: string; score: number; via: string};
type IngestResult = {
  node: WikiNode;
  linkedIds: string[];
  edgesAdded: number;
  chunksAdded: number;
  pageCount: number;
  savedPath: string;
  markdown: string;
  related: RelatedItem[];
  usedLlm: boolean;
  note?: string | null;
};

const KIND_OPTIONS = [
  {value: 'concepts', label: '개념 (concepts)'},
  {value: 'courses', label: '강의 노트 (courses)'},
];

export default function PdfIngestPanel({
  wiki,
  onOpen,
  onReload,
}: {
  wiki: Wiki;
  onOpen: (id: string) => void;
  onReload: (focusNodeId: string) => Promise<void>;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [title, setTitle] = useState('');
  const [subject, setSubject] = useState<string | null>(null);
  const [kind, setKind] = useState<string>('concepts');
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<IngestResult[]>([]);

  const subjectOptions = wiki.subjects.map(s => ({value: s.id, label: `${s.label} (${s.semester})`}));

  const handleSubmit = async () => {
    if (!files.length || busy) return;
    setBusy(true);
    setError(null);
    setResults([]);
    const done: IngestResult[] = [];
    try {
      for (let i = 0; i < files.length; i++) {
        const f = files[i];
        setProgress(`${i + 1} / ${files.length} 처리 중: ${f.name}`);
        const params = new URLSearchParams({
          filename: f.name,
          kind: kind || 'concepts',
        });
        if (subject) params.set('subject', subject);
        if (files.length === 1 && title.trim()) params.set('title', title.trim());

        const r = await fetch(`/api/ingest/pdf?${params.toString()}`, {
          method: 'POST',
          headers: {'Content-Type': 'application/pdf', ...apiAuthHeaders()},
          body: f,
        });
        const payload = await r.json();
        if (!r.ok) throw new Error(`${f.name}: ${payload?.detail || `서버 응답 ${r.status}`}`);
        done.push(payload as IngestResult);
      }
      setResults(done);
      if (done.length) await onReload(done[done.length - 1].node.id);
    } catch (e) {
      if (done.length) {
        setResults(done);
        await onReload(done[done.length - 1].node.id);
      }
      setError(`PDF 정리에 실패했습니다 (${String(e)}). 'npm run server' 실행 여부를 확인하세요.`);
    } finally {
      setProgress(null);
      setBusy(false);
    }
  };

  const lastResult = results[results.length - 1] ?? null;

  return (
    <VStack gap={3}>
      <Heading level={3}>새 PDF 자료요약 · 노란색 노드 트래킹</Heading>
      <Text type="supporting" color="secondary">
        PDF를 1개 이상 선택하면 각 문서를 8개 목차의 `자료요약.md`로 정리하고, 기존 위키 개념과 자동 연결해 그래프에 노란색 노드로 시각화합니다.
      </Text>

      <input
        ref={inputRef}
        type="file"
        accept=".pdf,application/pdf"
        multiple
        hidden
        onChange={e => {
          const picked = Array.from(e.target.files ?? []);
          setFiles(picked);
          setResults([]);
          setError(null);
          if (picked.length === 1) setTitle(picked[0].name.replace(/\.pdf$/i, ''));
          else setTitle('');
        }}
      />

      <VStack gap={2}>
        <HStack gap={2} vAlign="center">
          <Button
            label={files.length ? `PDF 다시 선택 (${files.length}개)` : 'PDF 파일 선택 (복수 가능)'}
            variant="secondary"
            size="sm"
            icon={<Icon icon={FileUp} size="sm" />}
            isDisabled={busy}
            onClick={() => inputRef.current?.click()}
          />
          <Text type="supporting" color={files.length ? 'primary' : 'secondary'} maxLines={1}>
            {files.length === 0
              ? '선택된 파일 없음'
              : files.length === 1
                ? `${files[0].name} (${(files[0].size / 1024).toFixed(1)} KB)`
                : `${files.length}개 PDF 선택됨 (${files.map(f => f.name).join(', ')})`}
          </Text>
        </HStack>

        {files.length <= 1 && (
          <TextInput
            label="위키 제목 (선택)"
            placeholder="비우면 PDF 파일명/내용으로 자동 결정"
            value={title}
            onChange={setTitle}
            isDisabled={busy}
            width="100%"
          />
        )}

        <Selector
          label="과목 (선택)"
          placeholder="비우면 연관 개념에서 과목 자동 추론"
          hasClear
          hasSearch
          options={subjectOptions}
          value={subject}
          onChange={setSubject}
          isDisabled={busy}
          width="100%"
        />

        <Selector
          label="문서 종류"
          options={KIND_OPTIONS}
          value={kind}
          onChange={setKind}
          isDisabled={busy}
          width="100%"
        />

        <Button
          label={busy ? (progress ?? 'PDF 분석 및 위키 연결 중…') : `PDF ${files.length || 1}개 자료요약 및 노란색 노드 추가`}
          variant="primary"
          isLoading={busy}
          isDisabled={!files.length || busy}
          width="100%"
          onClick={handleSubmit}
        />
      </VStack>

      {error && <Text type="supporting" color="accent">{error}</Text>}

      {results.length > 0 && (
        <VStack gap={2}>
          <Heading level={4}>자료요약.md 반영 완료 ({results.length}개 · 노란색 노드)</Heading>
          <Table
            data={results.map(r => ({
              id: r.node.id,
              title: r.node.title,
              savedPath: r.savedPath,
              edgesAdded: r.edgesAdded,
              chunksAdded: r.chunksAdded,
            }))}
            idKey="id"
            density="compact"
            hasHover
            columns={[
              {key: 'title', header: '노드', renderCell: r => <Link onClick={() => onOpen(r.id)}>{r.title}</Link>},
              {key: 'savedPath', header: '저장 파일'},
              {key: 'edgesAdded', header: '연결', align: 'end', renderCell: r => `+${r.edgesAdded}`},
            ]}
          />

          {lastResult && lastResult.related.length > 0 && (
            <VStack gap={1}>
              <Heading level={4}>연결된 기존 개념 ({lastResult.node.title})</Heading>
              <Table
                data={lastResult.related}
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

          {lastResult && (
            <>
              <Heading level={4}>생성된 자료요약 미리보기</Heading>
              <WikiMarkdown wiki={wiki} text={lastResult.markdown} onOpen={onOpen} compact />
            </>
          )}
        </VStack>
      )}
    </VStack>
  );
}
