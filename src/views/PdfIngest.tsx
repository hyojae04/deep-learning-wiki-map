import {useRef, useState} from 'react';
import {FileUp} from 'lucide-react';
import {Button} from '@astryxdesign/core/Button';
import {Heading} from '@astryxdesign/core/Heading';
import {HStack} from '@astryxdesign/core/HStack';
import {Icon} from '@astryxdesign/core/Icon';
import {Link} from '@astryxdesign/core/Link';
import {Selector} from '@astryxdesign/core/Selector';
import {Table} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {VStack} from '@astryxdesign/core/VStack';
import type {Wiki, WikiNode} from '../lib/data';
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
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState('');
  const [subject, setSubject] = useState<string | null>(null);
  const [kind, setKind] = useState<string | null>('concepts');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<IngestResult | null>(null);

  const subjectOptions = wiki.subjects.map(s => ({value: s.id, label: `${s.label} (${s.semester})`}));

  const handleSubmit = async () => {
    if (!file || busy) return;
    setBusy(true);
    setError(null);
    try {
      const params = new URLSearchParams({
        filename: file.name,
        kind: kind || 'concepts',
      });
      if (subject) params.set('subject', subject);
      if (title.trim()) params.set('title', title.trim());

      const r = await fetch(`/api/ingest/pdf?${params.toString()}`, {
        method: 'POST',
        headers: {'Content-Type': 'application/pdf'},
        body: file,
      });
      const payload = await r.json();
      if (!r.ok) throw new Error(payload?.detail || `서버 응답 ${r.status}`);
      const res = payload as IngestResult;
      setResult(res);
      await onReload(res.node.id);
    } catch (e) {
      setError(`PDF 정리에 실패했습니다 (${String(e)}). 'npm run server' 실행 여부를 확인하세요.`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <VStack gap={3}>
      <Heading level={3}>새 PDF 위키 정리 · 자동 연결</Heading>
      <Text type="supporting" color="secondary">
        PDF를 올리면 내용을 위키 8개 목차(한 줄 정의 · 쉬운 비유 · 원리 · 왜 필요한가 · 활용 · 한계 · 관련 개념 · 출처)로 정리하고, 기존 위키 개념과의 임베딩 유사도·키워드를 분석해 그래프 링크와 RAG 색인에 바로 반영합니다.
      </Text>

      <input
        ref={inputRef}
        type="file"
        accept=".pdf,application/pdf"
        hidden
        onChange={e => {
          const picked = e.target.files?.[0] ?? null;
          setFile(picked);
          setResult(null);
          setError(null);
          if (picked && !title.trim()) setTitle(picked.name.replace(/\.pdf$/i, ''));
        }}
      />

      <VStack gap={2}>
        <HStack gap={2} vAlign="center">
          <Button
            label={file ? '다른 PDF 선택' : 'PDF 파일 선택'}
            variant="secondary"
            size="sm"
            icon={<Icon icon={FileUp} size="sm" />}
            isDisabled={busy}
            onClick={() => inputRef.current?.click()}
          />
          <Text type="supporting" color={file ? 'primary' : 'secondary'} maxLines={1}>
            {file ? `${file.name} (${(file.size / 1024).toFixed(1)} KB)` : '선택된 파일 없음'}
          </Text>
        </HStack>

        <TextInput
          label="위키 제목 (선택)"
          placeholder="비우면 PDF 파일명/내용으로 자동 결정"
          value={title}
          onChange={setTitle}
          isDisabled={busy}
          width="100%"
        />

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
          label={busy ? 'PDF 분석 및 위키 연결 중…' : '위키 정리 및 기존 개념 연결'}
          variant="primary"
          isLoading={busy}
          isDisabled={!file || busy}
          width="100%"
          onClick={handleSubmit}
        />
      </VStack>

      {error && <Text type="supporting" color="negative">{error}</Text>}

      {result && (
        <VStack gap={2}>
          <Heading level={4}>반영 완료: {result.node.title}</Heading>
          <Text type="supporting" color="secondary">
            {result.pageCount}페이지 · 연결된 기존 개념 {result.linkedIds.length}개 (+{result.edgesAdded} 엣지) · RAG 색인 +{result.chunksAdded} 청크 · {result.usedLlm ? 'LLM 요약' : '규칙 기반 정리'}
          </Text>
          {result.note && <Text type="supporting" color="secondary">{result.note}</Text>}
          <Link onClick={() => onOpen(result.node.id)}>그래프에서 새 개념 보기 →</Link>

          {result.related.length > 0 && (
            <VStack gap={1}>
              <Heading level={4}>연결된 기존 개념 ({result.related.length})</Heading>
              <Table
                data={result.related}
                idKey="id"
                density="compact"
                hasHover
                columns={[
                  {key: 'title', header: '개념', renderCell: r => <Link onClick={() => onOpen(r.id)}>{r.title}</Link>},
                  {key: 'via', header: '근거'},
                  {key: 'score', header: '유사도', align: 'end', width: 64},
                ]}
              />
            </VStack>
          )}

          <Heading level={4}>생성된 위키 미리보기</Heading>
          <WikiMarkdown wiki={wiki} text={result.markdown} onOpen={onOpen} compact />
        </VStack>
      )}
    </VStack>
  );
}
