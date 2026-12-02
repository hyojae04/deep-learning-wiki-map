import {useEffect, useRef, useState} from 'react';
import {FileUp, Plus} from 'lucide-react';
import {Button} from '@astryxdesign/core/Button';
import {Divider} from '@astryxdesign/core/Divider';
import {Heading} from '@astryxdesign/core/Heading';
import {HStack} from '@astryxdesign/core/HStack';
import {Icon} from '@astryxdesign/core/Icon';
import {Link} from '@astryxdesign/core/Link';
import {Selector} from '@astryxdesign/core/Selector';
import {Table, pixel} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {VStack} from '@astryxdesign/core/VStack';
import type {Subject, Wiki, WikiNode} from '../lib/data';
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

const SEMESTER_OPTIONS = [
  {value: '1-1', label: '1학년 1학기 (1-1)'},
  {value: '1-2', label: '1학년 2학기 (1-2)'},
  {value: '2-1', label: '2학년 1학기 (2-1)'},
  {value: '2-2', label: '2학년 2학기 (2-2)'},
  {value: '기타', label: '기타 / 공통'},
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
  const [subjects, setSubjects] = useState<Subject[]>(wiki.subjects);
  const [subject, setSubject] = useState<string | null>(null);
  const [addingSubject, setAddingSubject] = useState(false);
  const [newSubjectLabel, setNewSubjectLabel] = useState('');
  const [newSubjectSemester, setNewSubjectSemester] = useState<string>(() => (
    wiki.subjects.some(s => s.semester && s.semester !== '기타') ? '2-2' : '기타'
  ));
  const [creatingSubject, setCreatingSubject] = useState(false);
  const [kind, setKind] = useState<string>('concepts');
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<IngestResult[]>([]);

  useEffect(() => {
    setSubjects(wiki.subjects);
    if (!wiki.subjects.some(s => s.semester && s.semester !== '기타')) {
      setNewSubjectSemester('기타');
    }
  }, [wiki.subjects]);

  const subjectOptions = subjects.map(s => ({
    value: s.id,
    label: s.semester && s.semester !== '기타' ? `${s.label} (${s.semester})` : s.label,
  }));

  const handleCreateSubject = async () => {
    const label = newSubjectLabel.trim();
    if (!label || creatingSubject) return;
    setCreatingSubject(true);
    setError(null);
    try {
      const r = await fetch('/api/subjects', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({label, semester: newSubjectSemester || '기타'}),
      });
      const payload = await r.json();
      if (!r.ok) throw new Error(payload?.detail || `서버 응답 ${r.status}`);
      const created = payload.subject as Subject;
      if (Array.isArray(payload.subjects)) setSubjects(payload.subjects as Subject[]);
      else setSubjects(prev => (prev.some(s => s.id === created.id) ? prev : [...prev, created]));
      setSubject(created.id);
      setNewSubjectLabel('');
      setAddingSubject(false);
    } catch (e) {
      setError(`새 과목 추가에 실패했습니다 (${String(e)}).`);
    } finally {
      setCreatingSubject(false);
    }
  };

  const handleSubmit = async () => {
    if (!files.length || !subject || busy) {
      if (!subject) setError('업로드할 PDF의 과목을 먼저 선택하거나 새 과목을 추가해 주세요.');
      return;
    }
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
          subject,
        });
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

        <VStack gap={1.5}>
          <Selector
            label="과목 (필수)"
            placeholder="과목을 반드시 선택하세요"
            hasClear
            hasSearch
            options={subjectOptions}
            value={subject}
            onChange={v => {
              setSubject(v);
              if (v) setError(null);
            }}
            isDisabled={busy}
            width="100%"
          />
          <HStack hAlign="between" vAlign="center">
            <Text type="supporting" color="secondary">
              {subject ? '선택한 과목으로 문서가 분류됩니다.' : '목록에 원하는 과목이 없으면 직접 추가할 수 있습니다.'}
            </Text>
            <Button
              label={addingSubject ? '닫기' : '새 과목 추가'}
              variant="ghost"
              size="sm"
              icon={addingSubject ? undefined : <Icon icon={Plus} size="sm" />}
              isDisabled={busy}
              onClick={() => setAddingSubject(v => !v)}
            />
          </HStack>
          {addingSubject && (
            <VStack gap={1.5}>
              <Divider />
              <TextInput
                label="새 과목명"
                placeholder="예: 운영체제, 컴퓨터네트워크"
                value={newSubjectLabel}
                onChange={setNewSubjectLabel}
                onEnter={handleCreateSubject}
                isDisabled={creatingSubject || busy}
                width="100%"
              />
              <HStack gap={1.5} vAlign="end">
                <Selector
                  label="학기 / 학년"
                  options={SEMESTER_OPTIONS}
                  value={newSubjectSemester}
                  onChange={v => { if (v) setNewSubjectSemester(v); }}
                  isDisabled={creatingSubject || busy}
                  width="100%"
                />
                <Button
                  label={creatingSubject ? '추가 중…' : '과목 추가'}
                  variant="secondary"
                  size="sm"
                  isLoading={creatingSubject}
                  isDisabled={!newSubjectLabel.trim() || creatingSubject || busy}
                  onClick={handleCreateSubject}
                />
              </HStack>
              <Divider />
            </VStack>
          )}
        </VStack>

        <Selector
          label="문서 종류"
          options={KIND_OPTIONS}
          value={kind}
          onChange={v => { if (v) setKind(v); }}
          isDisabled={busy}
          width="100%"
        />

        <Button
          label={busy ? (progress ?? 'PDF 분석 및 위키 연결 중…') : `PDF ${files.length || 1}개 자료요약 및 노란색 노드 추가`}
          variant="primary"
          isLoading={busy}
          isDisabled={!files.length || !subject || busy}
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
