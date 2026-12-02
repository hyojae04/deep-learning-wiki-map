export type WikiNode = {
  id: string;
  kind: 'concepts' | 'courses' | 'exams' | 'questions';
  title: string;
  subjects: string[];
  degree: number;
  year: '1' | '2' | 'both' | 'none';
  bodyIdx?: number;
  embPos?: [number, number];
  source?: 'pdf' | 'query';
  sourceFile?: string;
  summaryFile?: string;
  addedAt?: string;
};
export type Sense = { where: string; meaning: string; pages: string[] };
export type Homonym = { term: string; note: string; senses: Sense[] };
export type Bridge = { from: string; to: string; why: string; fromPages: string[]; toPages: string[] };
export type Word = { id: string; def: string; courses: string; mentions?: number; pageHits?: number; keywords?: string[] };
export type Subject = { id: string; label: string; semester: string; pages: number };
export type SubjectLink = { source: string; target: string; concepts: string[]; crossLinks: number };
export type WikiData = {
  nodes: WikiNode[];
  edges: { source: string; target: string }[];
  embEdges?: { source: string; target: string; score: number }[];
  bodies?: Record<string, string>;
  homonyms: Homonym[];
  bridges: Bridge[];
  words: Word[];
  subjects: Subject[];
  subjectLinks: SubjectLink[];
};

export type Wiki = WikiData & { byId: Map<string, WikiNode>; subjectLabel: (id: string) => string };

const bodyCache = new Map<string, string>();
const bodyInflight = new Map<string, Promise<string>>();

export function getCachedBody(wiki: Wiki, id: string): string | undefined {
  if (bodyCache.has(id)) return bodyCache.get(id);
  const inline = wiki.bodies?.[id];
  if (inline !== undefined) {
    bodyCache.set(id, inline);
    return inline;
  }
  return undefined;
}

/** 위키 본문은 초기 로딩에서 분리해 페이지 클릭 시 온디맨드로 불러오고 메모리에 캐싱한다 */
export function loadBody(wiki: Wiki, id: string): Promise<string> {
  const cached = getCachedBody(wiki, id);
  if (cached !== undefined) return Promise.resolve(cached);
  const inflight = bodyInflight.get(id);
  if (inflight) return inflight;
  const idx = wiki.byId.get(id)?.bodyIdx;
  if (idx === undefined) return Promise.resolve('');
  const p = fetch(`/bodies/${idx}.md`)
    .then(r => (r.ok ? r.text() : ''))
    .then(text => {
      bodyCache.set(id, text);
      bodyInflight.delete(id);
      return text;
    })
    .catch(() => {
      bodyInflight.delete(id);
      return '';
    });
  bodyInflight.set(id, p);
  return p;
}

export async function loadWiki(bust = false): Promise<Wiki> {
  const url = bust ? `/data.json?t=${Date.now()}` : '/data.json';
  const data: WikiData = await (await fetch(url, bust ? { cache: 'no-store' } : undefined)).json();
  if (bust) bodyCache.clear();
  const byId = new Map(data.nodes.map(n => [n.id, n]));
  const subjById = new Map(data.subjects.map(s => [s.id, s]));
  return { ...data, byId, subjectLabel: id => subjById.get(id)?.label ?? id };
}

// 그래프 색: 테마의 데이터 시각화 토큰을 쓴다 (밝은/어두운 모드를 테마가 맞춰 준다)
export const COLOR = {
  c1: 'var(--color-data-categorical-blue)',
  c2: 'var(--color-data-categorical-orange)',
  c3: 'var(--color-data-categorical-green)',
  ragHit: 'var(--color-icon-yellow)',
  pdf: 'var(--color-icon-yellow)',
  neutral: 'var(--color-data-neutral)',
  text: 'var(--color-text-primary)',
  textMuted: 'var(--color-text-secondary)',
  surface: 'var(--color-background-surface)',
  edge: 'var(--color-border)',
  edgeStrong: 'var(--color-border-emphasized)',
};
export const YEAR_COLOR = { '1': COLOR.c1, '2': COLOR.c2, both: COLOR.c3, none: COLOR.neutral };

/** [[페이지#제목|별칭]] → Markdown 링크 [별칭](#wiki=페이지). 위키에 없는 페이지는 글자만 남긴다. */
export function wikiToMarkdown(text: string, byId: Map<string, WikiNode>): string {
  return text.replace(/\[\[([^\]|#]*)(?:#([^\]|]*))?(?:\\?\|([^\]]*))?\]\]/g, (_, id: string, h, alias) => {
    id = id.replace(/\\$/, '').trim();
    const label = alias || id || h || '';
    const href = encodeURIComponent(id).replace(/[()]/g, c => '%' + c.charCodeAt(0).toString(16)); // 괄호가 Markdown 링크를 끊지 않게
    return byId.has(id) ? `[${label}](#wiki=${href})` : label;
  });
}

export const plain = (s: string) => s.replace(/\*\*|\[\[|\]\]/g, '');
