import type {Bridge, Homonym, Sense, Wiki} from './data';

export type Relation = {a: number; b: number; kind: 'same' | 'name'; why?: string};

/**
 * 한 용어의 분야별 뜻(sense)끼리의 관계.
 * - same(같은 원리): 두 뜻의 근거 페이지가 용어사전 "과목을 넘나드는 같은 원리" 표의 한 줄로 이어져 있을 때
 * - name(이름만 같음): 그런 연결이 없는 뜻 묶음끼리. 묶음마다 대표 뜻 하나씩만 이어 선이 너무 많아지지 않게 한다.
 */
export function termRelations(wiki: Wiki, term: Homonym): Relation[] {
  const senses = term.senses;
  // "스택 (Stack)" → [스택, stack], "필터 / 커널 (Filter / Kernel)" → [필터, 커널, filter, kernel]
  const keywords = term.term.split(/[()/]/).map(s => s.trim().toLowerCase()).filter(Boolean);
  // 원리 연결 줄이 이 용어 자체를 말할 때만 인정한다 (예: '해시 테이블 → Git 커밋 ID'는 인덱스의 연결이 아니다)
  const aboutTerm = (br: Bridge) => keywords.some(k => `${br.from} ${br.to} ${br.why}`.toLowerCase().includes(k));
  const bridgeOf = (x: Sense, y: Sense): Bridge | undefined => wiki.bridges.find(br => aboutTerm(br) &&
    x.pages.some(p => y.pages.some(q =>
      (br.fromPages.includes(p) && br.toPages.includes(q)) || (br.fromPages.includes(q) && br.toPages.includes(p)))));

  const rels: Relation[] = [];
  const group = senses.map((_, i) => i); // 같은 원리로 이어진 뜻끼리 같은 묶음 번호
  const find = (i: number): number => (group[i] === i ? i : (group[i] = find(group[i])));
  for (let i = 0; i < senses.length; i++) {
    for (let j = i + 1; j < senses.length; j++) {
      const br = bridgeOf(senses[i], senses[j]);
      if (br) {
        rels.push({a: i, b: j, kind: 'same', why: br.why});
        group[find(j)] = find(i);
      }
    }
  }
  const reps = [...new Set(senses.map((_, i) => find(i)))];
  for (let k = 1; k < reps.length; k++) rels.push({a: reps[0], b: reps[k], kind: 'name'});
  return rels;
}
