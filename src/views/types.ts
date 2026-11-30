import type {ReactNode} from 'react';
import type {Wiki} from '../lib/data';

/** 검색 요청. 같은 글자로 다시 검색해도 반응하도록 매번 n을 바꾼다 */
export type SearchRequest = {q: string; n: number};

export type ViewProps = {
  wiki: Wiki;
  /** 위키 페이지 본문을 오른쪽 패널에 연다 (위키 전체 화면으로 이동) */
  onOpen: (id: string) => void;
  /** 오른쪽 패널에 임의의 내용을 보여 준다 */
  onDetail: (node: ReactNode) => void;
  /** 그래프 위쪽 상태 줄에 마우스를 올린 대상의 설명을 보여 준다 */
  onStatus: (text: string | null) => void;
  /** 과목 강조 필터 (과목 id 또는 빈 문자열) */
  subject: string;
  /** 검색이나 링크로 고른 페이지 */
  focusId: string | null;
  /** 지금 보고 있는 화면 안에서만 찾는 검색 */
  search: SearchRequest | null;
  /** 검색 결과를 찾았는지 알린다 */
  onSearchDone: (found: boolean) => void;
};

/** 이름이 정확히 같은 것을 먼저, 없으면 글자를 포함하는 것을 고른다 */
export function findBest<T>(items: T[], text: (t: T) => string, q: string): T | undefined {
  const k = q.trim().toLowerCase();
  if (!k) return undefined;
  return items.find(t => text(t).toLowerCase() === k) ?? items.find(t => text(t).toLowerCase().includes(k));
}
