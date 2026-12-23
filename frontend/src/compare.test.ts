import { describe, expect, it } from 'vitest';

import { closestToAll, leader, readCompareIds, splitTags } from './compare';
import type { GraphNode } from './types';

const repo = (id: number, ai_tags: string[]): GraphNode => ({ id, ai_tags, full_name: `o/r${id}`, name: `r${id}`, owner: 'o', html_url: '', stargazers_count: 0, cluster_id: 0, star_list_ids: [] });

describe('compare', () => {
  it('reads known ids once each and stops at four', () => {
    const known = new Map([1, 2, 3, 4, 5].map((id) => [id, null]));
    expect(readCompareIds(new URLSearchParams('ids=2,9,2,x,1,3,4,5'), known)).toEqual([2, 1, 3, 4]);
    expect(readCompareIds(new URLSearchParams(), known)).toEqual([]);
  });

  it('separates tags everyone has from tags only one has', () => {
    const split = splitTags([repo(1, ['RAG', 'ocr', 'pdf']), repo(2, ['rag', 'OCR', 'graph']), repo(3, ['rag'])], (tag) => tag.toLowerCase());
    expect(split).toEqual({ shared: ['RAG'], own: [['pdf'], ['graph'], []] });
  });

  it('names a leader only when there is exactly one', () => {
    expect(leader([3, 9, 4])).toBe(1);
    expect(leader([9, 9, 4])).toBe(-1);
    expect(leader([null, 4])).toBe(-1);
    expect(leader(['2026-01-02', null, '2026-03-01'])).toBe(2);
  });

  it('suggests what is close to all of them', () => {
    const near = new Map([[1, [{ id: 3, weight: 0.5 }, { id: 4, weight: 0.6 }, { id: 2, weight: 0.9 }]], [2, [{ id: 3, weight: 0.4 }]]]);
    expect(closestToAll([1, 2], near, 5)).toEqual([3, 4]);
  });
});
