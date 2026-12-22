import { describe, expect, it } from 'vitest';

import repos from '../../eval/repos.json';
import cases from '../../eval/search.json';
import { createRepoSearch } from './searchIndex';
import type { GraphNode } from './types';

const nodes = repos.map((r) => ({ ...r, html_url: '', cluster_id: null, star_list_ids: [] }) as GraphNode);
const search = createRepoSearch(nodes);
const nameById = new Map(nodes.map((n) => [n.id, n.full_name]));
const top5 = (query: string) => [...search(query).keys()].slice(0, 5).map((id) => nameById.get(id)!);

describe('search on real queries', () => {
  it.each(cases.filter((c) => c.required))('answers "$q" in the first five', ({ q, expect: expected }) => {
    expect(top5(q).some((name) => expected.includes(name)), top5(q).join(', ')).toBe(true);
  });

  it('finds a relevant repository in the first five for at least 85% of queries', () => {
    const missed = cases.filter(({ q, expect: expected }) => !top5(q).some((name) => expected.includes(name))).map((c) => c.q);
    expect(1 - missed.length / cases.length, `missed: ${missed.join(' | ')}`).toBeGreaterThanOrEqual(0.85);
  });
});
