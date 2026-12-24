import { describe, expect, it } from 'vitest';

import { buildRecap, readPeriod, recapYears } from './recap';
import type { GraphNode } from './types';

const NOW = Date.parse('2026-06-15T00:00:00Z');
const repo = (id: number, starred_at: string | null, cluster_id: number | null, extra: Partial<GraphNode> = {}): GraphNode => ({
  id, starred_at, cluster_id, name: `r${id}`, full_name: `o/r${id}`, owner: 'o', html_url: '', stargazers_count: id, star_list_ids: [], ...extra,
});
const nodes = [
  repo(1, '2024-03-01T00:00:00Z', 1, { last_commit_time: '2026-06-01T00:00:00Z' }),
  repo(2, '2024-05-01T00:00:00Z', 1, { last_commit_time: '2024-06-01T00:00:00Z' }),
  repo(3, '2025-02-01T00:00:00Z', 1),
  repo(4, '2026-01-01T00:00:00Z', 2),
  repo(5, '2026-05-01T00:00:00Z', 2),
  repo(6, '2026-05-02T00:00:00Z', null),
  repo(7, null, 1),
];
const near = new Map([[1, [{ id: 5, weight: 0.4 }]], [2, [{ id: 5, weight: 0.9 }]]]);

describe('recap', () => {
  it('offers the years that have stars and falls back to everything', () => {
    expect(recapYears(nodes)).toEqual(['2026', '2025', '2024']);
    expect(readPeriod('2025', recapYears(nodes))).toBe('2025');
    expect(readPeriod('1999', recapYears(nodes))).toBe('all');
    expect(readPeriod(null, [])).toBe('all');
  });

  it('counts a year by month, against what came before it', () => {
    const r = buildRecap(nodes, '2026', near, NOW);
    expect(r.repos.map((n) => n.id)).toEqual([4, 5, 6]);
    expect(r.before.map((n) => n.id)).toEqual([1, 2, 3]);
    expect(r.columns).toHaveLength(12);
    expect(r.topics).toEqual([{ clusterId: 2, total: 2, counts: [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0] }]);
    expect(r.focus).toEqual({ now: 2, was: 1 });
    expect(r.busiest).toEqual({ months: ['2026-05'], count: 2 });
    expect(r.opened.map((o) => [o.clusterId, o.repo.id])).toEqual([[2, 4]]);
  });

  it('does not call it a shift when the leading topic stayed', () => {
    expect(buildRecap(nodes, '2025', near, NOW).focus).toEqual({ now: 1, was: 1 });
  });

  it('compares with the last year that has stars, not with an empty one', () => {
    const gap = nodes.filter((n) => !n.starred_at?.startsWith('2025'));
    expect(buildRecap(gap, '2026', near, NOW).focus).toEqual({ now: 2, was: 1 });
    expect(buildRecap(gap, '2024', near, NOW).focus).toEqual({ now: 1, was: null });
  });

  it('sums everything by year and names the leading topic of each', () => {
    const r = buildRecap(nodes, 'all', near, NOW);
    expect(r.repos).toHaveLength(6);
    expect(r.columns.map((c) => c.key)).toEqual(['2024', '2025', '2026']);
    expect(r.topics[0]).toEqual({ clusterId: 1, total: 3, counts: [2, 1, 0] });
    expect(r.path).toEqual([{ year: '2024', clusterId: 1 }, { year: '2025', clusterId: 1 }, { year: '2026', clusterId: 2 }]);
  });

  it('brings back only old stars that are still maintained and near a recent one', () => {
    const r = buildRecap(nodes, 'all', near, NOW);
    expect(r.rediscover.map((x) => [x.repo.id, x.because.id])).toEqual([[1, 5]]);
  });

  it('has nothing to say without dates', () => {
    const r = buildRecap([repo(1, null, 1)], 'all', new Map(), NOW);
    expect(r).toMatchObject({ repos: [], topics: [], focus: null, busiest: null, path: [], opened: [], rediscover: [] });
  });
});
