/** What a collection says about a period: the facts behind the Recap page. Pure, so it can be tested. */
import type { WeightedNeighbor } from './graph/path';
import type { GraphNode } from './types';

/** A calendar year such as `2026`, or everything. */
export type Period = 'all' | string;

export interface Column {
  /** `2026` or `2026-03`. */
  key: string;
  from: string;
  to: string;
}
export interface TopicRow {
  clusterId: number;
  total: number;
  counts: number[];
}
export interface Rediscovery {
  repo: GraphNode;
  /** The recently starred repository it is closest to. */
  because: GraphNode;
}
export interface Recap {
  period: Period;
  /** Repositories starred in the period, oldest first. */
  repos: GraphNode[];
  /** Starred before the period began. */
  before: GraphNode[];
  columns: Column[];
  topics: TopicRow[];
  /** The leading topic of the period, and of the one before it when that differs. */
  focus: { now: number; was: number | null } | null;
  /** The leading topic of every year with stars, oldest first. */
  path: { year: string; clusterId: number }[];
  /** The month with the most stars; several when they tie. */
  busiest: { months: string[]; count: number } | null;
  /** Topics whose first repository was starred in this period, with that repository. */
  opened: { clusterId: number; repo: GraphNode }[];
  rediscover: Rediscovery[];
}

const MAX_REDISCOVER = 5;
const MONTH_MS = 30 * 86_400_000;
/** Older than this counts as forgotten. */
const OLD_MONTHS = 12;
/** Pushed to within this long counts as alive. */
const ALIVE_MONTHS = 3;
/** What was starred within this long counts as a current interest. */
const CURRENT_MONTHS = 6;
/** From this many years on, a column is a year; below that it is a month. */
const YEAR_COLUMNS_FROM = 3;

export const recapYears = (nodes: readonly GraphNode[]): string[] =>
  [...new Set(nodes.flatMap((n) => (n.starred_at ? [n.starred_at.slice(0, 4)] : [])))].sort().reverse();

/** The year asked for, or everything when there are no stars in it. */
export const readPeriod = (value: string | null, years: readonly string[]): Period => (value && years.includes(value) ? value : 'all');

const byStarred = (a: GraphNode, b: GraphNode) => (a.starred_at! < b.starred_at! ? -1 : a.starred_at! > b.starred_at! ? 1 : a.id - b.id);

const monthsOf = (year: string): Column[] =>
  Array.from({ length: 12 }, (_, i) => `${year}-${String(i + 1).padStart(2, '0')}`).map((key) => ({ key, from: key, to: key }));

const topTopic = (repos: readonly GraphNode[]): number | null => {
  const counts = new Map<number, number>();
  for (const { cluster_id: id } of repos) if (id != null) counts.set(id, (counts.get(id) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1] || a[0] - b[0])[0]?.[0] ?? null;
};

/** Old stars that are still maintained and sit next to something starred lately. */
const findRediscoveries = (starred: readonly GraphNode[], pool: readonly GraphNode[], neighbors: ReadonlyMap<number, readonly WeightedNeighbor[]>, now: number): Rediscovery[] => {
  const age = (value: string | null | undefined) => (value ? (now - Date.parse(value)) / MONTH_MS : Infinity);
  const current = new Map(starred.filter((n) => age(n.starred_at) <= CURRENT_MONTHS).map((n) => [n.id, n]));
  return pool
    .filter((n) => age(n.starred_at) >= OLD_MONTHS && age(n.last_commit_time) <= ALIVE_MONTHS && !n.archived)
    .flatMap((repo) => {
      const near = (neighbors.get(repo.id) ?? []).filter((n) => current.has(n.id)).sort((a, b) => b.weight - a.weight)[0];
      return near ? [{ repo, because: current.get(near.id)!, weight: near.weight }] : [];
    })
    .sort((a, b) => b.weight - a.weight || b.repo.stargazers_count - a.repo.stargazers_count)
    .slice(0, MAX_REDISCOVER)
    .map(({ repo, because }) => ({ repo, because }));
};

export const buildRecap = (nodes: readonly GraphNode[], period: Period, neighbors: ReadonlyMap<number, readonly WeightedNeighbor[]>, now: number): Recap => {
  const starred = nodes.filter((n) => n.starred_at).sort(byStarred);
  const inYear = (year: string) => starred.filter((n) => n.starred_at!.startsWith(year));
  const repos = period === 'all' ? starred : inYear(period);
  const before = period === 'all' ? [] : starred.filter((n) => n.starred_at!.slice(0, 4) < period);
  const years = recapYears(starred).reverse();

  const columns = period !== 'all' ? monthsOf(period) : years.length >= YEAR_COLUMNS_FROM ? years.map((y) => ({ key: y, from: `${y}-01`, to: `${y}-12` })) : years.flatMap(monthsOf);
  const columnOf = (n: GraphNode) => columns.findIndex((c) => n.starred_at!.startsWith(c.key));
  const rows = new Map<number, TopicRow>();
  const months = new Map<string, number>();
  for (const n of repos) {
    const month = n.starred_at!.slice(0, 7);
    months.set(month, (months.get(month) ?? 0) + 1);
    if (n.cluster_id == null) continue;
    let row = rows.get(n.cluster_id);
    if (!row) rows.set(n.cluster_id, (row = { clusterId: n.cluster_id, total: 0, counts: columns.map(() => 0) }));
    row.total += 1;
    row.counts[columnOf(n)] += 1;
  }

  // For everything, "now" is the latest year; for a year, the one before it.
  const latest = period === 'all' ? years[years.length - 1] : period;
  const nowTopic = latest ? topTopic(inYear(latest)) : null;
  const wasTopic = latest ? topTopic(period === 'all' ? starred.filter((n) => n.starred_at!.slice(0, 4) < latest) : inYear(String(Number(latest) - 1))) : null;

  const seen = new Set(before.flatMap((n) => (n.cluster_id == null ? [] : [n.cluster_id])));
  const opened: Recap['opened'] = [];
  for (const repo of repos) {
    if (repo.cluster_id == null || seen.has(repo.cluster_id)) continue;
    seen.add(repo.cluster_id);
    opened.push({ clusterId: repo.cluster_id, repo });
  }

  const most = Math.max(0, ...months.values());
  return {
    period,
    repos,
    before,
    columns,
    topics: [...rows.values()].sort((a, b) => b.total - a.total || a.clusterId - b.clusterId),
    focus: nowTopic == null ? null : { now: nowTopic, was: wasTopic === nowTopic ? null : wasTopic },
    path: years.flatMap((year) => {
      const clusterId = topTopic(inYear(year));
      return clusterId == null ? [] : [{ year, clusterId }];
    }),
    busiest: most ? { months: [...months].filter(([, count]) => count === most).map(([month]) => month), count: most } : null,
    opened,
    rediscover: findRediscoveries(starred, repos, neighbors, now),
  };
};
