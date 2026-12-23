import { readCsvParam, writeCsvParam } from '../graph/route';
import { isOperatorOnlyQuery } from '../search';
import type { SearchHits } from '../searchIndex';
import type { GraphNode } from '../types';

export type SortField = 'relevance' | 'name' | 'language' | 'stargazers_count' | 'starred_at' | 'cluster' | 'summary' | 'last_commit_time';
export interface SortConfig {
  field: SortField;
  direction: 'asc' | 'desc';
}

export const DEFAULT_SORT: SortConfig = { field: 'starred_at', direction: 'desc' };
export const DATA_PAGE_SIZES = [25, 50, 100] as const;

const SORT_FIELDS = new Set<string>(['relevance', 'name', 'language', 'stargazers_count', 'starred_at', 'cluster', 'summary', 'last_commit_time']);
const MONTH = /^\d{4}-\d{2}$/;

/** Words rank by relevance; without them the newest stars come first. */
export const defaultSort = (query: string): SortConfig =>
  query.trim() && !isOperatorOnlyQuery(query) ? { field: 'relevance', direction: 'desc' } : DEFAULT_SORT;

/** Keep a sort the user picked; follow the query while they have not picked one. */
export const sortForQuery = (sort: SortConfig, before: string, after: string): SortConfig => {
  const old = defaultSort(before);
  const untouched = sort.field === 'relevance' || (sort.field === old.field && sort.direction === old.direction);
  return untouched ? defaultSort(after) : sort;
};

export const readSort = (params: URLSearchParams): SortConfig => {
  const fallback = defaultSort(params.get('q') ?? '');
  const raw = params.get('sort');
  const dir = params.get('dir');
  return {
    field: raw && SORT_FIELDS.has(raw) ? (raw as SortField) : fallback.field,
    direction: dir === 'asc' || dir === 'desc' ? dir : raw ? DEFAULT_SORT.direction : fallback.direction,
  };
};

export const writeSort = (params: URLSearchParams, sort: SortConfig): void => {
  const fallback = defaultSort(params.get('q') ?? '');
  if (sort.field === fallback.field && sort.direction === fallback.direction) return;
  params.set('sort', sort.field);
  params.set('dir', sort.direction);
};

export const readPage = (params: URLSearchParams): number => {
  const page = Number.parseInt(params.get('page') ?? '', 10);
  return Number.isFinite(page) && page > 0 ? page : 1;
};

export const readPageSize = (params: URLSearchParams): number => {
  const size = Number.parseInt(params.get('size') ?? '', 10);
  return (DATA_PAGE_SIZES as readonly number[]).includes(size) ? size : DATA_PAGE_SIZES[0];
};

export const pageContaining = (ids: readonly number[], id: number, pageSize: number): number | null => {
  if (pageSize < 1) return null;
  const idx = ids.indexOf(id);
  return idx < 0 ? null : Math.floor(idx / pageSize) + 1;
};

export const starMonth = (v: string | null | undefined): string | null => (v && MONTH.test(v.slice(0, 7)) ? v.slice(0, 7) : null);
export const readMonth = (params: URLSearchParams): string | null => {
  const m = params.get('month');
  return m && MONTH.test(m) ? m : null;
};

export const readLanguages = (p: URLSearchParams) => readCsvParam(p, 'languages', 'language');
export const writeLanguages = (p: URLSearchParams, v: Iterable<string>) => writeCsvParam(p, 'languages', 'language', v);
export const readLists = (p: URLSearchParams) => readCsvParam(p, 'lists', 'list');
export const writeLists = (p: URLSearchParams, v: Iterable<string>) => writeCsvParam(p, 'lists', 'list', v);

export interface DataQuery {
  query: string;
  clusters: Set<number>;
  languages: Set<string>;
  lists?: Set<string>;
  month: string | null;
  topic: string | null;
}

export const filterRepos = (nodes: GraphNode[], q: DataQuery, hits?: ReadonlyMap<number, unknown>): GraphNode[] => {
  const topic = q.topic?.trim().toLowerCase();
  const searching = q.query.trim() !== '';
  const lists = q.lists;
  return nodes.filter(
    (n) =>
      (!q.clusters.size || (n.cluster_id != null && q.clusters.has(n.cluster_id))) &&
      (!q.languages.size || (n.language != null && q.languages.has(n.language))) &&
      (!lists?.size || n.star_list_ids.some((id) => lists.has(id))) &&
      (!searching || hits?.has(n.id)) &&
      (!q.month || n.starred_at?.startsWith(q.month)) &&
      (!topic || (n.topics ?? []).some((v) => v.trim().toLowerCase() === topic)),
  );
};

export const clusterFacetCounts = (nodes: GraphNode[], q: DataQuery, hits?: ReadonlyMap<number, unknown>): Map<number, number> => {
  const counts = new Map<number, number>();
  for (const n of filterRepos(nodes, { ...q, clusters: new Set() }, hits)) {
    if (n.cluster_id != null) counts.set(n.cluster_id, (counts.get(n.cluster_id) ?? 0) + 1);
  }
  return counts;
};

const SORT_KEYS: Record<Exclude<SortField, 'relevance'>, (n: GraphNode) => string | number | null | undefined> = {
  name: (n) => n.name.toLowerCase(),
  language: (n) => n.language?.toLowerCase() ?? null,
  stargazers_count: (n) => n.stargazers_count,
  starred_at: (n) => n.starred_at,
  cluster: (n) => n.cluster_id,
  summary: (n) => (n.ai_summary || n.description || '').trim().toLowerCase() || null,
  last_commit_time: (n) => n.last_commit_time,
};

export const sortRepos = (nodes: GraphNode[], sort: SortConfig, hits?: SearchHits): GraphNode[] => {
  if (sort.field === 'relevance') {
    const order = new Map([...(hits?.keys() ?? [])].map((id, i) => [id, i]));
    return [...nodes].sort((a, b) => (order.get(a.id) ?? Infinity) - (order.get(b.id) ?? Infinity) || a.id - b.id);
  }
  const key = SORT_KEYS[sort.field];
  const dir = sort.direction === 'asc' ? 1 : -1;
  return [...nodes].sort((a, b) => {
    const va = key(a);
    const vb = key(b);
    if (va == null || vb == null) return va == null && vb == null ? dir * (a.id - b.id) : va == null ? 1 : -1;
    return va < vb ? -dir : va > vb ? dir : dir * (a.id - b.id);
  });
};

/** Numbers and dates start with the largest or newest; words start at A. */
const DESC_FIRST = new Set<SortField>(['relevance', 'stargazers_count', 'starred_at', 'last_commit_time']);
export const firstSort = (field: SortField): SortConfig => ({ field, direction: DESC_FIRST.has(field) ? 'desc' : 'asc' });

export const nextSort = (prev: SortConfig, field: SortField): SortConfig =>
  prev.field === field ? { field, direction: prev.direction === 'asc' ? 'desc' : 'asc' } : firstSort(field);

