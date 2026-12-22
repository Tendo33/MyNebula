import type { GraphPayload } from '../types';

export interface GraphLink {
  nodeId: number | null;
  clusters: number[];
  subcluster?: string | null;
  bridgesOnly?: boolean;
  lists: string[];
  languages: string[];
  query: string;
  from: string | null;
  to: string | null;
  path?: [number, number] | null;
}

const MONTH = /^\d{4}-\d{2}$/;
const month = (v: string | null): string | null => (v && MONTH.test(v) ? v : null);

const readPathParam = (params: URLSearchParams): [number, number] | null => {
  const parts = (params.get('path') ?? '')
    .split(',')
    .map((v) => Number.parseInt(v.trim(), 10))
    .filter(Number.isFinite);
  return parts.length === 2 && parts[0] !== parts[1] ? [parts[0], parts[1]] : null;
};

export const readCsvParam = (params: URLSearchParams, plural: string, singular: string): string[] =>
  (params.get(plural) ?? params.get(singular) ?? '').split(',').map((v) => v.trim()).filter(Boolean);

export const writeCsvParam = (params: URLSearchParams, plural: string, singular: string, values: Iterable<string>): void => {
  const list = [...new Set(values)].sort();
  if (list.length === 1) params.set(singular, list[0]);
  else if (list.length > 1) params.set(plural, list.join(','));
};

/** Clusters a link points at today: known ids stay, retired ids open where their repos went. */
export const currentClusters = (ids: Iterable<number>, data: Pick<GraphPayload, 'clusters' | 'cluster_aliases'>): number[] => {
  const known = new Set(data.clusters.map((c) => c.id));
  return [...new Set([...ids].flatMap((id) => (known.has(id) ? [id] : (data.cluster_aliases?.[id] ?? []))))].filter((id) => known.has(id));
};

export const readGraphLink = (params: URLSearchParams): GraphLink => {
  const nodeId = Number.parseInt(params.get('node') ?? '', 10);
  const sub = params.get('sub')?.trim() || null;
  const bridgesOnly = params.get('bridges') === '1';
  return {
    nodeId: Number.isFinite(nodeId) ? nodeId : null,
    clusters: readCsvParam(params, 'clusters', 'cluster').map((v) => Number.parseInt(v, 10)).filter(Number.isFinite),
    ...(sub ? { subcluster: sub } : {}),
    ...(bridgesOnly ? { bridgesOnly: true } : {}),
    lists: readCsvParam(params, 'lists', 'list'),
    languages: readCsvParam(params, 'languages', 'language'),
    query: params.get('q') ?? params.get('tag') ?? '',
    from: month(params.get('from')),
    to: month(params.get('to')),
    path: readPathParam(params),
  };
};

const SHARED_KEYS = ['q', 'node', 'cluster', 'clusters', 'sub', 'bridges', 'list', 'lists', 'language', 'languages'] as const;

export const sharedViewParams = (params: URLSearchParams): URLSearchParams => {
  const next = new URLSearchParams();
  for (const key of SHARED_KEYS) {
    const value = key === 'q' ? params.get('q') || params.get('tag') : params.get(key);
    if (value) next.set(key, value);
  }
  return next;
};

export const writeGraphLink = (link: GraphLink): URLSearchParams => {
  const params = new URLSearchParams();
  if (link.nodeId != null) params.set('node', String(link.nodeId));
  const clusters = [...new Set(link.clusters)].sort((a, b) => a - b);
  if (clusters.length === 1) params.set('cluster', String(clusters[0]));
  else if (clusters.length > 1) params.set('clusters', clusters.join(','));
  if (link.subcluster) params.set('sub', link.subcluster);
  if (link.bridgesOnly) params.set('bridges', '1');
  const lists = [...new Set(link.lists)].sort();
  if (lists.length) params.set('lists', lists.join(','));
  writeCsvParam(params, 'languages', 'language', link.languages);
  if (link.query.trim()) params.set('q', link.query.trim());
  if (link.from) params.set('from', link.from);
  if (link.to) params.set('to', link.to);
  if (link.path) params.set('path', `${link.path[0]},${link.path[1]}`);
  return params;
};

export const timeRangeFromMonths = (timeline: { date: string }[], from: string | null, to: string | null): [number, number] | null => {
  if (!from && !to) return null;
  const start = from ?? to!;
  const end = to ?? from!;
  const [lo, hi] = start <= end ? [start, end] : [end, start];
  let first = -1;
  let last = -1;
  timeline.forEach((p, i) => {
    if (p.date >= lo && p.date <= hi) {
      if (first < 0) first = i;
      last = i;
    }
  });
  return first < 0 || (first === 0 && last === timeline.length - 1) ? null : [first, last];
};

export const monthsFromTimeRange = (timeline: { date: string }[], range: [number, number] | null) =>
  range ? { from: timeline[range[0]]?.date ?? null, to: timeline[range[1]]?.date ?? null } : { from: null, to: null };
