/** What sets a few repositories apart: the logic behind the compare page. */
import type { GraphNode } from './types';

export const MAX_COMPARE = 4;

export const readCompareIds = (params: URLSearchParams, known: ReadonlyMap<number, unknown>): number[] =>
  [...new Set((params.get('ids') ?? '').split(',').map((v) => Number.parseInt(v, 10)))].filter((id) => known.has(id)).slice(0, MAX_COMPARE);

export interface TagSplit {
  shared: string[];
  /** Per repository, in order: tags none of the others has. */
  own: string[][];
}

/** Split tags into those everyone has and those only one has. Tags some share are left out: they decide nothing. */
export const splitTags = (repos: GraphNode[], normalize: (tag: string) => string): TagSplit => {
  const maps = repos.map((r) => {
    const map = new Map<string, string>();
    for (const tag of [...(r.ai_tags ?? []), ...(r.topics ?? [])]) {
      const key = normalize(tag);
      if (key && !map.has(key)) map.set(key, tag.trim());
    }
    return map;
  });
  if (repos.length < 2) return { shared: [], own: maps.map((m) => [...m.values()]) };
  return {
    shared: [...maps[0]].filter(([key]) => maps.every((m) => m.has(key))).map(([, tag]) => tag),
    own: maps.map((m, i) => [...m].filter(([key]) => !maps.some((other, j) => j !== i && other.has(key))).map(([, tag]) => tag)),
  };
};

/** Index of the single largest value, or -1 when there is nothing to compare or a tie. */
export const leader = (values: (number | string | null | undefined)[]): number => {
  const known = values.filter((v) => v != null && v !== '');
  if (known.length < 2) return -1;
  const top = known.reduce((a, b) => (b! > a! ? b : a));
  return known.filter((v) => v === top).length === 1 ? values.indexOf(top) : -1;
};

/** Repositories closest to all the chosen ones together, best first. */
export const closestToAll = (ids: readonly number[], neighbors: ReadonlyMap<number, readonly { id: number; weight: number }[]>, limit: number): number[] => {
  const scores = new Map<number, number>();
  for (const id of ids) for (const n of neighbors.get(id) ?? []) if (!ids.includes(n.id)) scores.set(n.id, (scores.get(n.id) ?? 0) + n.weight);
  return [...scores].sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, limit).map(([id]) => id);
};
