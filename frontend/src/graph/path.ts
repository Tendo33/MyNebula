import type { GraphEdge } from '../types';

export interface WeightedNeighbor {
  id: number;
  weight: number;
}

export interface SemanticPath {
  nodes: number[];
  weights: number[];
}

export const pathEdgeKey = (a: number, b: number): string => (a < b ? `${a}:${b}` : `${b}:${a}`);

export const pathEdgeSet = (nodes: readonly number[]): Set<string> => {
  const set = new Set<string>();
  for (let i = 0; i + 1 < nodes.length; i += 1) set.add(pathEdgeKey(nodes[i], nodes[i + 1]));
  return set;
};

/** Undirected adjacency list sorted by descending edge weight per node. */
export const buildWeightedAdjacency = (edges: readonly GraphEdge[]): Map<number, WeightedNeighbor[]> => {
  const map = new Map<number, WeightedNeighbor[]>();
  for (const [s, t, weight] of edges) {
    if (s === t) continue;
    let ls = map.get(s);
    if (!ls) map.set(s, (ls = []));
    ls.push({ id: t, weight });
    let lt = map.get(t);
    if (!lt) map.set(t, (lt = []));
    lt.push({ id: s, weight });
  }
  for (const list of map.values()) list.sort((a, b) => b.weight - a.weight || a.id - b.id);
  return map;
};

/**
 * Shortest-hop path between two repositories on the similarity graph.
 * Breaks ties among equal-length paths by preferring the highest cumulative edge weight.
 */
export const findShortestPath = (
  adj: ReadonlyMap<number, readonly WeightedNeighbor[]>,
  startId: number,
  targetId: number,
): SemanticPath | null => {
  if (startId === targetId) return { nodes: [startId], weights: [] };
  if (!adj.has(startId) || !adj.has(targetId)) return null;

  const dist = new Map<number, number>([[startId, 0]]);
  const bestWeight = new Map<number, number>([[startId, 0]]);
  const parent = new Map<number, { prev: number; weight: number }>();

  let frontier: number[] = [startId];
  let depth = 0;
  let foundDepth = -1;

  while (frontier.length && (foundDepth < 0 || depth < foundDepth)) {
    const nextDepth = depth + 1;
    const nextSet = new Set<number>();
    for (const u of frontier) {
      const uWeight = bestWeight.get(u) ?? 0;
      for (const { id: v, weight } of adj.get(u) ?? []) {
        const prevDist = dist.get(v);
        const candWeight = uWeight + weight;
        if (prevDist === undefined) {
          dist.set(v, nextDepth);
          bestWeight.set(v, candWeight);
          parent.set(v, { prev: u, weight });
          nextSet.add(v);
          if (v === targetId) foundDepth = nextDepth;
        } else if (prevDist === nextDepth && candWeight > (bestWeight.get(v) ?? -1)) {
          bestWeight.set(v, candWeight);
          parent.set(v, { prev: u, weight });
        }
      }
    }
    frontier = [...nextSet];
    depth = nextDepth;
  }

  if (foundDepth < 0) return null;
  const nodes: number[] = [];
  const weights: number[] = [];
  let cur = targetId;
  while (cur !== startId) {
    nodes.push(cur);
    const step = parent.get(cur);
    if (!step) return null;
    weights.push(step.weight);
    cur = step.prev;
  }
  nodes.push(startId);
  nodes.reverse();
  weights.reverse();
  return { nodes, weights };
};
