import type { EdgeSignals, GraphEdge, GraphNode } from '../types';

export interface WeightedNeighbor {
  id: number;
  weight: number;
  signals?: EdgeSignals;
}

export interface BridgeInfo {
  externalClusters: number[];
  crossEdges: number;
  crossWeight: number;
  /** Guimera-Amaral weighted participation coefficient in [0, 1]. */
  participation: number;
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
  for (const edge of edges) {
    const [s, t, weight, signals] = edge;
    if (s === t) continue;
    let ls = map.get(s);
    if (!ls) map.set(s, (ls = []));
    ls.push(signals ? { id: t, weight, signals } : { id: t, weight });
    let lt = map.get(t);
    if (!lt) map.set(t, (lt = []));
    lt.push(signals ? { id: s, weight, signals } : { id: s, weight });
  }
  for (const list of map.values()) list.sort((a, b) => b.weight - a.weight || a.id - b.id);
  return map;
};

/**
 * Identify high-value cross-community bridge repositories using the weighted
 * Guimera-Amaral participation coefficient:
 *   P_i = 1 - sum_c (w_{i,c} / w_i)^2
 * Requires connecting to >= 2 external clusters, P_i >= 0.42, and external weight
 * ratio >= 0.25 so noisy single-weak-edge repos are excluded.
 */
export const computeBridgeRepos = (
  nodes: readonly GraphNode[],
  adj: ReadonlyMap<number, readonly WeightedNeighbor[]>,
): Map<number, BridgeInfo> => {
  const clusterOf = new Map<number, number | null>(nodes.map((n) => [n.id, n.cluster_id]));
  const bridges = new Map<number, BridgeInfo>();
  for (const node of nodes) {
    if (node.cluster_id == null) continue;
    const weightsByCluster = new Map<number, number>();
    const extWeights = new Map<number, number>();
    let totalWeight = 0;
    let crossEdges = 0;
    let crossWeight = 0;
    for (const nb of adj.get(node.id) ?? []) {
      const nbCluster = clusterOf.get(nb.id);
      if (nbCluster == null) continue;
      totalWeight += nb.weight;
      weightsByCluster.set(nbCluster, (weightsByCluster.get(nbCluster) ?? 0) + nb.weight);
      if (nbCluster !== node.cluster_id) {
        crossEdges += 1;
        crossWeight += nb.weight;
        extWeights.set(nbCluster, (extWeights.get(nbCluster) ?? 0) + nb.weight);
      }
    }
    if (extWeights.size < 2 || totalWeight <= 0) continue;
    let sumSq = 0;
    for (const w of weightsByCluster.values()) {
      const ratio = w / totalWeight;
      sumSq += ratio * ratio;
    }
    const participation = Math.max(0, Math.min(1, 1 - sumSq));
    const extRatio = crossWeight / totalWeight;
    if (participation >= 0.42 && extRatio >= 0.25) {
      const externalClusters = [...extWeights.entries()]
        .sort((a, b) => b[1] - a[1] || a[0] - b[0])
        .map(([cid]) => cid);
      bridges.set(node.id, {
        externalClusters,
        crossEdges,
        crossWeight,
        participation: Math.round(participation * 100) / 100,
      });
    }
  }
  return bridges;
};

/** Compact binary min-heap for O((V + E) log V) Dijkstra shortest/strongest paths. */
class MinHeap {
  private readonly items: { id: number; c: number }[] = [];

  get size(): number {
    return this.items.length;
  }

  push(entry: { id: number; c: number }): void {
    const arr = this.items;
    arr.push(entry);
    let i = arr.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (arr[p].c <= arr[i].c) break;
      const tmp = arr[p];
      arr[p] = arr[i];
      arr[i] = tmp;
      i = p;
    }
  }

  pop(): { id: number; c: number } | undefined {
    const arr = this.items;
    if (!arr.length) return undefined;
    const top = arr[0];
    const last = arr.pop()!;
    if (arr.length) {
      arr[0] = last;
      let i = 0;
      const n = arr.length;
      for (;;) {
        const l = (i << 1) + 1;
        const r = l + 1;
        let smallest = i;
        if (l < n && arr[l].c < arr[smallest].c) smallest = l;
        if (r < n && arr[r].c < arr[smallest].c) smallest = r;
        if (smallest === i) break;
        const tmp = arr[i];
        arr[i] = arr[smallest];
        arr[smallest] = tmp;
        i = smallest;
      }
    }
    return top;
  }
}

/**
 * Calibrated strongest-connection path using binary-heap Dijkstra over `-ln(clamp(weight)) + hopBias`.
 * Prefers high-weight semantic bridges over weak single-language shortcuts while staying concise.
 */
export const findStrongestPath = (
  adj: ReadonlyMap<number, readonly WeightedNeighbor[]>,
  startId: number,
  targetId: number,
): SemanticPath | null => {
  if (startId === targetId) return { nodes: [startId], weights: [] };
  if (!adj.has(startId) || !adj.has(targetId)) return null;

  const cost = new Map<number, number>([[startId, 0]]);
  const parent = new Map<number, { prev: number; weight: number }>();
  const visited = new Set<number>();
  const pq = new MinHeap();
  pq.push({ id: startId, c: 0 });

  while (pq.size) {
    const cur = pq.pop()!;
    if (visited.has(cur.id)) continue;
    visited.add(cur.id);
    if (cur.id === targetId) break;

    for (const { id: v, weight } of adj.get(cur.id) ?? []) {
      if (visited.has(v)) continue;
      const w = Math.max(0.05, Math.min(0.99, weight));
      const nextCost = cur.c + -Math.log(w) + 0.12;
      if (nextCost < (cost.get(v) ?? Infinity)) {
        cost.set(v, nextCost);
        parent.set(v, { prev: cur.id, weight });
        pq.push({ id: v, c: nextCost });
      }
    }
  }

  if (!parent.has(targetId)) return null;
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

export interface DiscoveryCandidate {
  id: number;
  score: number;
  via: number[];
  /** Total count of shared 1-hop semantic neighbors supporting this 2-hop candidate. */
  viaCount: number;
}

/**
 * 2-hop personalized semantic neighborhood discovery (Adamic-Adar / degree-damped
 * random walk): surfaces kindred repositories strongly connected via shared semantic
 * neighbors that are not already direct 1-hop edges.
 */
export const discoverSemanticNeighborhood = (
  seedId: number,
  adj: ReadonlyMap<number, readonly WeightedNeighbor[]>,
  limit = 8,
): DiscoveryCandidate[] => {
  const firstHop = adj.get(seedId);
  if (!firstHop?.length) return [];

  const direct = new Set<number>([seedId]);
  for (const nb of firstHop) direct.add(nb.id);

  const acc = new Map<number, { score: number; via: { id: number; contrib: number }[] }>();
  for (const nb of firstHop) {
    const secondHop = adj.get(nb.id);
    if (!secondHop?.length) continue;
    const damp = 1 / Math.sqrt(Math.max(1, secondHop.length));
    for (const cand of secondHop) {
      if (direct.has(cand.id)) continue;
      const contrib = nb.weight * cand.weight * damp;
      let entry = acc.get(cand.id);
      if (!entry) {
        entry = { score: 0, via: [] };
        acc.set(cand.id, entry);
      }
      entry.score += contrib;
      entry.via.push({ id: nb.id, contrib });
    }
  }

  return [...acc.entries()]
    .map(([id, data]) => {
      data.via.sort((a, b) => b.contrib - a.contrib || a.id - b.id);
      // Small bonus for being supported by >= 2 independent intermediate neighbors
      const multiPathBoost = data.via.length >= 2 ? 1.15 : 1;
      const rawScore = data.score * multiPathBoost;
      return {
        id,
        rawScore,
        viaCount: data.via.length,
        via: data.via.slice(0, 3).map((v) => v.id),
      };
    })
    .sort((a, b) => b.rawScore - a.rawScore || b.viaCount - a.viaCount || a.id - b.id)
    .slice(0, limit)
    .map(({ id, rawScore, via, viaCount }) => ({
      id,
      score: Math.round(rawScore * 1000) / 1000,
      via,
      viaCount,
    }));
};
