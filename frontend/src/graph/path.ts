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
 * Identify cross-community bridge repositories: nodes that connect their own cluster
 * to at least 2 distinct external clusters (or >= 1 external cluster with >= 2 cross edges).
 */
export const computeBridgeRepos = (
  nodes: readonly GraphNode[],
  adj: ReadonlyMap<number, readonly WeightedNeighbor[]>,
): Map<number, BridgeInfo> => {
  const clusterOf = new Map<number, number | null>(nodes.map((n) => [n.id, n.cluster_id]));
  const bridges = new Map<number, BridgeInfo>();
  for (const node of nodes) {
    if (node.cluster_id == null) continue;
    const extWeights = new Map<number, number>();
    let crossEdges = 0;
    let crossWeight = 0;
    for (const nb of adj.get(node.id) ?? []) {
      const nbCluster = clusterOf.get(nb.id);
      if (nbCluster == null || nbCluster === node.cluster_id) continue;
      crossEdges += 1;
      crossWeight += nb.weight;
      extWeights.set(nbCluster, (extWeights.get(nbCluster) ?? 0) + nb.weight);
    }
    if (extWeights.size >= 2) {
      const externalClusters = [...extWeights.entries()]
        .sort((a, b) => b[1] - a[1] || a[0] - b[0])
        .map(([cid]) => cid);
      bridges.set(node.id, { externalClusters, crossEdges, crossWeight });
    }
  }
  return bridges;
};

/**
 * Calibrated strongest-connection path using Dijkstra over `-ln(clamp(weight)) + hopBias`.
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
  // Simple priority array is plenty fast for graphs up to 10k nodes
  const pq: { id: number; c: number }[] = [{ id: startId, c: 0 }];

  while (pq.length) {
    let bestIdx = 0;
    for (let i = 1; i < pq.length; i += 1) {
      if (pq[i].c < pq[bestIdx].c) bestIdx = i;
    }
    const cur = pq[bestIdx];
    pq[bestIdx] = pq[pq.length - 1];
    pq.pop();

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
