/**
 * Offline deterministic force layout for MyNebula.
 *
 * Mirrors the frontend canvas physics (`d3-force`) so `graph.json` ships with
 * precomputed, persistent `(x, y)` coordinates:
 * - Zero startup layout jitter in the browser (instant settled map)
 * - Incremental warm-start: existing repos keep their geographic muscle memory
 *   while newly starred repos relax smoothly from their neighbours' centroid.
 */

import {
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from 'd3-force';

import type { Edge } from './graph.ts';

export interface LayoutNodeInput {
  id: number;
  cluster_id: number | null;
  stargazers_count: number;
}

interface SimNode extends SimulationNodeDatum {
  id: number;
  cluster_id: number | null;
  radius: number;
  x: number;
  y: number;
}

interface SimLink extends SimulationLinkDatum<SimNode> {
  source: SimNode;
  target: SimNode;
  sourceId: number;
  targetId: number;
  weight: number;
}

const hash01 = (n: number, salt: number): number => {
  const x = Math.sin(n * 12.9898 + salt * 78.233) * 43758.5453;
  return x - Math.floor(x);
};

const nodeRadius = (stars: number): number => Math.min(26, 7 + Math.log10(Math.max(1, stars) + 1) * 4);

const clusterCohesion = (strength: number) => {
  let nodes: SimNode[] = [];
  const force = (alpha: number) => {
    const sums = new Map<number, { x: number; y: number; n: number }>();
    for (const node of nodes) {
      if (node.cluster_id == null) continue;
      const s = sums.get(node.cluster_id) ?? { x: 0, y: 0, n: 0 };
      s.x += node.x;
      s.y += node.y;
      s.n += 1;
      sums.set(node.cluster_id, s);
    }
    const k = alpha * strength;
    for (const node of nodes) {
      if (node.cluster_id == null) continue;
      const c = sums.get(node.cluster_id);
      if (!c || c.n < 2) continue;
      node.vx = (node.vx ?? 0) + (c.x / c.n - node.x) * k;
      node.vy = (node.vy ?? 0) + (c.y / c.n - node.y) * k;
    }
  };
  force.initialize = (next: SimNode[]) => {
    nodes = next;
  };
  return force;
};

const round1 = (v: number): number => Math.round(v * 10) / 10;

/**
 * Compute deterministic, persistent 2D coordinates for all graph nodes.
 * Reuses `previousCoords` when available so incremental syncs preserve layout stability.
 */
export const computeLayout = (
  nodes: readonly LayoutNodeInput[],
  edges: readonly Edge[],
  clusterIds: readonly number[],
  previousCoords?: Record<string, [number, number]>,
): Record<string, [number, number]> => {
  if (!nodes.length) return {};

  const prev = previousCoords ?? {};
  const sortedClusters = [...new Set(clusterIds)].sort((a, b) => a - b);
  const wedge = new Map(sortedClusters.map((cid, i) => [cid, (i / Math.max(sortedClusters.length, 1)) * Math.PI * 2]));

  // Precompute neighbor map & cluster centroids from previously known coordinates
  const adj = new Map<number, number[]>();
  const degree = new Map<number, number>();
  for (const [s, t] of edges) {
    if (s === t) continue;
    let ls = adj.get(s);
    if (!ls) adj.set(s, (ls = []));
    ls.push(t);
    let lt = adj.get(t);
    if (!lt) adj.set(t, (lt = []));
    lt.push(s);
    degree.set(s, (degree.get(s) ?? 0) + 1);
    degree.set(t, (degree.get(t) ?? 0) + 1);
  }

  const clusterPrevSums = new Map<number, { x: number; y: number; n: number }>();
  let reusedCount = 0;
  for (const n of nodes) {
    const p = prev[String(n.id)];
    if (Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1])) {
      reusedCount += 1;
      if (n.cluster_id != null) {
        const s = clusterPrevSums.get(n.cluster_id) ?? { x: 0, y: 0, n: 0 };
        s.x += p[0];
        s.y += p[1];
        s.n += 1;
        clusterPrevSums.set(n.cluster_id, s);
      }
    }
  }

  const simNodes: SimNode[] = nodes.map((n) => {
    const p = prev[String(n.id)];
    let x: number;
    let y: number;
    if (Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1])) {
      x = p[0];
      y = p[1];
    } else {
      // Warm-start new node near centroid of positioned neighbors, else cluster centroid, else deterministic wedge
      let nx = 0;
      let ny = 0;
      let nc = 0;
      for (const nb of adj.get(n.id) ?? []) {
        const np = prev[String(nb)];
        if (Array.isArray(np) && Number.isFinite(np[0]) && Number.isFinite(np[1])) {
          nx += np[0];
          ny += np[1];
          nc += 1;
        }
      }
      if (nc > 0) {
        const jitterAngle = hash01(n.id, 7) * Math.PI * 2;
        x = nx / nc + Math.cos(jitterAngle) * 14;
        y = ny / nc + Math.sin(jitterAngle) * 14;
      } else if (n.cluster_id != null && clusterPrevSums.has(n.cluster_id)) {
        const c = clusterPrevSums.get(n.cluster_id)!;
        const jitterAngle = hash01(n.id, 8) * Math.PI * 2;
        x = c.x / c.n + Math.cos(jitterAngle) * 24;
        y = c.y / c.n + Math.sin(jitterAngle) * 24;
      } else {
        const base = n.cluster_id != null ? wedge.get(n.cluster_id) : undefined;
        const angle = (base ?? hash01(n.id, 1) * Math.PI * 2) + (hash01(n.id, 2) - 0.5) * 0.9;
        const r = 12 + hash01(n.id, 3) * 48;
        x = Math.cos(angle) * r;
        y = Math.sin(angle) * r;
      }
    }
    return {
      id: n.id,
      cluster_id: n.cluster_id,
      radius: nodeRadius(n.stargazers_count),
      x,
      y,
    };
  });

  const byId = new Map(simNodes.map((n) => [n.id, n]));
  const simLinks: SimLink[] = [];
  for (const [s, t, weight] of edges) {
    const src = byId.get(s);
    const tgt = byId.get(t);
    if (!src || !tgt || s === t) continue;
    simLinks.push({ source: src, target: tgt, sourceId: s, targetId: t, weight });
  }

  const warmStart = reusedCount > 0 && reusedCount >= nodes.length * 0.7;
  const ticks = warmStart ? 80 : 240;

  const sim = forceSimulation<SimNode, SimLink>(simNodes)
    .alpha(warmStart ? 0.35 : 1)
    .alphaDecay(0.03)
    .alphaTarget(0)
    .velocityDecay(0.4)
    .force(
      'link',
      forceLink<SimNode, SimLink>(simLinks)
        .distance((l) => 24 + (1 - l.weight) * 110 + (l.source.radius + l.target.radius) * 0.6)
        .strength((l) => (0.3 + l.weight * 0.7) / Math.min(degree.get(l.sourceId) ?? 1, degree.get(l.targetId) ?? 1)),
    )
    .force('charge', forceManyBody<SimNode>().strength((n) => -40 - n.radius * 3).distanceMax(420))
    .force('collide', forceCollide<SimNode>((n) => n.radius + 2).strength(0.8).iterations(2))
    .force('cluster', clusterCohesion(0.12))
    .force('x', forceX<SimNode>(0).strength(0.035))
    .force('y', forceY<SimNode>(0).strength(0.035))
    .stop();

  for (let i = 0; i < ticks; i += 1) sim.tick();

  // Center coordinates around (0, 0) so fitTo stays cleanly balanced
  let cx = 0;
  let cy = 0;
  for (const n of simNodes) {
    cx += n.x;
    cy += n.y;
  }
  cx /= simNodes.length;
  cy /= simNodes.length;

  const out: Record<string, [number, number]> = {};
  for (const n of simNodes) {
    out[String(n.id)] = [round1(n.x - cx), round1(n.y - cy)];
  }
  return out;
};
