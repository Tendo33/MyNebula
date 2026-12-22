/**
 * The one force simulation behind the map, used by the offline layout (`pipeline/layout.ts`) and by the
 * browser when a node is dragged or `graph.json` ships without coordinates.
 *
 * Every group settles into its own island. Islands keep clear of each other, with extra room above and
 * below for the group's name.
 */
import {
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type Simulation,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from 'd3-force';

import { LAYOUT_PHYSICS as P } from './graph-contract.ts';

export interface LayoutNode extends SimulationNodeDatum {
  id: number;
  cluster_id: number | null;
  radius: number;
}

export interface LayoutLink<N extends LayoutNode> extends SimulationLinkDatum<N> {
  source: N;
  target: N;
  sourceId: number;
  targetId: number;
  weight: number;
}

interface Island {
  x: number;
  y: number;
  n: number;
  r: number;
  dx: number;
  dy: number;
}

const groupForce = <N extends LayoutNode>() => {
  let nodes: N[] = [];
  const force = (alpha: number) => {
    const islands = new Map<number, Island>();
    for (const node of nodes) {
      if (node.cluster_id == null) continue;
      let island = islands.get(node.cluster_id);
      if (!island) islands.set(node.cluster_id, (island = { x: 0, y: 0, n: 0, r: 0, dx: 0, dy: 0 }));
      island.x += node.x!;
      island.y += node.y!;
      island.n += 1;
      island.r += (node.radius * P.collideRadiusScale + P.collidePadding) ** 2;
    }
    const list = [...islands.values()];
    for (const i of list) {
      i.x /= i.n;
      i.y /= i.n;
      i.r = Math.sqrt(i.r * P.islandFill);
    }
    for (let a = 0; a < list.length; a += 1) {
      for (let b = a + 1; b < list.length; b += 1) {
        const [p, q] = [list[a], list[b]];
        const need = p.r + q.r + P.islandGap;
        const dx = q.x - p.x || 0.01;
        const dy = q.y - p.y || 0.01;
        const reach = Math.hypot(dx / need, dy / (need + P.islandLabelGap));
        if (reach >= 1) continue;
        const push = ((1 - reach) * need * P.islandPush * alpha) / (Math.hypot(dx, dy) * (p.n + q.n));
        p.dx -= dx * push * q.n;
        p.dy -= dy * push * q.n;
        q.dx += dx * push * p.n;
        q.dy += dy * push * p.n;
      }
    }
    const pull = alpha * P.clusterCohesion;
    for (const node of nodes) {
      const island = node.cluster_id == null ? undefined : islands.get(node.cluster_id);
      if (!island) continue;
      node.vx! += (island.x - node.x!) * pull + island.dx;
      node.vy! += (island.y - node.y!) * pull + island.dy;
    }
  };
  force.initialize = (next: N[]) => {
    nodes = next;
  };
  return force;
};

export const createLayoutSimulation = <N extends LayoutNode>(nodes: N[], links: LayoutLink<N>[]): Simulation<N, LayoutLink<N>> => {
  const degree = new Map<number, number>();
  for (const l of links) {
    degree.set(l.sourceId, (degree.get(l.sourceId) ?? 0) + 1);
    degree.set(l.targetId, (degree.get(l.targetId) ?? 0) + 1);
  }
  return forceSimulation<N, LayoutLink<N>>(nodes)
    .alphaDecay(P.alphaDecay)
    .velocityDecay(P.velocityDecay)
    .force(
      'link',
      forceLink<N, LayoutLink<N>>(links)
        .distance((l) => P.linkDistanceBase + (1 - l.weight) * P.linkDistanceSpan + (l.source.radius + l.target.radius) * P.linkRadiusScale)
        .strength((l) => {
          const strength = (P.linkStrengthBase + l.weight * P.linkStrengthSpan) / Math.min(degree.get(l.sourceId) ?? 1, degree.get(l.targetId) ?? 1);
          return l.source.cluster_id === l.target.cluster_id ? strength : strength * P.crossLinkScale;
        }),
    )
    .force('charge', forceManyBody<N>().strength((n) => P.chargeBase + n.radius * P.chargeRadiusFactor).distanceMax(P.chargeMaxDistance))
    .force('collide', forceCollide<N>((n) => n.radius * P.collideRadiusScale + P.collidePadding).strength(P.collideStrength).iterations(P.collideIterations))
    .force('group', groupForce<N>())
    .force('x', forceX<N>(0).strength(P.centerStrengthX))
    .force('y', forceY<N>(0).strength(P.centerStrengthY))
    .stop();
};
