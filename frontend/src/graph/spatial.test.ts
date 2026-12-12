import { describe, expect, it } from 'vitest';
import { SpatialGrid } from './spatial.ts';

interface MockNode {
  id: number;
  x: number;
  y: number;
  radius: number;
  visible: boolean;
}

describe('SpatialGrid', () => {
  it('matches brute-force nearest hit-test across dense random layouts', () => {
    const nodes: MockNode[] = [];
    // Deterministic PRNG for reproducible tests
    let seed = 42;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0xffffffff;
    };
    for (let i = 0; i < 600; i += 1) {
      nodes.push({
        id: i,
        x: (rand() - 0.5) * 1600,
        y: (rand() - 0.5) * 1600,
        radius: 6 + rand() * 14,
        visible: rand() > 0.2,
      });
    }

    const grid = new SpatialGrid<MockNode>(80);
    grid.rebuild(nodes, (n) => ({ x: n.x, y: n.y }));

    const pad = 6;
    const brute = (qx: number, qy: number) => {
      let best: MockNode | null = null;
      let bestDistSq = Infinity;
      for (let i = nodes.length - 1; i >= 0; i -= 1) {
        const n = nodes[i];
        if (!n.visible) continue;
        const r = n.radius + pad;
        const d2 = (n.x - qx) ** 2 + (n.y - qy) ** 2;
        if (d2 <= r * r && d2 < bestDistSq) {
          best = n;
          bestDistSq = d2;
        }
      }
      return best;
    };

    for (let q = 0; q < 200; q += 1) {
      const qx = (rand() - 0.5) * 1650;
      const qy = (rand() - 0.5) * 1650;
      const expected = brute(qx, qy);
      const actual = grid.findNearest(qx, qy, pad, (n) => n.visible);
      expect(actual?.id ?? null).toBe(expected?.id ?? null);
    }
  });

  it('ignores non-finite coordinates and handles empty grids cleanly', () => {
    const grid = new SpatialGrid<MockNode>(64);
    expect(grid.findNearest(0, 0, 5)).toBeNull();

    grid.rebuild(
      [
        { id: 1, x: Number.NaN, y: 10, radius: 10, visible: true },
        { id: 2, x: 50, y: 50, radius: 12, visible: true },
      ],
      (n) => ({ x: n.x, y: n.y }),
    );
    expect(grid.findNearest(52, 49, 4)?.id).toBe(2);
    grid.clear();
    expect(grid.findNearest(52, 49, 4)).toBeNull();
  });
});
