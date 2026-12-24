/** Label placement without overlaps. All boxes are in zoomed map pixels, so panning never moves a label. */

export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

const CELL = 72;
const cellKey = (cx: number, cy: number): number => (cx + 50_000) * 100_003 + (cy + 50_000);

/** Uniform grid of occupied boxes. */
export class BoxGrid {
  private cells = new Map<number, Box[]>();

  private each(box: Box, visit: (key: number) => boolean | void): boolean {
    const x1 = Math.floor(box.x1 / CELL);
    const y1 = Math.floor(box.y1 / CELL);
    for (let cx = Math.floor(box.x0 / CELL); cx <= x1; cx += 1) {
      for (let cy = Math.floor(box.y0 / CELL); cy <= y1; cy += 1) if (visit(cellKey(cx, cy))) return true;
    }
    return false;
  }

  add(box: Box): void {
    this.each(box, (key) => {
      const cell = this.cells.get(key);
      if (cell) cell.push(box);
      else this.cells.set(key, [box]);
    });
  }

  hits(box: Box, ignore?: Box): boolean {
    return this.each(box, (key) =>
      Boolean(this.cells.get(key)?.some((b) => b !== ignore && b.x0 < box.x1 && b.x1 > box.x0 && b.y0 < box.y1 && b.y1 > box.y0)),
    );
  }

  count(box: Box): number {
    const seen = new Set<Box>();
    this.each(box, (key) => {
      for (const b of this.cells.get(key) ?? []) if (b.x0 < box.x1 && b.x1 > box.x0 && b.y0 < box.y1 && b.y1 > box.y0) seen.add(b);
    });
    return seen.size;
  }
}

export type LabelSide = 'right' | 'below' | 'left' | 'above';
const SIDES: readonly LabelSide[] = ['right', 'below', 'left', 'above'];

export const labelBox = (x: number, y: number, r: number, w: number, h: number, side: LabelSide, gap = 5): Box => {
  const left = side === 'right' ? x + r + gap : side === 'left' ? x - r - gap - w : x - w / 2;
  const top = side === 'below' ? y + r + gap - 1 : side === 'above' ? y - r - gap - h + 1 : y - h / 2;
  return { x0: left, y0: top, x1: left + w, y1: top + h };
};

/** First free side, trying the one the label already uses first so it does not jump while zooming. */
export const placeLabel = (
  grid: BoxGrid,
  node: { x: number; y: number; r: number; w: number; h: number },
  { previous, own, order = SIDES, within }: { previous?: LabelSide; own?: Box; order?: readonly LabelSide[]; within?: Box | null } = {},
): { side: LabelSide; box: Box } | null => {
  const sides = previous ? [previous, ...order.filter((s) => s !== previous)] : order;
  for (const side of sides) {
    const box = labelBox(node.x, node.y, node.r, node.w, node.h, side);
    if (within && (box.x0 < within.x0 || box.x1 > within.x1 || box.y0 < within.y0 || box.y1 > within.y1)) continue;
    const padded = { x0: box.x0 - 3, y0: box.y0 - 1, x1: box.x1 + 3, y1: box.y1 + 1 };
    if (!grid.hits(padded, own)) return { side, box };
  }
  return null;
};

/**
 * A group's name goes just outside its island: above, below, then beside, wherever it is farthest from other
 * groups. It never sits on a dot; with no clear spot nearby there is no box.
 */
export const placeTheme = (grid: BoxGrid, island: Box, w: number, h: number, others: readonly Box[], within?: Box | null): Box | null => {
  const cx = (island.x0 + island.x1) / 2;
  const cy = (island.y0 + island.y1) / 2;
  const [width, height] = [island.x1 - island.x0, island.y1 - island.y0];
  const gap = 10;
  const overlaps = (a: Box, b: Box, pad: number) => a.x0 - pad < b.x1 && a.x1 + pad > b.x0 && a.y0 - pad < b.y1 && a.y1 + pad > b.y0;
  const cheapest = (spots: [number, number][]): Box | null => {
    let best: Box | null = null;
    let bestCost = Infinity;
    spots.forEach(([x, y], i) => {
      const box = { x0: x, y0: y, x1: x + w, y1: y + h };
      if (grid.hits(box)) return;
      const outside = within && (x < within.x0 || y < within.y0 || x + w > within.x1 || y + h > within.y1);
      const cost = grid.count({ x0: x - 6, y0: y - 4, x1: x + w + 6, y1: y + h + 4 }) * 10 + (outside ? 200 : 0) + others.filter((o) => overlaps(box, o, 14)).length * 6 + i * 0.15;
      if (cost < bestCost) [best, bestCost] = [box, cost];
    });
    return best;
  };
  const around = (lifts: number[], shifts: number[]): [number, number][] =>
    lifts.flatMap((lift) =>
      shifts.flatMap((shift): [number, number][] => {
        const centred = cx + shift * width - w / 2;
        // An island by the edge of a phone still has room above and below it, just not centred.
        const x = within ? Math.max(within.x0, Math.min(within.x1 - w, centred)) : centred;
        return [[x, island.y0 - gap - h - lift], [x, island.y1 + gap + lift]];
      }),
    );
  const beside = (slides: number[]): [number, number][] =>
    slides.flatMap((slide): [number, number][] => {
      const y = cy + slide * height - h / 2;
      return [[island.x1 + gap, y], [island.x0 - gap - w, y]];
    });
  return (
    cheapest([...around([0, 14, 28, 42, -10], [0, -0.25, 0.25, -0.5, 0.5, -0.75, 0.75]), ...beside([0])]) ??
    // A crowded map: islands are round, so their corners often still have room.
    cheapest([
      ...around([0, -10, -20, -30, 7, 21, 35, 49, 63], [0, -0.12, 0.12, -0.38, 0.38, -0.5, 0.5, -0.62, 0.62, -0.88, 0.88, -1, 1]),
      ...beside([-0.15, 0.15, -0.3, 0.3, -0.45, 0.45]),
    ])
  );
};
