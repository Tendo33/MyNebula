/**
 * Lightweight uniform spatial grid for O(1) average-case pointer hit-testing
 * on dense graphs (thousands of nodes) with zero external dependencies.
 */

export interface SpatialItem {
  readonly id: number;
  readonly radius: number;
}

export interface SpatialEntry<T extends SpatialItem> {
  readonly item: T;
  readonly x: number;
  readonly y: number;
}

export class SpatialGrid<T extends SpatialItem> {
  private readonly cellSize: number;
  private readonly cells = new Map<string, SpatialEntry<T>[]>();
  private maxRadius = 0;

  constructor(cellSize = 80) {
    this.cellSize = Math.max(16, cellSize);
  }

  private key(cx: number, cy: number): string {
    return `${cx},${cy}`;
  }

  clear(): void {
    this.cells.clear();
    this.maxRadius = 0;
  }

  rebuild(items: readonly T[], positionOf: (item: T) => { x: number; y: number }): void {
    this.cells.clear();
    this.maxRadius = 0;
    const inv = 1 / this.cellSize;
    for (let i = 0; i < items.length; i += 1) {
      const item = items[i];
      const { x, y } = positionOf(item);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (item.radius > this.maxRadius) this.maxRadius = item.radius;
      const k = this.key(Math.floor(x * inv), Math.floor(y * inv));
      let bucket = this.cells.get(k);
      if (!bucket) {
        bucket = [];
        this.cells.set(k, bucket);
      }
      bucket.push({ item, x, y });
    }
  }

  /**
   * Find the closest matching item whose circle (radius + pad) contains (x, y).
   */
  findNearest(
    x: number,
    y: number,
    pad: number,
    predicate?: (item: T) => boolean,
  ): T | null {
    if (this.cells.size === 0) return null;
    const searchR = this.maxRadius + pad;
    const inv = 1 / this.cellSize;
    const minCx = Math.floor((x - searchR) * inv);
    const maxCx = Math.floor((x + searchR) * inv);
    const minCy = Math.floor((y - searchR) * inv);
    const maxCy = Math.floor((y + searchR) * inv);

    let best: T | null = null;
    let bestDistSq = Infinity;

    for (let cx = minCx; cx <= maxCx; cx += 1) {
      for (let cy = minCy; cy <= maxCy; cy += 1) {
        const bucket = this.cells.get(this.key(cx, cy));
        if (!bucket) continue;
        for (let i = bucket.length - 1; i >= 0; i -= 1) {
          const entry = bucket[i];
          if (predicate && !predicate(entry.item)) continue;
          const r = entry.item.radius + pad;
          const dx = entry.x - x;
          const dy = entry.y - y;
          const d2 = dx * dx + dy * dy;
          if (d2 <= r * r && d2 < bestDistSq) {
            best = entry.item;
            bestDistSq = d2;
          }
        }
      }
    }
    return best;
  }
}
