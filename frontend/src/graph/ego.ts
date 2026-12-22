/** Where a selected repository's neighbours go: an inner ring for the strongest links, an outer ring for the rest. */

export interface EgoSlot {
  /** Offset from the selected node, in screen pixels. */
  dx: number;
  dy: number;
  /** 1 = linked directly, 2 = one step further, reached through `via`. */
  hop: 1 | 2;
  via: number;
}

export interface EgoInput {
  selectedId: number;
  linksOf: (id: number) => readonly { id: number; weight: number }[];
  positionOf: (id: number) => { x: number; y: number } | undefined;
  /** Free space around the selected node, in screen pixels. */
  width: number;
  height: number;
}

const INNER_MAX = 8;
const OUTER_MAX = 14;

export const egoLayout = ({ selectedId, linksOf, positionOf, width, height }: EgoInput): Map<number, EgoSlot> => {
  const placed = new Map<number, EgoSlot>();
  const centre = positionOf(selectedId);
  if (!centre) return placed;
  const direct = [...linksOf(selectedId)].sort((a, b) => b.weight - a.weight);
  if (!direct.length) return placed;

  const compact = width < 480;
  // Too low for two rings, as above the details sheet on a phone: everything shares one.
  const flat = height < 280;
  const single = height < 150 ? 5 : 7;
  const innerMax = flat ? single : compact ? 6 : INNER_MAX;
  const outerMax = flat ? Math.max(0, single - direct.length) : compact ? 6 : OUTER_MAX;
  const inner = direct.slice(0, innerMax);
  const outer: { id: number; hop: 1 | 2; via: number }[] = direct.slice(innerMax, innerMax + outerMax).map((l) => ({ id: l.id, hop: 1, via: selectedId }));

  // A sparse neighbourhood borrows the next step out, so a repository with one link still shows where it sits.
  if (outer.length < outerMax) {
    const taken = new Set([selectedId, ...direct.map((l) => l.id)]);
    const reach = new Map<number, { score: number; via: number; best: number }>();
    for (const first of inner) {
      for (const next of linksOf(first.id)) {
        if (taken.has(next.id)) continue;
        const score = first.weight * next.weight;
        const entry = reach.get(next.id);
        if (!entry) reach.set(next.id, { score, via: first.id, best: score });
        else {
          entry.score += score;
          if (score > entry.best) [entry.best, entry.via] = [score, first.id];
        }
      }
    }
    const room = Math.min(outerMax - outer.length, Math.max(4, 14 - direct.length));
    for (const [id, { via }] of [...reach].sort((a, b) => b[1].score - a[1].score).slice(0, room)) outer.push({ id, hop: 2, via });
  }

  const strongestFirst = () => new Map([...inner, ...outer].map(({ id }) => [id, placed.get(id)!]));
  const angleOf = (id: number): number => {
    const p = positionOf(id) ?? centre;
    return Math.atan2(p.y - centre.y, p.x - centre.x);
  };
  const ring = <T extends { id: number }>(items: T[], angle: (item: T) => number, scale: number, place: (item: T, dx: number, dy: number) => void) => {
    if (!items.length) return;
    const ordered = items.map((item) => ({ item, a: angle(item) })).sort((p, q) => p.a - q.a);
    const step = (Math.PI * 2) / ordered.length;
    // Turn the ring as a whole to the mean offset, so nodes travel as little as possible.
    let sin = 0;
    let cos = 0;
    ordered.forEach(({ a }, i) => {
      sin += Math.sin(a - i * step);
      cos += Math.cos(a - i * step);
    });
    const turn = Math.atan2(sin, cos);
    ordered.forEach(({ item }, i) => {
      const a = turn + i * step;
      place(item, Math.cos(a) * (width / 2) * scale, Math.sin(a) * (height / 2) * scale);
    });
  };

  if (flat) {
    const all = [...inner.map((l) => ({ id: l.id, hop: 1 as 1 | 2, via: selectedId })), ...outer];
    ring(all, (o) => angleOf(o.id), 1, (o, dx, dy) => placed.set(o.id, { dx, dy, hop: o.hop, via: o.via }));
    return strongestFirst();
  }
  ring(inner, (l) => angleOf(l.id), !outer.length ? 0.75 : inner.length > 5 ? 0.6 : 0.5, (l, dx, dy) => placed.set(l.id, { dx, dy, hop: 1, via: selectedId }));
  ring(
    outer,
    (o) => {
      const parent = o.hop === 2 ? placed.get(o.via) : undefined;
      return parent ? Math.atan2(parent.dy / height, parent.dx / width) : angleOf(o.id);
    },
    1,
    (o, dx, dy) => placed.set(o.id, { dx, dy, hop: o.hop, via: o.via }),
  );
  return strongestFirst();
};

/** What a repository takes up around its avatar's centre: the avatar with its name underneath. */
export interface EgoSize {
  /** Half the width of the avatar or the name, whichever is wider. */
  half: number;
  top: number;
  bottom: number;
}

/**
 * Seats the neighbours one by one, strongest first, each at the free place nearest to its slot, so no avatar or
 * name touches another. `bounds` is measured from the selected repository, which stays put. One that finds no
 * place is left out.
 */
export const settleEgo = (
  slots: Map<number, EgoSlot>,
  selected: EgoSize,
  sizeOf: (id: number, slot: EgoSlot) => EgoSize,
  bounds: { x0: number; y0: number; x1: number; y1: number },
): void => {
  const GAP = 6;
  const STEP = 8;
  const seated = [{ dx: 0, dy: 0, size: selected }];
  for (const [id, slot] of [...slots]) {
    const size = sizeOf(id, slot);
    const free = (dx: number, dy: number) =>
      seated.every(
        (s) =>
          Math.abs(dx - s.dx) >= size.half + s.size.half + GAP ||
          dy - size.top >= s.dy + s.size.bottom + GAP ||
          dy + size.bottom <= s.dy - s.size.top - GAP,
      );
    const [x0, x1] = [bounds.x0 + size.half, bounds.x1 - size.half];
    const [y0, y1] = [bounds.y0 + size.top, bounds.y1 - size.bottom];
    const x = Math.min(x1, Math.max(x0, slot.dx));
    const y = Math.min(y1, Math.max(y0, slot.dy));
    let best: { dx: number; dy: number } | null = x0 <= x1 && y0 <= y1 && free(x, y) ? { dx: x, dy: y } : null;
    if (!best) {
      let nearest = Infinity;
      const visit = (dx: number, dy: number) => {
        const distance = Math.hypot(dx - x, dy - y);
        if (distance < nearest && free(dx, dy)) [best, nearest] = [{ dx, dy }, distance];
      };
      for (let dy = y0; dy <= y1; dy += STEP) {
        for (let dx = x0; dx <= x1; dx += STEP) visit(dx, dy);
        if (x0 <= x1) visit(x1, dy);
      }
    }
    if (!best) {
      slots.delete(id);
      continue;
    }
    Object.assign(slot, best);
    seated.push({ ...best, size });
  }
};
