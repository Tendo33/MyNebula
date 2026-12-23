/** Consecutive timeline points of one year, as an inclusive index range. */
export const timelineYears = (points: { date: string }[]): { year: string; range: [number, number] }[] => {
  const years: { year: string; range: [number, number] }[] = [];
  points.forEach(({ date }, i) => {
    const year = date.slice(0, 4);
    const last = years[years.length - 1];
    if (last?.year === year) last.range[1] = i;
    else years.push({ year, range: [i, i] });
  });
  return years;
};

/** The bar under `x`, from where the bars really are; between two bars, the nearer one. */
export const barIndexAt = (bars: { left: number; right: number }[], x: number): number => {
  let best = 0;
  let distance = Infinity;
  bars.forEach(({ left, right }, i) => {
    const d = x < left ? left - x : x > right ? x - right : 0;
    if (d < distance) [best, distance] = [i, d];
  });
  return best;
};
