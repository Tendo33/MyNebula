import { CLUSTER_COLORS } from '../../../pipeline/synonyms.ts';

export const CLUSTER_PALETTE = CLUSTER_COLORS;

/** Palettes from earlier versions, still present in published `graph.json` files; same order as today's. */
const LEGACY_PALETTES = [
  ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9', '#F8B500', '#00CED1'],
  ['#E04F5F', '#0D9488', '#D97706', '#7C3AED', '#16A34A', '#DB2777', '#EA580C', '#0891B2', '#65A30D', '#9333EA', '#CA8A04', '#059669'],
];

export const upgradeClusterColor = (color: string, index: number): string => {
  if (!color) return CLUSTER_PALETTE[Math.abs(index) % CLUSTER_PALETTE.length];
  for (const palette of LEGACY_PALETTES) {
    const at = palette.indexOf(color.toUpperCase());
    if (at >= 0) return CLUSTER_PALETTE[at % CLUSTER_PALETTE.length];
  }
  return color;
};

export interface CanvasTheme {
  canvas: string;
  labelText: string;
  labelMuted: string;
  selected: string;
  ghostNode: string;
  linkDefault: string;
  linkStrong: string;
  linkActive: string;
  linkDim: string;
}

const DARK_THEME: CanvasTheme = {
  canvas: '#0a0a0a',
  labelText: '#ededed',
  labelMuted: '#a1a1a1',
  selected: '#47a8ff',
  ghostNode: '#737373',
  linkDefault: 'rgba(161, 161, 161, 0.3)',
  linkStrong: 'rgba(161, 161, 161, 0.62)',
  linkActive: 'rgba(71, 168, 255, 0.8)',
  linkDim: 'rgba(161, 161, 161, 0.1)',
};

const LIGHT_THEME: CanvasTheme = {
  canvas: '#fafafa',
  labelText: '#171717',
  labelMuted: '#4d4d4d',
  selected: '#0070f3',
  ghostNode: '#a1a1a1',
  linkDefault: 'rgba(115, 115, 115, 0.3)',
  linkStrong: 'rgba(82, 82, 82, 0.55)',
  linkActive: 'rgba(0, 112, 243, 0.7)',
  linkDim: 'rgba(115, 115, 115, 0.12)',
};

export const canvasTheme = (dark: boolean): CanvasTheme => (dark ? DARK_THEME : LIGHT_THEME);

export const hexAlpha = (color: string, alpha: number): string =>
  /^#[0-9a-fA-F]{6}$/.test(color)
    ? `${color}${Math.max(0, Math.min(255, Math.round(alpha * 255))).toString(16).padStart(2, '0')}`
    : 'transparent';

const luminance = (rgb: number[]): number =>
  rgb
    .map((v) => v / 255)
    .map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
    .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);

const inks = new Map<string, string>();

/** A group's hue, moved towards ink until text in it reads at 4.5:1 on the canvas. */
export const readableInk = (color: string, dark: boolean): string => {
  const theme = canvasTheme(dark);
  if (!/^#[0-9a-fA-F]{6}$/.test(color)) return theme.labelText;
  const key = `${color}${dark}`;
  const known = inks.get(key);
  if (known) return known;
  const parse = (hex: string) => [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16));
  const [from, to] = [parse(color), parse(theme.labelText)];
  const ground = luminance(parse(theme.canvas));
  let ink = from;
  for (let t = 0; t <= 1; t += 0.05) {
    ink = from.map((v, i) => Math.round(v + (to[i] - v) * t));
    const l = luminance(ink);
    if ((Math.max(l, ground) + 0.05) / (Math.min(l, ground) + 0.05) >= 4.6) break;
  }
  const out = `rgb(${ink.join(', ')})`;
  inks.set(key, out);
  return out;
};

import { nodeRadius } from '../../../shared/graph-contract';
export { nodeRadius };

interface WeightedLink {
  sourceId: number;
  targetId: number;
  weight: number;
}

/** The strongest link of every repository: enough to show structure at rest without a hairball. */
export const buildOverviewLinks = <L extends WeightedLink>(links: L[]): Set<L> => {
  const covered = new Set<number>();
  const overview = new Set<L>();
  for (const link of [...links].sort((a, b) => b.weight - a.weight)) {
    if (covered.has(link.sourceId) && covered.has(link.targetId)) continue;
    overview.add(link);
    covered.add(link.sourceId);
    covered.add(link.targetId);
  }
  return overview;
};
