import { CLUSTER_COLORS } from '../../../pipeline/synonyms.ts';

export const COLORS = {
  NODE_DEFAULT: '#8f8f8f',
  NODE_HOVER: '#171717',
  NODE_SELECTED: '#0070f3',
  NODE_DIM: 'rgba(143, 143, 143, 0.3)',
  LINK_DEFAULT: 'rgba(115, 115, 115, 0.28)',
  LINK_ACTIVE: 'rgba(0, 112, 243, 0.6)',
  LINK_DIM: 'rgba(143, 143, 143, 0.08)',
  LABEL_BG: 'rgba(255, 255, 255, 0.94)',
  LABEL_TEXT: '#171717',
  GHOST_NODE: 'rgba(180, 180, 180, 0.34)',
  GHOST_LINK: 'rgba(180, 180, 180, 0.05)',
  TRANSPARENT: 'rgba(0,0,0,0)',
} as const;

export const CLUSTER_PALETTE = CLUSTER_COLORS;

const LEGACY_PASTELS = [
  '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD',
  '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9', '#F8B500', '#00CED1',
] as const;

export const upgradeClusterColor = (color: string, index: number): string => {
  if (!color) return CLUSTER_PALETTE[Math.abs(index) % CLUSTER_PALETTE.length];
  const idx = LEGACY_PASTELS.indexOf(color.toUpperCase() as (typeof LEGACY_PASTELS)[number]);
  return idx >= 0 ? CLUSTER_PALETTE[idx % CLUSTER_PALETTE.length] : color;
};

export interface CanvasTheme {
  labelBg: string;
  labelBorder: string;
  labelText: string;
  clusterPillBg: string;
  clusterPillBorder: string;
  clusterPillText: string;
  hover: string;
  selected: string;
  ring: string;
  ghostNode: string;
  linkDefault: string;
  linkActive: string;
  linkDim: string;
  ghostLink: string;
  hullRestFillAlpha: number;
  hullRestStrokeAlpha: number;
  hullFocusFillAlpha: number;
  hullFocusStrokeAlpha: number;
}

const DARK_THEME: CanvasTheme = {
  labelBg: 'rgba(17, 17, 17, 0.94)',
  labelBorder: 'rgba(255, 255, 255, 0.16)',
  labelText: '#ededed',
  clusterPillBg: 'rgba(17, 17, 17, 0.84)',
  clusterPillBorder: 'rgba(255, 255, 255, 0.12)',
  clusterPillText: '#d4d4d4',
  hover: '#ededed',
  selected: '#47a8ff',
  ring: 'rgba(255, 255, 255, 0.14)',
  ghostNode: 'rgba(115, 115, 115, 0.16)',
  linkDefault: 'rgba(161, 161, 161, 0.24)',
  linkActive: 'rgba(71, 168, 255, 0.72)',
  linkDim: 'rgba(161, 161, 161, 0.06)',
  ghostLink: 'rgba(115, 115, 115, 0.04)',
  hullRestFillAlpha: 0.075,
  hullRestStrokeAlpha: 0.24,
  hullFocusFillAlpha: 0.14,
  hullFocusStrokeAlpha: 0.45,
};

const LIGHT_THEME: CanvasTheme = {
  labelBg: COLORS.LABEL_BG,
  labelBorder: 'rgba(0, 0, 0, 0.1)',
  labelText: COLORS.LABEL_TEXT,
  clusterPillBg: 'rgba(255, 255, 255, 0.88)',
  clusterPillBorder: 'rgba(0, 0, 0, 0.09)',
  clusterPillText: '#262626',
  hover: COLORS.NODE_HOVER,
  selected: COLORS.NODE_SELECTED,
  ring: 'rgba(0, 0, 0, 0.09)',
  ghostNode: COLORS.GHOST_NODE,
  linkDefault: COLORS.LINK_DEFAULT,
  linkActive: COLORS.LINK_ACTIVE,
  linkDim: COLORS.LINK_DIM,
  ghostLink: COLORS.GHOST_LINK,
  hullRestFillAlpha: 0.048,
  hullRestStrokeAlpha: 0.18,
  hullFocusFillAlpha: 0.1,
  hullFocusStrokeAlpha: 0.38,
};

export const canvasTheme = (dark: boolean): CanvasTheme => (dark ? DARK_THEME : LIGHT_THEME);

export const hexAlpha = (color: string, alpha: number): string =>
  /^#[0-9a-fA-F]{6}$/.test(color)
    ? `${color}${Math.max(0, Math.min(255, Math.round(alpha * 255))).toString(16).padStart(2, '0')}`
    : 'transparent';

export const UNFOCUSED_NODE_ALPHA = 0.18;

export const nodeRadius = (stars: number): number =>
  Math.min(Math.max(Math.log10(Math.max(stars, 1) + 1) * 5, 5), 30);

export interface StyleNode {
  id: number;
  cluster_id: number | null;
  color: string;
}

export interface StyleLink {
  sourceId: number;
  targetId: number;
  weight: number;
}

export interface FocusContext {
  selectedId: number | undefined;
  hover: Pick<StyleNode, 'id' | 'cluster_id'> | null;
  neighbors: ReadonlySet<number>;
  visible: ReadonlySet<number>;
}

export const focusClusterId = (ctx: FocusContext): number | null =>
  ctx.selectedId === undefined ? (ctx.hover?.cluster_id ?? null) : null;

const inFocusCluster = (clusterId: number | null | undefined, ctx: FocusContext): boolean =>
  clusterId != null && clusterId === focusClusterId(ctx);

const focusActive = (ctx: FocusContext): boolean => ctx.selectedId !== undefined || ctx.hover != null;

export const nodeColor = (node: StyleNode, ctx: FocusContext): string => {
  const selected = ctx.selectedId === node.id;
  const hovered = ctx.hover?.id === node.id;
  if (!ctx.visible.has(node.id) && !selected && !hovered) return COLORS.GHOST_NODE;
  if (selected) return node.cluster_id != null && node.color ? node.color : COLORS.NODE_SELECTED;
  if (hovered) return node.cluster_id != null && node.color ? node.color : COLORS.NODE_HOVER;
  if (!focusActive(ctx)) return COLORS.NODE_DEFAULT;
  return inFocusCluster(node.cluster_id, ctx) || ctx.neighbors.has(node.id) ? node.color || COLORS.NODE_DEFAULT : COLORS.NODE_DIM;
};

export const nodeDimmed = (node: StyleNode, ctx: FocusContext): boolean =>
  ctx.visible.has(node.id) &&
  focusActive(ctx) &&
  ctx.selectedId !== node.id &&
  ctx.hover?.id !== node.id &&
  !ctx.neighbors.has(node.id) &&
  !inFocusCluster(node.cluster_id, ctx);

export const showClusterHue = (node: StyleNode, ctx: FocusContext): boolean =>
  ctx.visible.has(node.id) && (inFocusCluster(node.cluster_id, ctx) || ctx.neighbors.has(node.id));

export const showLabel = (id: number, ctx: FocusContext): boolean =>
  id === ctx.selectedId || id === ctx.hover?.id || (ctx.visible.has(id) && ctx.neighbors.has(id));

export const buildOverviewLinks = <L extends StyleLink>(links: L[]): Set<L> => {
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

export interface LinkContext extends FocusContext {
  showTrajectories: boolean;
  clusterOf: ReadonlyMap<number, number | null>;
}

type LinkClass = 'hidden' | 'ghost' | 'active' | 'default' | 'dim';

export const classifyLink = (link: StyleLink, ctx: LinkContext, inOverview: boolean): LinkClass => {
  if (!ctx.showTrajectories) return 'hidden';
  const { sourceId: s, targetId: t } = link;
  if ((!ctx.visible.has(s) && ctx.selectedId !== s) || (!ctx.visible.has(t) && ctx.selectedId !== t)) return 'ghost';
  const focus = focusActive(ctx);
  if (!focus && !inOverview) return 'hidden';
  const h = ctx.hover?.id;
  if (h !== undefined && (s === h || t === h)) return 'active';
  if (ctx.selectedId !== undefined && (s === ctx.selectedId || t === ctx.selectedId) && (ctx.neighbors.has(s) || ctx.neighbors.has(t))) return 'active';
  const em = (id: number) => !focus || id === ctx.selectedId || id === h || ctx.neighbors.has(id) || inFocusCluster(ctx.clusterOf.get(id), ctx);
  return em(s) && em(t) ? 'default' : 'dim';
};

export const LINK_WIDTH: Record<LinkClass, number> = { hidden: 0, ghost: 0.2, active: 2, default: 1, dim: 0.5 };

export const convexHull = (input: { x: number; y: number }[]): { x: number; y: number }[] => {
  if (input.length < 3) return input;
  const pts = [...input].sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (o: { x: number; y: number }, a: { x: number; y: number }, b: { x: number; y: number }) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const half = (seq: typeof pts) => {
    const out: typeof pts = [];
    for (const p of seq) {
      while (out.length >= 2 && cross(out[out.length - 2], out[out.length - 1], p) <= 0) out.pop();
      out.push(p);
    }
    return out;
  };
  return [...half(pts).slice(0, -1), ...half([...pts].reverse()).slice(0, -1)];
};
