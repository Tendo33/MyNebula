/**
 * Pure colour, width, and visibility rules for the graph canvas.
 *
 * Selecting a repository lights it and the repositories it links to; hovering
 * with nothing selected previews the hovered cluster. Everything else stays
 * neutral and dims.
 */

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

/** High-contrast categorical hues legible on both #fafafa light and #0a0a0a dark canvases (distinct from selection blue). */
export const CLUSTER_PALETTE = [
  '#E04F5F', '#0D9488', '#D97706', '#7C3AED', '#16A34A', '#DB2777',
  '#EA580C', '#0891B2', '#65A30D', '#9333EA', '#CA8A04', '#059669',
] as const;

const LEGACY_PASTELS = [
  '#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD',
  '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E9', '#F8B500', '#00CED1',
] as const;

/** Upgrade legacy pastel cluster hexes baked into older graph.json files to the accessible palette. */
export const upgradeClusterColor = (color: string, index: number): string => {
  if (!color) return CLUSTER_PALETTE[Math.abs(index) % CLUSTER_PALETTE.length];
  const legacyIdx = LEGACY_PASTELS.indexOf(color.toUpperCase() as (typeof LEGACY_PASTELS)[number]);
  if (legacyIdx >= 0) return CLUSTER_PALETTE[legacyIdx % CLUSTER_PALETTE.length];
  return color;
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

export const canvasTheme = (dark: boolean): CanvasTheme =>
  dark
    ? {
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
      }
    : {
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

/** Append a 2-digit hex alpha (0..1) to a 6-digit hex color; returns transparent for non-hex values. */
export const hexAlpha = (color: string, alpha: number): string => {
  if (!/^#[0-9a-fA-F]{6}$/.test(color)) return 'transparent';
  const byte = Math.max(0, Math.min(255, Math.round(alpha * 255)));
  return `${color}${byte.toString(16).padStart(2, '0')}`;
};

/** Nodes outside the current focus. Filtered ghosts stay at 0.25. */
export const UNFOCUSED_NODE_ALPHA = 0.18;

const NODE_BASE_SIZE = 5;
const NODE_MAX_SIZE = 30;

export const nodeRadius = (stars: number): number =>
  Math.min(Math.max(Math.log10(Math.max(stars, 1) + 1) * NODE_BASE_SIZE, NODE_BASE_SIZE), NODE_MAX_SIZE);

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

/** Only a hover with nothing selected focuses a whole cluster. */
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
  if (inFocusCluster(node.cluster_id, ctx)) return node.color || COLORS.NODE_DEFAULT;
  if (ctx.neighbors.has(node.id)) return node.color || COLORS.NODE_DEFAULT;
  return COLORS.NODE_DIM;
};

/** Visible nodes outside the focused cluster or the selection's links recede. */
export const nodeDimmed = (node: StyleNode, ctx: FocusContext): boolean => {
  if (!ctx.visible.has(node.id) || !focusActive(ctx)) return false;
  if (ctx.selectedId === node.id || ctx.hover?.id === node.id || ctx.neighbors.has(node.id)) return false;
  return !inFocusCluster(node.cluster_id, ctx);
};

export const showClusterHue = (node: StyleNode, ctx: FocusContext): boolean =>
  ctx.visible.has(node.id) && (inFocusCluster(node.cluster_id, ctx) || ctx.neighbors.has(node.id));

/** Labels: the selected node, its immediate neighbours, and the hovered node. */
export const showLabel = (id: number, ctx: FocusContext): boolean =>
  id === ctx.selectedId || id === ctx.hover?.id || (ctx.visible.has(id) && ctx.neighbors.has(id));

/** Sparse, weight-ranked backbone so every connected node has a visible route. */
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

/** `inOverview`: whether the link belongs to the unfocused backbone. */
export const classifyLink = (link: StyleLink, ctx: LinkContext, inOverview: boolean): LinkClass => {
  if (!ctx.showTrajectories) return 'hidden';
  const { sourceId: source, targetId: target } = link;
  const endpointVisible = (id: number) => ctx.visible.has(id) || ctx.selectedId === id;
  if (!endpointVisible(source) || !endpointVisible(target)) return 'ghost';
  const focus = focusActive(ctx);
  if (!focus && !inOverview) return 'hidden';

  const hoverId = ctx.hover?.id;
  const touches = (id: number | undefined) => id !== undefined && (source === id || target === id);
  if (touches(hoverId)) return 'active';
  if (touches(ctx.selectedId) && (ctx.neighbors.has(source) || ctx.neighbors.has(target))) {
    return 'active';
  }
  const emphasized = (id: number) =>
    !focus ||
    id === ctx.selectedId ||
    id === hoverId ||
    ctx.neighbors.has(id) ||
    inFocusCluster(ctx.clusterOf.get(id), ctx);
  return emphasized(source) && emphasized(target) ? 'default' : 'dim';
};

export const LINK_STYLE: Record<LinkClass, { color: string; width: number }> = {
  hidden: { color: COLORS.TRANSPARENT, width: 0 },
  ghost: { color: COLORS.GHOST_LINK, width: 0.2 },
  active: { color: COLORS.LINK_ACTIVE, width: 2 },
  default: { color: COLORS.LINK_DEFAULT, width: 1 },
  dim: { color: COLORS.LINK_DIM, width: 0.5 },
};

export const convexHull = (input: { x: number; y: number }[]): { x: number; y: number }[] => {
  if (input.length < 3) return input;
  const points = [...input].sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (o: { x: number; y: number }, a: { x: number; y: number }, b: { x: number; y: number }) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower: typeof points = [];
  for (const p of points) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: typeof points = [];
  for (let i = points.length - 1; i >= 0; i -= 1) {
    const p = points[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  return [...lower.slice(0, -1), ...upper.slice(0, -1)];
};
