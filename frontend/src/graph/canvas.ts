import type { Simulation } from 'd3-force';

import { createLayoutSimulation, type LayoutLink, type LayoutNode } from '../../../shared/layout-forces';
import { avatarUrl } from '../html';
import { compactCount, stripInlineCode } from '../pages/common';
import type { ClusterEdge, ClusterInfo, GraphEdge, GraphNode } from '../types';
import { egoLayout, settleEgo, type EgoSize, type EgoSlot } from './ego';
import { BoxGrid, labelBox, placeLabel, placeTheme, type Box, type LabelSide } from './labels';
import { pathEdgeKey } from './path';
import { buildOverviewLinks, canvasTheme, hexAlpha, nodeRadius, readableInk, type CanvasTheme } from './style';

const FONT = "'Geist', system-ui, -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif";
const META_FONT = `400 12px ${FONT}`;
const NO_GROUP = '#8f8f8f';
const MIN_ZOOM = 0.05;
const MAX_ZOOM = 6;
/** From here a label also carries stars and language. */
const DETAILS_FROM = 2.3;
/** Up to here only a few well-known repositories per group are named; then more with every step closer. */
const NAMES_FROM = 0.8;
/** Further out than this the map is too tight for the second line of a topic name. */
const SUBTITLE_FROM = 0.5;
/** While the zoom is changing, labels are placed again at most this often. */
const PLACE_MS = 80;
/** Labels need placing again, at that pace; an empty key places them on the next frame. */
const STALE = 'stale';
/** From here a label also carries its summary. */
const SUMMARY_FROM = 3.4;
const EGO_ZOOM = 2.4;
/** Side of the square the filter button takes up in the top left corner of the stage. */
const CORNER = 48;
const MOVE_MS = 420;
const AVATAR_SPRITE = 96;
const BADGE = 72;
const TEXT_PAD = 3;
/** Between an avatar and its name, as `labelBox` has it. */
const LABEL_GAP = 5;
/** Only for graphs saved without coordinates: stop laying out after this long. */
const LAYOUT_BUDGET_MS = 1500;

const easeOutQuart = (t: number) => 1 - (1 - t) ** 4;
const damp = (lambda: number, dt: number) => 1 - Math.exp(-lambda * Math.min(dt, 0.05));
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const ramp = (v: number, from: number, to: number) => {
  const t = Math.min(1, Math.max(0, (v - from) / (to - from)));
  return t * t * (3 - 2 * t);
};
const sameIds = (a: ReadonlySet<number>, b: ReadonlySet<number>): boolean => a.size === b.size && [...a].every((id) => b.has(id));
const EMPTY: ReadonlySet<number> = new Set();

interface MapNode extends LayoutNode {
  name: string;
  color: string;
  avatar: string | null;
  meta: string;
  summary: string;
  stars: number;
  /** Order among its group's repositories by stars. */
  rank: number;
  gap: number;
  x: number;
  y: number;
  /** Position in the saved layout, before it is turned and spread to suit the stage. */
  mapX: number;
  mapY: number;
  /** Where it is drawn: its map position, or its place around the selected repository. */
  px: number;
  py: number;
  fromX: number;
  fromY: number;
  fade: number;
  /** 0 = dot, 1 = avatar; follows the zoom, or 1 around a selection. */
  face: number;
  labelAlpha: number;
  label: NodeLabel | null;
}

type MapLink = LayoutLink<MapNode>;

interface NodeLabel {
  side: LabelSide;
  name: string;
  lines: string[];
  w: number;
  h: number;
  strong: boolean;
}

interface TextRow {
  text: string;
  font: string;
  color: string;
  y: number;
}

interface ThemeLabel {
  id: number;
  head: string;
  sub: string;
  size: number;
  color: string;
  box: Box;
}

export interface GraphView {
  visible: ReadonlySet<number>;
  selectedId: number | null;
  pathNodes?: ReadonlySet<number>;
  pathEdges?: ReadonlySet<string>;
  showTrajectories: boolean;
  hqRendering: boolean;
  showClusterLabels: boolean;
}

interface Transform {
  k: number;
  x: number;
  y: number;
}

export class GraphCanvas {
  readonly canvas = document.createElement('canvas');
  private ctx = this.canvas.getContext('2d')!;
  private nodes: MapNode[] = [];
  private nodeById = new Map<number, MapNode>();
  private links: MapLink[] = [];
  private linksOf = new Map<number, { id: number; weight: number }[]>();
  private overview = new Set<MapLink>();
  private bridges: { a: number; b: number; count: number }[] = [];
  private clusters = new Map<number, ClusterInfo>();
  private sim: Simulation<MapNode, MapLink> | null = null;
  private view: GraphView = { visible: EMPTY, selectedId: null, showTrajectories: true, hqRendering: true, showClusterLabels: true };

  private transform: Transform = { k: 1, x: 0, y: 0 };
  private camera: { from: Transform; to: Transform; start: number; duration: number } | null = null;
  /** Node travel shares the camera's clock and easing, so both arrive together. */
  private travel: { start: number; duration: number } | null = null;
  private ego = new Map<number, EgoSlot>();
  private beforeSelection: Transform | null = null;
  private userInteracted = false;
  private portrait: boolean | null = null;

  private themes: ThemeLabel[] = [];
  private labelled: ReadonlySet<MapNode> = new Set();
  /** What the current placement was made for; empty = place again on the next frame. */
  private labelKey = '';
  /** Where the map was last centred: names kept inside the stage depend on it. */
  private fitAt = '';
  private placedAt = 0;
  private textWidths = new Map<string, number>();
  private summaryLines = new Map<number, string[]>();
  private idle = 0;
  private textImages = new Map<string, HTMLCanvasElement>();

  private hoverId: number | null = null;
  private hoverClusterId: number | null = null;
  private externalNodeId: number | null = null;
  private externalClusterId: number | null = null;
  private hoverLinks: ReadonlySet<number> = EMPTY;
  /** Not on the map yet, while its growth is replayed. */
  private hidden: ReadonlySet<number> = EMPTY;

  private images = new Map<string, HTMLImageElement | 'loading' | 'error'>();
  private sprites = new Map<string, HTMLCanvasElement>();
  private badges = new Map<string, HTMLCanvasElement>();
  private imageQueue: string[] = [];
  private imageInFlight = 0;
  /** Avatars still allowed to be cut out in this frame. */
  private spriteBudget = 0;
  private textBudget = 0;

  private width = 0;
  private height = 0;
  private left = 0;
  private rightInset = 0;
  private dpr = 1;
  private frame = 0;
  private lastDraw = 0;
  private lastZoomPct = -1;
  private destroyed = false;
  private pointers = new Map<number, { x: number; y: number }>();
  private gesture:
    | { kind: 'pan'; startX: number; startY: number; origin: Transform; moved: boolean }
    | { kind: 'drag'; node: MapNode; startX: number; startY: number; moved: boolean }
    | { kind: 'pinch'; distance: number; origin: Transform; center: { x: number; y: number } }
    | null = null;
  private resizeObserver: ResizeObserver;
  private themeObserver: MutationObserver;
  private motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  private dprQuery: MediaQueryList | null = null;
  private isDark = document.documentElement.classList.contains('dark');
  private theme: CanvasTheme = canvasTheme(this.isDark);
  private host: HTMLElement;
  private callbacks: {
    onSelect: (id: number | null) => void;
    onHover: (id: number | null) => void;
    onClusterClick?: (clusterId: number) => void;
    onNodeDoubleClick?: (id: number) => void;
    onZoomChange?: (zoomPercent: number) => void;
  };

  constructor(host: HTMLElement, callbacks: GraphCanvas['callbacks']) {
    this.host = host;
    this.callbacks = callbacks;
    this.canvas.className = 'graph-canvas';
    host.appendChild(this.canvas);
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.themeObserver = new MutationObserver(() => {
      const dark = document.documentElement.classList.contains('dark');
      if (dark === this.isDark) return;
      this.isDark = dark;
      this.theme = canvasTheme(dark);
      this.requestDraw();
    });
    this.themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    this.motionQuery.addEventListener('change', this.onMotionChange);
    this.watchDpr();
    this.resize();
    // Text measured before Geist arrives is a few pixels off; measure again once it is there.
    void document.fonts?.ready.then(() => {
      if (this.destroyed) return;
      this.textWidths.clear();
      this.textImages.clear();
      this.summaryLines.clear();
      this.measureAhead();
      this.labelKey = '';
      this.requestDraw();
    });
    this.canvas.addEventListener('pointerdown', this.onPointerDown);
    this.canvas.addEventListener('pointermove', this.onPointerMove);
    this.canvas.addEventListener('pointerup', this.onPointerUp);
    this.canvas.addEventListener('pointercancel', this.onPointerUp);
    this.canvas.addEventListener('pointerleave', this.onPointerLeave);
    this.canvas.addEventListener('dblclick', this.onDoubleClick);
    this.canvas.addEventListener('wheel', this.onWheel, { passive: false });
  }

  destroy(): void {
    this.destroyed = true;
    this.sim?.stop();
    this.imageQueue = [];
    cancelAnimationFrame(this.frame);
    window.clearTimeout(this.idle);
    this.resizeObserver.disconnect();
    this.themeObserver.disconnect();
    this.motionQuery.removeEventListener('change', this.onMotionChange);
    this.dprQuery?.removeEventListener('change', this.onDprChange);
    this.canvas.remove();
  }

  private get reduceMotion(): boolean {
    return this.motionQuery.matches;
  }

  private watchDpr(): void {
    this.dprQuery?.removeEventListener('change', this.onDprChange);
    this.dprQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
    this.dprQuery.addEventListener('change', this.onDprChange);
  }

  private onDprChange = () => {
    if (this.destroyed) return;
    this.watchDpr();
    this.resize();
  };

  private onMotionChange = () => {
    if (this.reduceMotion) this.finishMotion();
    this.requestDraw();
  };

  private finishMotion(): void {
    if (this.camera) this.transform = this.camera.to;
    this.camera = null;
    if (this.travel) for (const n of this.nodes) [n.px, n.py] = this.home(n);
    this.travel = null;
  }

  /* ---- data ------------------------------------------------------------- */

  setData(nodes: GraphNode[], edges: GraphEdge[], clusters: ClusterInfo[], clusterEdges?: readonly ClusterEdge[]): void {
    this.sim?.stop();
    this.sim = null;
    this.camera = null;
    this.travel = null;
    this.ego = new Map();
    this.beforeSelection = null;
    this.userInteracted = false;
    this.labelKey = '';
    this.lastDraw = 0;
    this.clusters = new Map(clusters.map((c) => [c.id, c]));

    const wedge = new Map(clusters.map((c, i) => [c.id, (i / Math.max(clusters.length, 1)) * Math.PI * 2]));
    const located = (n: GraphNode) => Number.isFinite(n.x) && Number.isFinite(n.y);
    const hasLayout = nodes.length > 0 && nodes.filter(located).length >= nodes.length * 0.8;
    this.nodes = nodes.map((n, i) => {
      // Without coordinates every group starts as its own wedge; the golden angle spreads it deterministically.
      const angle = (n.cluster_id != null ? (wedge.get(n.cluster_id) ?? 0) : i * 2.4) + ((i * 0.618) % 1) * 0.5;
      const reach = 160 + ((i * 0.382) % 1) * 120;
      const x = located(n) ? n.x! : Math.cos(angle) * reach;
      const y = located(n) ? n.y! : Math.sin(angle) * reach;
      return {
        id: n.id,
        name: n.name,
        cluster_id: n.cluster_id,
        color: (n.cluster_id != null && this.clusters.get(n.cluster_id)?.color) || NO_GROUP,
        radius: nodeRadius(n.stargazers_count),
        stars: n.stargazers_count,
        avatar: avatarUrl(n.owner_avatar_url),
        meta: [`★ ${compactCount(n.stargazers_count)}`, n.language].filter(Boolean).join(' · '),
        summary: stripInlineCode(n.ai_summary || n.description || ''),
        rank: 0,
        gap: 0,
        x, y, mapX: x, mapY: y, px: x, py: y, fromX: x, fromY: y,
        fade: 1, face: 0, labelAlpha: 0, label: null,
      };
    });
    this.nodeById = new Map(this.nodes.map((n) => [n.id, n]));
    const seen = new Map<number | null, number>();
    for (const n of [...this.nodes].sort((a, b) => b.stars - a.stars || a.id - b.id)) {
      n.rank = seen.get(n.cluster_id) ?? 0;
      seen.set(n.cluster_id, n.rank + 1);
    }

    this.links = edges.flatMap(([s, t, weight]) => {
      const source = this.nodeById.get(s);
      const target = this.nodeById.get(t);
      return source && target ? [{ source, target, sourceId: s, targetId: t, weight }] : [];
    });
    this.linksOf = new Map();
    for (const { sourceId, targetId, weight } of this.links) {
      for (const [from, to] of [[sourceId, targetId], [targetId, sourceId]]) {
        const list = this.linksOf.get(from);
        if (list) list.push({ id: to, weight });
        else this.linksOf.set(from, [{ id: to, weight }]);
      }
    }
    this.overview = buildOverviewLinks(this.links);
    this.bridges = (clusterEdges?.length ? clusterEdges.map(([a, b, , count]) => ({ a, b, count })) : this.countBridges()).slice(0, 36);

    if (!hasLayout && this.nodes.length) {
      const sim = this.simulation();
      const until = performance.now() + LAYOUT_BUDGET_MS;
      for (let i = 0; i < 300 && performance.now() < until; i += 1) sim.tick();
      sim.stop();
    }
    for (const n of this.nodes) [n.mapX, n.mapY] = [n.x, n.y];
    this.measureGaps();
    this.summaryLines.clear();
    this.measureAhead();
    this.portrait = null;
    this.orient();
    this.fit(0);
    this.requestDraw();
  }

  private countBridges(): { a: number; b: number; count: number }[] {
    const found = new Map<string, { a: number; b: number; count: number }>();
    for (const { source, target } of this.links) {
      if (source.cluster_id == null || target.cluster_id == null || source.cluster_id === target.cluster_id) continue;
      const [a, b] = [Math.min(source.cluster_id, target.cluster_id), Math.max(source.cluster_id, target.cluster_id)];
      const entry = found.get(`${a}:${b}`);
      if (entry) entry.count += 1;
      else found.set(`${a}:${b}`, { a, b, count: 1 });
    }
    return [...found.values()].sort((x, y) => y.count - x.count);
  }

  /**
   * The map is laid out wide. On a tall stage it turns a quarter, and in both cases the groups spread along
   * the longer side to use the room; each group keeps its own shape.
   */
  private orient(): void {
    if (!this.width || !this.nodes.length) return;
    const portrait = this.height > this.width * 1.15;
    if (portrait === this.portrait) return;
    this.portrait = portrait;
    const groups = new Map<number | string, { x: number; y: number; n: number }>();
    let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
    for (const n of this.nodes) {
      [n.x, n.y] = portrait ? [n.mapY, n.mapX] : [n.mapX, n.mapY];
      x0 = Math.min(x0, n.x);
      x1 = Math.max(x1, n.x);
      y0 = Math.min(y0, n.y);
      y1 = Math.max(y1, n.y);
      const key = n.cluster_id ?? `n${n.id}`;
      const g = groups.get(key) ?? { x: 0, y: 0, n: 0 };
      g.x += n.x;
      g.y += n.y;
      g.n += 1;
      groups.set(key, g);
    }
    const stage = this.stage();
    const wanted = (stage.x1 - stage.x0) / (stage.y1 - stage.y0) / (Math.max(1, x1 - x0) / Math.max(1, y1 - y0));
    const spreadX = portrait ? 0 : Math.min(0.25, Math.max(0, wanted - 1));
    const spreadY = portrait ? Math.min(0.7, Math.max(0, 1 / wanted - 1)) : 0;
    for (const n of this.nodes) {
      const g = groups.get(n.cluster_id ?? `n${n.id}`)!;
      n.x += (g.x / g.n) * spreadX;
      n.y += (g.y / g.n) * spreadY;
      if (!this.ego.size) [n.px, n.py] = [n.x, n.y];
    }
    this.labelKey = '';
  }

  private simulation(): Simulation<MapNode, MapLink> {
    this.sim ??= createLayoutSimulation(this.nodes, this.links).on('tick', () => {
      if (!this.travel) for (const n of this.nodes) [n.px, n.py] = this.home(n);
      this.labelKey = STALE;
      this.requestDraw();
    }).on('end', () => {
      this.measureGaps();
      this.labelKey = '';
      this.requestDraw();
    });
    return this.sim;
  }

  /* ---- view ------------------------------------------------------------- */

  setView(view: GraphView): void {
    const prev = this.view;
    this.view = view;
    const selectionChanged = view.selectedId !== prev.selectedId;
    const visibleChanged = !sameIds(view.visible, prev.visible);
    const pathChanged = !sameIds(view.pathNodes ?? EMPTY, prev.pathNodes ?? EMPTY);
    if (visibleChanged) this.beforeSelection = null;
    if (selectionChanged || pathChanged || (visibleChanged && view.selectedId != null)) this.arrange(prev.selectedId == null);
    this.labelKey = '';
    this.requestDraw();
  }

  /**
   * Take repositories off the map without moving anything else: names stay where they belong once everything is
   * shown, so a replay does not make them jump. `instant` skips the fade.
   */
  hide(ids: ReadonlySet<number>, instant = false): void {
    this.hidden = ids;
    if (instant) for (const n of this.nodes) n.fade = this.emphasis(n);
    this.requestDraw();
  }

  /** Spread the selected repository's neighbours over the stage, or send everything home. */
  private arrange(fromMap: boolean): void {
    const { selectedId, pathNodes, visible } = this.view;
    const selected = selectedId == null || pathNodes?.size ? undefined : this.nodeById.get(selectedId);
    this.measure();
    const wasOpen = this.ego.size > 0;
    if (!selected) {
      this.ego = new Map();
      this.startTravel();
      if (selectedId == null && (wasOpen || this.beforeSelection)) {
        const back = this.beforeSelection ?? this.fitTransform(this.visibleNodes());
        this.beforeSelection = null;
        if (back) this.moveCamera(back, MOVE_MS);
      }
      return;
    }
    if (fromMap && !this.beforeSelection) this.beforeSelection = this.camera?.to ?? this.transform;
    const stage = this.stage();
    this.ego = egoLayout({
      selectedId: selected.id,
      linksOf: (id) => (this.linksOf.get(id) ?? []).filter((l) => visible.has(l.id)),
      positionOf: (id) => this.nodeById.get(id),
      // Room for a label on both sides and below.
      width: Math.max(120, stage.x1 - stage.x0 - (this.tight ? 96 : 210)),
      height: Math.max(120, stage.y1 - stage.y0 - 88),
    });
    const cx = (stage.x0 + stage.x1) / 2;
    const cy = (stage.y0 + stage.y1) / 2 - 12;
    const sizeOf = (n: MapNode, strong: boolean): EgoSize => {
      const radius = this.egoRadius(n);
      const { w, h } = this.describe(n, EGO_ZOOM, strong, true);
      return { half: Math.max(radius, w / 2), top: radius, bottom: radius + LABEL_GAP + h };
    };
    // Four more pixels for the ring around the selected avatar.
    const own = sizeOf(selected, true);
    settleEgo(
      this.ego,
      { half: Math.max(own.half, this.egoRadius(selected) + 4), top: own.top + 4, bottom: own.bottom },
      (id) => sizeOf(this.nodeById.get(id)!, false),
      { x0: stage.x0 - cx, y0: stage.y0 - cy, x1: stage.x1 - cx, y1: stage.y1 - cy },
    );
    // The slots are world positions that match this zoom level; panning and zooming then work as usual.
    this.startTravel();
    this.moveCamera({ k: EGO_ZOOM, x: cx - selected.x * EGO_ZOOM, y: cy - selected.y * EGO_ZOOM }, MOVE_MS);
  }

  private home(n: MapNode): [number, number] {
    const slot = this.ego.get(n.id);
    const centre = slot && this.view.selectedId != null ? this.nodeById.get(this.view.selectedId) : undefined;
    return slot && centre ? [centre.x + slot.dx / EGO_ZOOM, centre.y + slot.dy / EGO_ZOOM] : [n.x, n.y];
  }

  private startTravel(): void {
    for (const n of this.nodes) [n.fromX, n.fromY] = [n.px, n.py];
    // A link that opens on a repository starts there; nothing travels before the first frame.
    this.travel = { start: performance.now(), duration: this.reduceMotion || !this.lastDraw ? 0 : MOVE_MS };
    this.requestDraw();
  }

  setExternalClusterHover(clusterId: number | null): void {
    if (clusterId === this.externalClusterId) return;
    this.externalClusterId = clusterId;
    this.requestDraw();
  }

  setExternalNodeHover(nodeId: number | null): void {
    if (nodeId === this.externalNodeId) return;
    this.externalNodeId = nodeId;
    this.syncHoverLinks();
  }

  private syncHoverLinks(): void {
    const id = this.hoverId ?? this.externalNodeId;
    this.hoverLinks = id == null ? EMPTY : new Set((this.linksOf.get(id) ?? []).map((l) => l.id));
    this.labelKey = '';
    this.requestDraw();
  }

  setRightInset(px: number): void {
    this.rightInset = Math.max(0, px);
  }

  /** Bring the selection back to the middle, for example after a panel opened over the stage. */
  recentre(): void {
    this.arrange(false);
  }

  /* ---- camera ----------------------------------------------------------- */

  /** The part of the canvas no floating control covers. */
  private stage(): Box {
    const small = this.width < 520;
    return { x0: small ? 12 : 28, y0: small ? 56 : 52, x1: Math.max(140, this.width - this.rightInset - (small ? 12 : 28)), y1: Math.max(140, this.height - (small ? 56 : 60)) };
  }

  private visibleNodes(): MapNode[] {
    const { visible } = this.view;
    const shown = visible.size && visible.size < this.nodes.length ? this.nodes.filter((n) => visible.has(n.id)) : this.nodes;
    return shown.length ? shown : this.nodes;
  }

  private fitTransform(targets: readonly MapNode[], maxZoom = MAX_ZOOM): Transform | null {
    if (!targets.length || !this.width || !this.height) return null;
    const stage = this.stage();
    let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
    for (const n of targets) {
      x0 = Math.min(x0, n.x);
      x1 = Math.max(x1, n.x);
      y0 = Math.min(y0, n.y);
      y1 = Math.max(y1, n.y);
    }
    // Names sit beside the outermost dots, group names above and below them.
    const side = this.width < 520 ? 24 : 56;
    const [w, h] = [Math.max(80, stage.x1 - stage.x0 - side * 2), Math.max(80, stage.y1 - stage.y0 - 72)];
    const k = Math.min(maxZoom, targets.length < 40 ? 2.6 : MAX_ZOOM, Math.max(MIN_ZOOM, Math.min(w / Math.max(x1 - x0, 1), h / Math.max(y1 - y0, 1))));
    return { k, x: (stage.x0 + stage.x1) / 2 - ((x0 + x1) / 2) * k, y: (stage.y0 + stage.y1) / 2 - ((y0 + y1) / 2) * k };
  }

  private fit(duration: number): void {
    const target = this.fitTransform(this.visibleNodes());
    if (target) this.moveCamera(target, duration);
  }

  fitNodes(ids: readonly number[], duration = MOVE_MS): void {
    this.measure();
    const target = this.fitTransform(ids.flatMap((id) => this.nodeById.get(id) ?? []));
    if (!target) return;
    this.userInteracted = true;
    this.moveCamera(target, duration);
  }

  fitVisible(duration = 320): void {
    this.measure();
    this.userInteracted = false;
    this.fit(duration);
  }

  resetView(): void {
    if (this.ego.size) this.arrange(false);
    else this.fitVisible(280);
  }

  zoomBy(factor: number): void {
    this.measure();
    if (!this.width) return;
    this.userInteracted = true;
    const stage = this.stage();
    this.zoomAt((stage.x0 + stage.x1) / 2, (stage.y0 + stage.y1) / 2, factor, 180);
  }

  private zoomAt(cx: number, cy: number, factor: number, duration: number, origin = this.camera?.to ?? this.transform): void {
    const k = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, origin.k * factor));
    const ratio = k / origin.k;
    this.moveCamera({ k, x: cx - (cx - origin.x) * ratio, y: cy - (cy - origin.y) * ratio }, duration);
  }

  private moveCamera(to: Transform, duration: number): void {
    if (duration <= 0 || this.reduceMotion || !this.lastDraw) {
      this.camera = null;
      this.transform = to;
    } else this.camera = { from: { ...this.transform }, to, start: performance.now(), duration };
    this.requestDraw();
  }

  private measure(): void {
    const rect = this.host.getBoundingClientRect();
    this.width = rect.width;
    this.height = rect.height;
  }

  private resize(): void {
    const prev = { width: this.width, height: this.height, left: this.left, dpr: this.dpr };
    this.measure();
    this.left = this.host.getBoundingClientRect().left;
    this.dpr = window.devicePixelRatio || 1;
    if (prev.width === this.width && prev.height === this.height && prev.dpr === this.dpr && this.canvas.style.width) return;
    this.canvas.width = Math.max(1, Math.round(this.width * this.dpr));
    this.canvas.height = Math.max(1, Math.round(this.height * this.dpr));
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.labelKey = '';
    if (!this.nodes.length) return;
    this.orient();
    // Keep the map still on screen while a side panel changes the stage, then settle into the new room.
    const slide = prev.left - this.left;
    this.transform = { ...this.transform, x: this.transform.x + slide };
    if (this.view.selectedId != null && this.ego.size) this.arrange(false);
    else if (!this.userInteracted) this.fit(prev.width ? 240 : 0);
    else this.moveCamera({ ...this.transform, x: this.transform.x + (this.width - prev.width) / 2 - slide, y: this.transform.y + (this.height - prev.height) / 2 }, 240);
    this.paint(performance.now());
  }

  /* ---- pointer ---------------------------------------------------------- */

  private local(e: { clientX: number; clientY: number }): { sx: number; sy: number } {
    const rect = this.canvas.getBoundingClientRect();
    return { sx: e.clientX - rect.left, sy: e.clientY - rect.top };
  }

  /** Where a repository's avatar is on the page. */
  avatarRect(id: number): DOMRect | null {
    const n = this.nodeById.get(id);
    if (!n) return null;
    const { left, top } = this.canvas.getBoundingClientRect();
    const { k, x, y } = this.transform;
    const r = this.screenRadius(n);
    return new DOMRect(left + n.px * k + x - r, top + n.py * k + y - r, r * 2, r * 2);
  }

  private hitNode(sx: number, sy: number): MapNode | null {
    const { k, x, y } = this.transform;
    let best: MapNode | null = null;
    let bestDist = Infinity;
    for (const n of this.nodes) {
      if (n.fade < 0.3) continue;
      const d = Math.hypot(n.px * k + x - sx, n.py * k + y - sy) - this.screenRadius(n);
      if (d < 7 && d < bestDist) [best, bestDist] = [n, d];
    }
    if (best) return best;
    for (const n of this.nodes) {
      if (!n.label || n.labelAlpha < 0.5) continue;
      const b = labelBox(n.px * k + x, n.py * k + y, this.screenRadius(n), n.label.w, n.label.h, n.label.side);
      if (sx >= b.x0 && sx <= b.x1 && sy >= b.y0 && sy <= b.y1) return n;
    }
    return null;
  }

  private hitTheme(sx: number, sy: number): number | null {
    if (this.view.selectedId != null) return null;
    const x = sx - this.transform.x;
    const y = sy - this.transform.y;
    return this.themes.find(({ box: b }) => x >= b.x0 - 4 && x <= b.x1 + 4 && y >= b.y0 - 4 && y <= b.y1 + 4)?.id ?? null;
  }

  private onPointerDown = (e: PointerEvent) => {
    this.canvas.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.camera = null;
    if (this.pointers.size === 2) {
      this.releaseNode();
      const [a, b] = [...this.pointers.values()];
      const { sx, sy } = this.local({ clientX: (a.x + b.x) / 2, clientY: (a.y + b.y) / 2 });
      this.gesture = { kind: 'pinch', distance: Math.hypot(a.x - b.x, a.y - b.y), origin: { ...this.transform }, center: { x: sx, y: sy } };
      return;
    }
    const { sx, sy } = this.local(e);
    const node = this.hitNode(sx, sy);
    this.gesture = node ? { kind: 'drag', node, startX: sx, startY: sy, moved: false } : { kind: 'pan', startX: sx, startY: sy, origin: { ...this.transform }, moved: false };
    this.canvas.style.cursor = 'grabbing';
  };

  private onPointerMove = (e: PointerEvent) => {
    if (this.pointers.has(e.pointerId)) this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const { sx, sy } = this.local(e);
    const g = this.gesture;
    if (g?.kind === 'pinch' && this.pointers.size === 2) {
      const [a, b] = [...this.pointers.values()];
      this.userInteracted = true;
      this.zoomAt(g.center.x, g.center.y, Math.hypot(a.x - b.x, a.y - b.y) / Math.max(1, g.distance), 0, g.origin);
    } else if (g?.kind === 'drag') {
      if (!g.moved && Math.hypot(sx - g.startX, sy - g.startY) <= 3) return;
      const x = (sx - this.transform.x) / this.transform.k;
      const y = (sy - this.transform.y) / this.transform.k;
      this.dragNode(g.node, x, y, !g.moved);
      g.moved = true;
    } else if (g?.kind === 'pan') {
      if (!g.moved && Math.hypot(sx - g.startX, sy - g.startY) <= 3) return;
      g.moved = this.userInteracted = true;
      this.transform = { ...g.origin, x: g.origin.x + sx - g.startX, y: g.origin.y + sy - g.startY };
      this.requestDraw();
    } else if (e.pointerType === 'mouse') {
      const node = this.hitNode(sx, sy);
      this.setHover(node?.id ?? null, node ? null : this.hitTheme(sx, sy));
    }
  };

  /** Around a selection a node only changes its own place; on the map its links pull the others along. */
  private dragNode(node: MapNode, x: number, y: number, first: boolean): void {
    const slot = this.ego.get(node.id);
    const centre = this.view.selectedId == null ? undefined : this.nodeById.get(this.view.selectedId);
    if (this.ego.size && centre) {
      if (slot) {
        slot.dx = (x - centre.x) * EGO_ZOOM;
        slot.dy = (y - centre.y) * EGO_ZOOM;
        if (!this.travel) [node.px, node.py] = [x, y];
        this.labelKey = '';
        this.requestDraw();
      }
      return;
    }
    if (this.reduceMotion) {
      Object.assign(node, { x, y, px: x, py: y });
      this.labelKey = '';
      this.requestDraw();
      return;
    }
    const sim = this.simulation();
    if (first) sim.alphaTarget(0.12).restart();
    node.fx = x;
    node.fy = y;
  }

  /** Let go of the node being dragged, however the drag ends, so the simulation can come to rest. */
  private releaseNode(): void {
    if (this.gesture?.kind !== 'drag') return;
    this.gesture.node.fx = this.gesture.node.fy = undefined;
    if (this.gesture.moved) this.sim?.alphaTarget(0);
  }

  private onPointerUp = (e: PointerEvent) => {
    this.pointers.delete(e.pointerId);
    this.releaseNode();
    const g = this.gesture;
    this.gesture = null;
    this.canvas.style.cursor = this.hoverId != null || this.hoverClusterId != null ? 'pointer' : 'grab';
    if (e.type === 'pointercancel') return;
    if (g?.kind === 'drag') {
      if (!g.moved) this.callbacks.onSelect(g.node.id);
    } else if (g?.kind === 'pan' && !g.moved) {
      const { sx, sy } = this.local(e);
      const cluster = this.hitTheme(sx, sy);
      if (cluster != null) this.callbacks.onClusterClick?.(cluster);
      else this.callbacks.onSelect(null);
    }
  };

  private onPointerLeave = () => {
    if (!this.gesture) this.setHover(null, null);
  };

  private onDoubleClick = (e: MouseEvent) => {
    const { sx, sy } = this.local(e);
    const node = this.hitNode(sx, sy);
    if (node) this.callbacks.onNodeDoubleClick?.(node.id);
    else this.resetView();
  };

  private onWheel = (e: WheelEvent) => {
    e.preventDefault();
    this.userInteracted = true;
    const { sx, sy } = this.local(e);
    this.zoomAt(sx, sy, Math.exp(-e.deltaY * (e.ctrlKey ? 0.008 : 0.002)), 0, this.transform);
  };

  private setHover(id: number | null, clusterId: number | null): void {
    if (id === this.hoverId && clusterId === this.hoverClusterId) return;
    const nodeChanged = id !== this.hoverId;
    this.hoverId = id;
    this.hoverClusterId = clusterId;
    if (!this.gesture) this.canvas.style.cursor = id != null || clusterId != null ? 'pointer' : 'grab';
    if (nodeChanged) {
      this.callbacks.onHover(id);
      this.syncHoverLinks();
    } else this.requestDraw();
  }

  /* ---- drawing ---------------------------------------------------------- */

  private requestDraw(): void {
    if (!this.frame && !this.destroyed) this.frame = requestAnimationFrame(this.draw);
  }

  private draw = (now: number) => {
    this.frame = 0;
    this.paint(now);
  };

  private paint(now: number): void {
    const dt = this.lastDraw ? Math.min(0.05, Math.max(0.001, (now - this.lastDraw) / 1000)) : 1 / 60;
    this.lastDraw = now;
    if (this.camera) {
      const { from, to, start, duration } = this.camera;
      const t = Math.min(1, Math.max(0, now - start) / duration);
      const e = easeOutQuart(t);
      this.transform = { k: mix(from.k, to.k, e), x: mix(from.x, to.x, e), y: mix(from.y, to.y, e) };
      if (t >= 1) this.camera = null;
    }
    if (this.travel) {
      const { start, duration } = this.travel;
      const t = duration ? Math.min(1, Math.max(0, now - start) / duration) : 1;
      const e = easeOutQuart(t);
      for (const n of this.nodes) {
        const [x, y] = this.home(n);
        n.px = mix(n.fromX, x, e);
        n.py = mix(n.fromY, y, e);
      }
      if (t >= 1) this.travel = null;
    }

    const { ctx, transform: tf } = this;
    const zoomPct = Math.max(5, Math.round(tf.k * 100));
    if (zoomPct !== this.lastZoomPct) {
      this.lastZoomPct = zoomPct;
      this.callbacks.onZoomChange?.(zoomPct);
    }
    const fading = this.updateNodes(dt);
    const placing = this.placeLabels(tf.k, now);
    const labelsFading = this.updateLabels(dt);

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.spriteBudget = 3;
    this.textBudget = 3;
    ctx.clearRect(0, 0, this.width, this.height);
    if (this.view.showTrajectories) {
      this.drawBridges();
      this.drawLinks();
    }
    const { selectedId, pathNodes } = this.view;
    const hover = this.hoverId ?? this.externalNodeId;
    const front: MapNode[] = [];
    for (const n of this.nodes) {
      if (n.id === selectedId || n.id === hover || this.ego.has(n.id) || pathNodes?.has(n.id)) front.push(n);
      else this.drawNode(n);
    }
    front.forEach((n) => this.drawNode(n));
    this.drawThemes();
    for (const n of this.nodes) if (n.label && n.labelAlpha > 0.02 && !this.hidden.has(n.id)) this.drawLabel(n);
    if (this.camera || this.travel || fading || labelsFading || placing) this.requestDraw();
  }

  private emphasis(n: MapNode): number {
    const { selectedId, visible, pathNodes } = this.view;
    const hover = this.hoverId ?? this.externalNodeId;
    if (this.hidden.has(n.id)) return 0;
    if (pathNodes?.size) return pathNodes.has(n.id) || n.id === hover || n.id === selectedId ? 1 : 0.12;
    if (n.id === selectedId || n.id === hover) return 1;
    if (!visible.has(n.id)) return 0.1;
    if (selectedId != null) {
      const slot = this.ego.get(n.id);
      if (!slot) return 0;
      if (hover != null && hover !== selectedId && !this.hoverLinks.has(n.id)) return 0.35;
      return slot.hop === 1 ? 1 : 0.75;
    }
    if (hover != null) return this.hoverLinks.has(n.id) ? 1 : 0.22;
    const cluster = this.hoverClusterId ?? this.externalClusterId;
    return cluster == null || n.cluster_id === cluster ? 1 : 0.18;
  }

  private updateNodes(dt: number): boolean {
    const step = this.reduceMotion ? 1 : damp(14, dt);
    let moving = false;
    for (const n of this.nodes) {
      const fade = this.emphasis(n);
      if (Math.abs(n.fade - fade) < 0.01) n.fade = fade;
      else {
        n.fade += (fade - n.fade) * step;
        moving = true;
      }
      const placed = this.ego.has(n.id) || n.id === this.view.selectedId || Boolean(this.view.pathNodes?.has(n.id));
      const face = this.view.selectedId != null && this.ego.size ? (placed ? 1 : 0) : placed || this.view.hqRendering ? 1 : 0;
      if (Math.abs(n.face - face) < 0.02) n.face = face;
      else {
        n.face += (face - n.face) * step;
        moving = true;
        // Labels keep clear of avatars, so they are placed again as those grow.
        this.labelKey = STALE;
      }
    }
    return moving;
  }

  /** Half the way to the nearest neighbour: an avatar never grows past it, so none overlap. */
  private measureGaps(): void {
    for (const n of this.nodes) n.gap = Infinity;
    for (let i = 0; i < this.nodes.length; i += 1) {
      for (let j = i + 1; j < this.nodes.length; j += 1) {
        const [a, b] = [this.nodes[i], this.nodes[j]];
        const half = Math.hypot(a.x - b.x, a.y - b.y) / 2;
        if (half < a.gap) a.gap = half;
        if (half < b.gap) b.gap = half;
      }
    }
  }

  /** Little room for a selection: a phone, or the list and the details open next to the map. */
  private get tight(): boolean {
    const stage = this.stage();
    return stage.x1 - stage.x0 < 480;
  }

  private egoRadius(n: MapNode): number {
    const scale = this.tight ? 0.8 : 1;
    if (n.id === this.view.selectedId) return 30 * scale;
    return (11 + n.radius * 0.3) * (this.ego.get(n.id)?.hop === 1 ? 1.15 : 0.8) * scale;
  }

  private screenRadius(n: MapNode): number {
    const { k } = this.transform;
    const dot = (2 + n.radius * 0.3) * Math.min(1.7, Math.max(0.3, k) ** 0.6);
    if (n.face <= 0) return dot;
    const inEgo = this.ego.size > 0 && (n.id === this.view.selectedId || this.ego.has(n.id));
    // Around a selection avatars shrink with the space between them when zooming out.
    const face = inEgo
      ? this.egoRadius(n) * Math.min(1, k / EGO_ZOOM)
      : Math.min((11 + n.radius * 0.3) * Math.min(1.5, Math.max(k < 1 ? 0.6 + k * 0.4 : 1, k / 2.6)), n.gap * k * 0.86);
    return mix(dot, face, n.face);
  }

  /* ---- labels ----------------------------------------------------------- */

  private textWidth(font: string, text: string): number {
    const key = `${font}|${text}`;
    let width = this.textWidths.get(key);
    if (width === undefined) {
      if (this.textWidths.size > 30_000) this.textWidths.clear();
      this.ctx.font = font;
      width = this.ctx.measureText(text).width;
      this.textWidths.set(key, width);
    }
    return width;
  }

  private truncate(font: string, text: string, max: number): string {
    if (this.textWidth(font, text) <= max) return text;
    let lo = 1;
    let hi = text.length;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.textWidth(font, `${text.slice(0, mid)}…`) <= max) lo = mid;
      else hi = mid - 1;
    }
    return `${text.slice(0, lo).trimEnd()}…`;
  }

  /** Break at spaces, or between any two CJK characters. */
  private wrap(font: string, text: string, max: number, count: number): string[] {
    const words = text.match(/(?:[^\s\u2e80-\u9fff\uff00-\uffef]+|[\u2e80-\u9fff\uff00-\uffef])[，。、；：！？）」』》】”…,.;:!?)]*\s*/g) ?? [];
    const lines: string[] = [];
    let line = '';
    let width = 0;
    for (let i = 0; i < words.length; i += 1) {
      // Added up word by word: the same words come back in every summary, a whole line never does.
      const next = this.textWidth(font, words[i]);
      if (!line || width + next <= max) {
        line += words[i];
        width += next;
        continue;
      }
      if (lines.length === count - 1) return [...lines, this.truncate(font, line + words.slice(i).join('').slice(0, 80), max)];
      lines.push(line.trimEnd());
      line = words[i];
      width = next;
    }
    return line ? [...lines, this.truncate(font, line.trimEnd(), max)] : lines;
  }

  private summaryOf(n: MapNode): string[] {
    let lines = this.summaryLines.get(n.id);
    if (!lines) this.summaryLines.set(n.id, (lines = this.wrap(META_FONT, n.summary, 210, 2)));
    return lines;
  }

  /** Measures close-up labels a few at a time after loading, so the first zoom in does not measure them all in one frame. */
  private measureAhead(): void {
    window.clearTimeout(this.idle);
    let i = 0;
    const step = () => {
      const until = performance.now() + 3;
      while (i < this.nodes.length && performance.now() < until) this.describe(this.nodes[i++], SUMMARY_FROM, true, false);
      if (i < this.nodes.length) this.idle = window.setTimeout(step, 30);
    };
    this.idle = window.setTimeout(step, 300);
  }

  private nameFont(n: { strong: boolean }): string {
    return `${n.strong ? 600 : 500} ${n.strong ? 14 : 12}px ${FONT}`;
  }

  private describe(n: MapNode, k: number, strong: boolean, inEgo: boolean): Omit<NodeLabel, 'side'> {
    const small = this.width < 520 || (inEgo && this.tight);
    const nameFont = this.nameFont({ strong });
    const name = this.truncate(nameFont, n.name, small ? 96 : strong ? 220 : 160);
    const lines: string[] = [];
    if (inEgo ? strong || (!small && this.ego.get(n.id)?.hop === 1) : k >= DETAILS_FROM) lines.push(this.truncate(META_FONT, n.meta, 200));
    if (!inEgo && k >= SUMMARY_FROM && n.summary) lines.push(...this.summaryOf(n));
    const w = Math.max(this.textWidth(nameFont, name), ...lines.map((l) => this.textWidth(META_FONT, l)));
    return { name, lines, w, h: (strong ? 18 : 16) + lines.length * 16, strong };
  }

  /** Decides which labels are drawn; panning alone never moves one. Returns whether it still has to run again. */
  private placeLabels(k: number, now: number): boolean {
    const { selectedId, visible, pathNodes, showClusterLabels } = this.view;
    const hover = this.hoverId ?? this.externalNodeId;
    const { x, y } = this.transform;
    // Close up most of the map is off screen; only the part around the stage needs labels, redone as it moves.
    const near = k >= NAMES_FROM * 1.5;
    const [cellX, cellY] = near ? [Math.round((x / this.width) * 2), Math.round((y / this.height) * 2)] : [0, 0];
    if (!this.userInteracted) this.fitAt = `${Math.round(x)},${Math.round(y)}`;
    const key = `${k.toFixed(3)}|${hover ?? ''}|${cellX},${cellY}|${this.fitAt}`;
    if (this.labelKey === key && !this.travel) return false;
    if (this.labelKey && now - this.placedAt < PLACE_MS) return true;
    this.labelKey = key;
    this.placedAt = now;
    const around = { x0: -x - this.width * 0.4, y0: -y - this.height * 0.4, x1: -x + this.width * 1.4, y1: -y + this.height * 1.4 };
    const reachable = (n: MapNode) => !near || (n.px * k > around.x0 && n.px * k < around.x1 && n.py * k > around.y0 && n.py * k < around.y1);

    const grid = new BoxGrid();
    const onPath = Boolean(pathNodes?.size);
    // Also without a single neighbour to show: everything but the selected one is faded out.
    const inEgo = selectedId != null && !onPath;
    const shown = (n: MapNode) => (onPath ? pathNodes!.has(n.id) || n.id === hover : inEgo ? this.ego.has(n.id) || n.id === selectedId : visible.has(n.id));
    const dots = new Map<number, Box>();
    for (const n of this.nodes) {
      if (!shown(n) || !reachable(n)) continue;
      const r = this.screenRadius(n);
      const box = { x0: n.px * k - r, y0: n.py * k - r, x1: n.px * k + r, y1: n.py * k + r };
      dots.set(n.id, box);
      grid.add(box);
    }
    // Labels stay inside the stage unless the map was moved, where the edge cuts off nodes anyway.
    const stage = this.stage();
    const within = this.userInteracted && !inEgo ? null : { x0: stage.x0 - 8 - x, y0: stage.y0 - 40 - y, x1: stage.x1 + 8 - x, y1: stage.y1 + 12 - y };
    // The button in the top left corner is the one control that reaches into that space.
    if (within) grid.add({ x0: -x, y0: -y, x1: CORNER - x, y1: CORNER - y });

    this.themes = [];
    if (showClusterLabels && !inEgo && !onPath) this.placeThemes(k, grid, dots, within);

    const compact = this.width < 520;
    const quota = visible.size > 40 ? (compact ? 1 : 3) + Math.max(0, Math.round((k - NAMES_FROM) * 24)) : Infinity;
    const priority = (n: MapNode) => (n.id === selectedId ? 1e9 : n.id === hover ? 1e8 : inEgo ? (this.ego.get(n.id)?.hop === 1 ? 1e6 : 0) + n.radius : -n.rank * 10 + n.radius);
    const wanted = this.nodes.filter((n) => dots.has(n.id) || n.id === hover).sort((a, b) => priority(b) - priority(a));
    const perCluster = new Map<number | null, number>();
    const next = new Set<MapNode>();
    for (const n of wanted) {
      const primary = n.id === selectedId || n.id === hover;
      const used = perCluster.get(n.cluster_id) ?? 0;
      if (!primary && !inEgo && !onPath && used >= quota) continue;
      let label = this.describe(n, k, primary || (!inEgo && k >= DETAILS_FROM), inEgo);
      const order: readonly LabelSide[] = inEgo ? ['below', 'above', 'right', 'left'] : ['right', 'below', 'left', 'above'];
      const place = () =>
        placeLabel(
          grid,
          { x: n.px * k, y: n.py * k, r: this.screenRadius(n), w: label.w, h: label.h },
          { previous: n.labelAlpha > 0.1 ? n.label?.side : undefined, own: dots.get(n.id), order, within },
        );
      let spot = place();
      if (!spot && primary && label.lines.length) {
        // No room for the full label: the name matters more than the facts under it.
        label = { ...label, lines: [], h: label.h - label.lines.length * 16, w: this.textWidth(this.nameFont(label), label.name) };
        spot = place();
      }
      // Nothing is drawn over an avatar: the hover card, the list row or the details panel gives the name instead.
      if (!spot) continue;
      n.label = { ...label, side: spot.side };
      grid.add(spot.box);
      next.add(n);
      perCluster.set(n.cluster_id, used + 1);
    }
    this.labelled = next;
    return false;
  }

  private placeThemes(k: number, grid: BoxGrid, dots: ReadonlyMap<number, Box>, within: Box | null): void {
    const compact = this.width < 520;
    const islands = new Map<number, { xs: number[]; ys: number[] }>();
    for (const n of this.nodes) {
      if (n.cluster_id == null || !dots.has(n.id)) continue;
      const island = islands.get(n.cluster_id) ?? { xs: [], ys: [] };
      island.xs.push(n.px * k);
      island.ys.push(n.py * k);
      islands.set(n.cluster_id, island);
    }
    const span = (v: number[]) => {
      // A stray member should not drag the name away from its group.
      v.sort((a, b) => a - b);
      const cut = Math.floor(v.length * 0.04);
      return [v[cut] - 6, v[v.length - 1 - cut] + 6];
    };
    const sorted = [...islands]
      .filter(([id, i]) => i.xs.length > 1 && this.clusters.get(id)?.name)
      .sort((a, b) => b[1].xs.length - a[1].xs.length)
      .map(([id, { xs, ys }]) => {
        const [x0, x1] = span(xs);
        const [y0, y1] = span(ys);
        return { id, count: xs.length, island: { x0, y0, x1, y1 } };
      });
    for (const { id, count, island } of sorted) {
      const cluster = this.clusters.get(id)!;
      const [head, ...rest] = cluster.name.split(' / ');
      const full = (compact ? 13 : 16) + (count > sorted[0].count * 0.55 ? (compact ? 2 : 4) : 0);
      const second = rest.length && !compact && k >= SUBTITLE_FROM ? this.truncate(META_FONT, rest.join(' / '), 220) : '';
      const others = sorted.flatMap((o) => (o.id === id ? [] : [o.island]));
      // Where the full name covers an avatar, a shorter one may fit. If not, zooming in brings the name back.
      for (const [size, sub] of [[full, second], [full, ''], [13, '']] as const) {
        const font = `600 ${size}px ${FONT}`;
        const text = this.truncate(font, head, compact ? 170 : 240);
        const w = Math.max(this.textWidth(font, text), sub ? this.textWidth(META_FONT, sub) : 0);
        const box = placeTheme(grid, island, w, Math.round(size * 1.25) + (sub ? 16 : 0), others, within);
        // Half a name says less than none.
        const { x, y } = this.transform;
        if (!box || (within && (box.x0 < -x || box.x1 > this.width - x || box.y0 < -y || box.y1 > this.height - y))) continue;
        grid.add({ x0: box.x0 - 6, y0: box.y0 - 4, x1: box.x1 + 6, y1: box.y1 + 4 });
        this.themes.push({ id, head: text, sub, size, color: cluster.color, box });
        break;
      }
    }
  }

  private updateLabels(dt: number): boolean {
    const step = this.reduceMotion ? 1 : damp(16, dt);
    let moving = false;
    for (const n of this.nodes) {
      if (!n.label) continue;
      const target = this.labelled.has(n) ? 1 : 0;
      if (Math.abs(n.labelAlpha - target) < 0.02) n.labelAlpha = target;
      else {
        n.labelAlpha += (target - n.labelAlpha) * step;
        moving = true;
      }
      if (!n.labelAlpha) n.label = null;
    }
    return moving;
  }

  /**
   * A label drawn once and then reused as an image: outlined text on every frame is what makes zooming stutter.
   * A step closer can bring dozens of new ones, so only a few lines are drawn per frame.
   * The rim in the canvas colour keeps a link behind the label from cutting through its letters.
   */
  private textImage(rows: readonly TextRow[], w: number, h: number, align: CanvasTextAlign, canWait: boolean): HTMLCanvasElement | null {
    const key = `${this.isDark ? 'd' : 'l'}${this.dpr}|${align}|${rows.map((row) => `${row.font}|${row.color}|${row.text}`).join('|')}`;
    const known = this.textImages.get(key);
    if (known) return known;
    if (canWait && this.textBudget <= 0) {
      this.requestDraw();
      return null;
    }
    this.textBudget -= rows.length;
    if (this.textImages.size > 900) this.textImages.clear();
    const image = document.createElement('canvas');
    image.width = Math.ceil((w + TEXT_PAD * 2) * this.dpr);
    image.height = Math.ceil((h + TEXT_PAD * 2) * this.dpr);
    const g = image.getContext('2d');
    if (g) {
      g.scale(this.dpr, this.dpr);
      g.textAlign = align;
      g.lineJoin = 'round';
      g.lineWidth = 3.5;
      g.strokeStyle = this.theme.canvas;
      const x = TEXT_PAD + (align === 'left' ? 0 : align === 'right' ? w : w / 2);
      for (const row of rows) {
        g.font = row.font;
        g.strokeText(row.text, x, TEXT_PAD + row.y);
      }
      for (const row of rows) {
        g.font = row.font;
        g.fillStyle = row.color;
        g.fillText(row.text, x, TEXT_PAD + row.y);
      }
    }
    this.textImages.set(key, image);
    return image;
  }

  private stamp(image: HTMLCanvasElement, x: number, y: number): void {
    const snap = (v: number) => Math.round((v - TEXT_PAD) * this.dpr) / this.dpr;
    this.ctx.drawImage(image, snap(x), snap(y), image.width / this.dpr, image.height / this.dpr);
  }

  private drawLabel(n: MapNode): void {
    const label = n.label!;
    const { k, x, y } = this.transform;
    const box = labelBox(n.px * k + x, n.py * k + y, this.screenRadius(n), label.w, label.h, label.side);
    if (box.x1 < 0 || box.x0 > this.width || box.y1 < 0 || box.y0 > this.height) return;
    const top = label.strong ? 18 : 16;
    const rows: TextRow[] = [
      { text: label.name, font: this.nameFont(label), color: this.theme.labelText, y: top - 4.5 },
      ...label.lines.map((text, i) => ({ text, font: META_FONT, color: this.theme.labelMuted, y: top + i * 16 + 12 })),
    ];
    const align = label.side === 'left' ? 'right' : label.side === 'right' ? 'left' : 'center';
    const image = this.textImage(rows, label.w, label.h, align, n.id !== this.hoverId && n.id !== this.view.selectedId);
    if (!image) return;
    this.ctx.globalAlpha = n.labelAlpha * (n.id === this.hoverId ? 1 : n.fade);
    this.stamp(image, box.x0, box.y0);
    this.ctx.globalAlpha = 1;
  }

  private drawThemes(): void {
    const { x, y } = this.transform;
    const hover = this.hoverId ?? this.externalNodeId;
    const focus = hover != null ? (this.nodeById.get(hover)?.cluster_id ?? null) : (this.hoverClusterId ?? this.externalClusterId);
    // A topic is named as soon as its first repository is there.
    const present = this.hidden.size ? new Set(this.nodes.filter((n) => this.view.visible.has(n.id) && !this.hidden.has(n.id)).map((n) => n.cluster_id)) : null;
    for (const t of this.themes) {
      if (present && !present.has(t.id)) continue;
      const { x0, y0, x1, y1 } = t.box;
      if (y0 + y > this.height || y1 + y < 0 || x0 + x > this.width || x1 + x < 0) continue;
      const rows: TextRow[] = [{ text: t.head, font: `600 ${t.size}px ${FONT}`, color: readableInk(t.color, this.isDark), y: t.size }];
      if (t.sub) rows.push({ text: t.sub, font: META_FONT, color: this.theme.labelMuted, y: Math.round(t.size * 1.25) + 11 });
      this.ctx.globalAlpha = focus == null || focus === t.id ? 1 : 0.25;
      this.stamp(this.textImage(rows, x1 - x0, y1 - y0, 'center', false)!, x0 + x, y0 + y);
    }
    this.ctx.globalAlpha = 1;
  }

  /* ---- links and nodes --------------------------------------------------- */

  private drawBridges(): void {
    const focus = this.hoverClusterId ?? this.externalClusterId;
    if (focus == null || this.view.selectedId != null || this.view.pathNodes?.size) return;
    const { ctx } = this;
    const { x, y } = this.transform;
    const at = new Map(this.themes.map((t) => [t.id, { x: (t.box.x0 + t.box.x1) / 2 + x, y: (t.box.y0 + t.box.y1) / 2 + y }]));
    ctx.strokeStyle = hexAlpha(this.clusters.get(focus)?.color ?? '', 0.35);
    for (const b of this.bridges) {
      if (b.a !== focus && b.b !== focus) continue;
      const from = at.get(b.a);
      const to = at.get(b.b);
      if (!from || !to) continue;
      ctx.lineWidth = Math.min(4, 0.75 + Math.log2(b.count + 1) * 0.5);
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.quadraticCurveTo((from.x + to.x) / 2 - (to.y - from.y) * 0.12, (from.y + to.y) / 2 + (to.x - from.x) * 0.12, to.x, to.y);
      ctx.stroke();
    }
  }

  private linkStyle(l: MapLink): { color: string; width: number } | null {
    const { selectedId, pathNodes, pathEdges, visible } = this.view;
    const [s, t] = [l.sourceId, l.targetId];
    if (pathNodes?.size) return pathEdges?.has(pathEdgeKey(s, t)) ? { color: this.theme.linkActive, width: 2 } : null;
    const hover = this.hoverId ?? this.externalNodeId;
    if (selectedId != null) {
      if (hover != null && hover !== selectedId && (s === hover || t === hover)) return { color: this.theme.linkActive, width: 1.5 };
      if (s === selectedId || t === selectedId) return this.ego.has(s === selectedId ? t : s) ? { color: this.theme.linkStrong, width: 0.75 + l.weight * 1.75 } : null;
      const [a, b] = [this.ego.get(s), this.ego.get(t)];
      return (a?.hop === 2 && a.via === t) || (b?.hop === 2 && b.via === s) ? { color: this.theme.linkDefault, width: 1 } : null;
    }
    if (hover != null && (s === hover || t === hover)) return visible.has(s) && visible.has(t) ? { color: this.theme.linkActive, width: 1.5 } : null;
    if (!visible.has(s) || !visible.has(t) || !this.overview.has(l)) return null;
    const same = l.source.cluster_id != null && l.source.cluster_id === l.target.cluster_id;
    // From afar links are texture inside a group; the ones between groups appear once there is room to follow them.
    const near = ramp(this.transform.k, 0.9, 1.5);
    if (!same && near < 0.05) return null;
    return { color: same ? hexAlpha(l.source.color, mix(0.2, 0.34, near)) : this.theme.linkDim, width: 1 };
  }

  private drawLinks(): void {
    const { ctx } = this;
    const { k, x, y } = this.transform;
    const batches = new Map<string, { color: string; width: number; alpha: number; lines: number[] }>();
    for (const l of this.links) {
      const style = this.linkStyle(l);
      if (!style) continue;
      const x1 = l.source.px * k + x;
      const y1 = l.source.py * k + y;
      const x2 = l.target.px * k + x;
      const y2 = l.target.py * k + y;
      if (Math.max(x1, x2) < 0 || Math.min(x1, x2) > this.width || Math.max(y1, y2) < 0 || Math.min(y1, y2) > this.height) continue;
      const alpha = Math.round(Math.min(l.source.fade, l.target.fade) * 10) / 10;
      if (!alpha) continue;
      const width = Math.round(style.width * 4) / 4;
      const key = `${style.color}|${width}|${alpha}`;
      let batch = batches.get(key);
      if (!batch) batches.set(key, (batch = { color: style.color, width, alpha, lines: [] }));
      batch.lines.push(x1, y1, x2, y2);
    }
    for (const { color, width, alpha, lines } of [...batches.values()].sort((a, b) => a.width - b.width)) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.globalAlpha = alpha;
      ctx.beginPath();
      for (let i = 0; i < lines.length; i += 4) {
        ctx.moveTo(lines[i], lines[i + 1]);
        ctx.lineTo(lines[i + 2], lines[i + 3]);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  private drawNode(n: MapNode): void {
    const { ctx } = this;
    const { k, x, y } = this.transform;
    const { selectedId, visible } = this.view;
    if (n.fade <= 0) return;
    // Coming onto the map, an avatar grows into its place.
    const r = this.screenRadius(n) * (this.hidden.size ? 0.4 + 0.6 * n.fade : 1);
    const cx = n.px * k + x;
    const cy = n.py * k + y;
    if (cx + r < 0 || cx - r > this.width || cy + r < 0 || cy - r > this.height) return;
    const active = n.id === selectedId || n.id === (this.hoverId ?? this.externalNodeId);
    const color = visible.has(n.id) || active ? n.color : this.theme.ghostNode;
    ctx.globalAlpha = n.fade;
    const circle = (radius: number) => {
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    };
    if (n.face < 1) {
      circle(r);
      ctx.fillStyle = color;
      ctx.fill();
    }
    const badge = n.face > 0 && !active && !this.ego.has(n.id) && this.view.hqRendering && n.avatar ? this.badge(n.avatar, color) : null;
    if (badge) {
      ctx.globalAlpha = n.fade * n.face;
      ctx.drawImage(badge, cx - r - 0.75, cy - r - 0.75, r * 2 + 1.5, r * 2 + 1.5);
    } else if (n.face > 0) {
      const sprite = this.view.hqRendering && n.avatar ? this.sprite(n.avatar) : null;
      ctx.globalAlpha = n.fade * n.face;
      circle(r);
      // Many logos are black on transparent, so avatars sit on white in both themes.
      ctx.fillStyle = sprite ? '#ffffff' : this.theme.canvas;
      ctx.fill();
      if (sprite) ctx.drawImage(sprite, cx - r + 1, cy - r + 1, r * 2 - 2, r * 2 - 2);
      else {
        ctx.fillStyle = hexAlpha(color, this.isDark ? 0.3 : 0.16);
        ctx.fill();
      }
      // The initial stands in for a missing avatar, not for one still loading, where it would flash.
      if (!sprite && !(n.avatar && this.view.hqRendering && this.images.get(n.avatar) !== 'error')) {
        ctx.fillStyle = readableInk(n.color, this.isDark);
        ctx.font = `600 ${Math.round(r * 0.9)}px ${FONT}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(n.name.replace(/^[^\p{L}\p{N}]+/u, '').charAt(0).toUpperCase(), cx, cy + r * 0.05);
      }
      circle(r);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    if (active) {
      ctx.globalAlpha = 1;
      circle(r + 3.5);
      ctx.strokeStyle = n.id === selectedId ? this.theme.selected : this.theme.labelText;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  /* ---- avatars ---------------------------------------------------------- */

  /** Avatars load when a node first shows its face, a few at a time. */
  private sprite(url: string): HTMLCanvasElement | null {
    const ready = this.sprites.get(url);
    if (ready) return ready;
    const img = this.images.get(url);
    if (img === undefined) {
      this.images.set(url, 'loading');
      this.imageQueue.push(url);
      this.pumpImages();
    }
    if (!(img instanceof HTMLImageElement)) return null;
    if (this.spriteBudget <= 0) {
      this.requestDraw();
      return null;
    }
    this.spriteBudget -= 1;
    const size = Math.max(1, Math.min(img.naturalWidth || AVATAR_SPRITE, AVATAR_SPRITE));
    const sprite = document.createElement('canvas');
    sprite.width = sprite.height = size;
    const g = sprite.getContext('2d');
    if (!g) return null;
    g.beginPath();
    g.arc(size / 2, size / 2, size / 2, 0, Math.PI * 2);
    g.clip();
    g.drawImage(img, 0, 0, size, size);
    this.sprites.set(url, sprite);
    return sprite;
  }

  /** Avatar, white backing, and topic ring as one image: with every avatar on screen, three draws each would cost frames. */
  private badge(url: string, color: string): HTMLCanvasElement | null {
    const key = `${url}|${color}`;
    const ready = this.badges.get(key);
    if (ready) return ready;
    const sprite = this.sprite(url);
    if (!sprite) return null;
    const badge = document.createElement('canvas');
    badge.width = badge.height = BADGE;
    const g = badge.getContext('2d');
    if (!g) return null;
    const ring = BADGE * 0.055;
    g.beginPath();
    g.arc(BADGE / 2, BADGE / 2, (BADGE - ring) / 2, 0, Math.PI * 2);
    g.fillStyle = '#ffffff';
    g.fill();
    g.drawImage(sprite, ring, ring, BADGE - ring * 2, BADGE - ring * 2);
    g.strokeStyle = color;
    g.lineWidth = ring;
    g.stroke();
    this.badges.set(key, badge);
    return badge;
  }

  private pumpImages(): void {
    while (!this.destroyed && this.imageInFlight < 12 && this.imageQueue.length) {
      const url = this.imageQueue.shift()!;
      this.imageInFlight += 1;
      const img = new Image();
      img.crossOrigin = 'anonymous';
      const done = (ok: boolean) => {
        this.imageInFlight -= 1;
        this.images.set(url, ok ? img : 'error');
        if (ok) this.requestDraw();
        this.pumpImages();
      };
      img.src = url;
      // Decoded off the main thread, so the first draw does not stall a frame.
      img.decode().then(() => done(true), () => done(false));
    }
  }

  /** Use another map's avatars instead of loading them again. */
  borrowAvatars(from: GraphCanvas): void {
    this.images = new Map(from.images);
    this.sprites = new Map(from.sprites);
    this.badges = new Map(from.badges);
    this.requestDraw();
  }

  /** Resolves once the avatars are in and nothing moves, or after `limit` ms. */
  async settled(limit = 5000): Promise<void> {
    const until = performance.now() + limit;
    do await new Promise((resolve) => window.setTimeout(resolve, 60));
    while ((this.frame || this.imageInFlight || this.imageQueue.length) && performance.now() < until);
  }

  /** The current view as a PNG on the page's background. */
  async exportPng(): Promise<Blob | null> {
    if (!this.canvas.width || !this.canvas.height) return null;
    const out = document.createElement('canvas');
    out.width = this.canvas.width;
    out.height = this.canvas.height;
    const g = out.getContext('2d');
    if (!g) return null;
    g.fillStyle = this.theme.canvas;
    g.fillRect(0, 0, out.width, out.height);
    try {
      g.drawImage(this.canvas, 0, 0);
      return await new Promise((resolve) => out.toBlob(resolve, 'image/png'));
    } catch {
      return null;
    }
  }
}
