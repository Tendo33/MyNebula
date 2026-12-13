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

import { LAYOUT_PHYSICS } from '../../../shared/graph-contract';
import { avatarUrl } from '../html';
import type { ClusterEdge, ClusterInfo, GraphEdge, GraphNode } from '../types';
import { pathEdgeKey } from './path';
import { SpatialGrid } from './spatial';
import {
  COLORS,
  LINK_WIDTH,
  UNFOCUSED_NODE_ALPHA,
  buildOverviewLinks,
  canvasTheme,
  classifyLink,
  convexHull,
  focusClusterId,
  hexAlpha,
  nodeColor,
  nodeDimmed,
  nodeRadius,
  showClusterHue,
  showLabel,
  type CanvasTheme,
  type FocusContext,
  type LinkContext,
} from './style';

const sameIds = (a: ReadonlySet<number>, b: ReadonlySet<number>): boolean => a.size === b.size && [...a].every((id) => b.has(id));
const FONT = "'Geist', system-ui, -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif";
const FIT_PADDING = 80;
const FOCUS_ZOOM = 1.6;
const MIN_ZOOM = 0.05;
const MAX_ZOOM = 12;
const AVATAR_PRELOAD_MS = 350;
const FOLLOW_MS = 4200;
const DRIFT_PX = 2;
const IDLE_FRAME_MS = 33;
const AVATAR_SPRITE = 80;

/** Exponential damping factor independent of monitor refresh rate (60Hz / 120Hz ProMotion). */
const damp = (lambda: number, dt: number) => 1 - Math.exp(-lambda * Math.min(dt, 0.05));
/** Apple-style snappy easeOutQuart for interruptible camera transitions. */
const easeOutQuart = (t: number) => 1 - (1 - t) ** 4;
const hash01 = (n: number, salt: number) => {
  const x = Math.sin(n * 12.9898 + salt * 78.233) * 43758.5453;
  return x - Math.floor(x);
};

interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}
const overlaps = (a: Box, b: Box) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;

export interface SimNode extends SimulationNodeDatum {
  id: number;
  name: string;
  cluster_id: number | null;
  color: string;
  radius: number;
  avatar: string | null;
  phase: number;
  freq: number;
  fade: number;
  scalePop: number;
  drawX?: number;
  drawY?: number;
}

interface SimLink extends SimulationLinkDatum<SimNode> {
  source: SimNode;
  target: SimNode;
  sourceId: number;
  targetId: number;
  weight: number;
  stroke?: { color: string; width: number };
}

export interface GraphView {
  visible: ReadonlySet<number>;
  selectedId: number | null;
  neighbors: ReadonlySet<number>;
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

const clusterCohesion = (strength: number) => {
  let nodes: SimNode[] = [];
  const force = (alpha: number) => {
    const sums = new Map<number, { x: number; y: number; n: number }>();
    for (const node of nodes) {
      if (node.cluster_id == null) continue;
      const s = sums.get(node.cluster_id) ?? { x: 0, y: 0, n: 0 };
      s.x += node.x!;
      s.y += node.y!;
      s.n += 1;
      sums.set(node.cluster_id, s);
    }
    const k = alpha * strength;
    for (const node of nodes) {
      const s = node.cluster_id == null ? undefined : sums.get(node.cluster_id);
      if (!s) continue;
      node.vx! += (s.x / s.n - node.x!) * k;
      node.vy! += (s.y / s.n - node.y!) * k;
    }
  };
  force.initialize = (next: SimNode[]) => (nodes = next);
  return force;
};

export class GraphCanvas {
  readonly canvas = document.createElement('canvas');
  private ctx = this.canvas.getContext('2d')!;
  private nodes: SimNode[] = [];
  private nodeById = new Map<number, SimNode>();
  private links: SimLink[] = [];
  private overview = new Set<SimLink>();
  private clusterHighways: { a: number; b: number; weight: number; count: number }[] = [];
  private filteredHighways: { visible: ReadonlySet<number>; items: { a: number; b: number; weight: number; count: number }[] } | null = null;
  private clusterOf = new Map<number, number | null>();
  private clusters = new Map<number, ClusterInfo>();
  private sim: Simulation<SimNode, SimLink> | null = null;
  private view: GraphView = { visible: new Set(), selectedId: null, neighbors: new Set(), showTrajectories: true, hqRendering: true, showClusterLabels: true };
  private hoverId: number | null = null;
  private externalNodeId: number | null = null;
  private hoverClusterId: number | null = null;
  private externalClusterId: number | null = null;
  private lastZoomPct = -1;
  private clusterPillBoxes: (Box & { id: number })[] = [];
  private linkStylesReady = false;
  private paintedLinks: SimLink[] = [];
  private hullCache: { id: number; name: string; color: string; hull: { x: number; y: number }[]; cx: number; cy: number; count: number }[] | null = null;
  private spatial = new SpatialGrid<SimNode>(80);
  private spatialSeq = -1;
  private spatialSettledBuilt = false;
  private drawSeq = 0;
  private textWidths = new Map<string, number>();
  private settled = false;
  private coasting = false;
  private coastT0 = 0;
  private paused = 0;
  private hiddenAt = 0;
  private paintNow = false;
  private nodesAnimating = false;
  private sprites = new Map<string, HTMLCanvasElement>();
  private transform: Transform = { k: 1, x: 0, y: 0 };
  private animation: { from: Transform; to: Transform; start: number; duration: number } | null = null;
  private width = 0;
  private height = 0;
  private rightInset = 0;
  private left = 0;
  private viewportWidth = 0;
  private dpr = 1;
  private frame = 0;
  private lastDraw = 0;
  private startTimer = 0;
  private followUntil = 0;
  private bursting = false;
  private pendingFocus: { id: number; duration: number } | null = null;
  private pendingFitNodes: { ids: number[]; duration: number } | null = null;
  private userInteracted = false;
  private images = new Map<string, HTMLImageElement | 'loading' | 'error'>();
  private imageQueue: string[] = [];
  private imageInFlight = 0;
  private imageDrawTimer = 0;
  private destroyed = false;
  private pointers = new Map<number, { x: number; y: number }>();
  private gesture:
    | { kind: 'pan'; startX: number; startY: number; origin: Transform; moved: boolean }
    | { kind: 'drag'; node: SimNode; moved: boolean }
    | { kind: 'pinch'; distance: number; origin: Transform; center: { x: number; y: number } }
    | null = null;
  private resizeObserver: ResizeObserver;
  private themeObserver: MutationObserver;
  private motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  private dprQuery: MediaQueryList | null = null;
  private reduceMotion = this.motionQuery.matches;
  private isDark = false;
  private theme: CanvasTheme = canvasTheme(false);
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
      this.linkStylesReady = false;
      this.requestDraw();
    });
    this.themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    this.motionQuery.addEventListener('change', this.onMotionChange);
    this.watchDpr();
    this.resize();
    this.canvas.addEventListener('pointerdown', this.onPointerDown);
    this.canvas.addEventListener('pointermove', this.onPointerMove);
    this.canvas.addEventListener('pointerup', this.onPointerUp);
    this.canvas.addEventListener('pointercancel', this.onPointerUp);
    this.canvas.addEventListener('pointerleave', this.onPointerLeave);
    this.canvas.addEventListener('dblclick', this.onDoubleClick);
    this.canvas.addEventListener('wheel', this.onWheel, { passive: false });
    document.addEventListener('visibilitychange', this.onVisibility);
  }

  destroy(): void {
    this.destroyed = true;
    this.coasting = false;
    this.sim?.stop();
    window.clearTimeout(this.startTimer);
    window.clearTimeout(this.imageDrawTimer);
    this.imageDrawTimer = 0;
    this.imageQueue = [];
    this.spatial.clear();
    this.spatialSeq = -1;
    this.textWidths.clear();
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.resizeObserver.disconnect();
    this.themeObserver.disconnect();
    this.motionQuery.removeEventListener('change', this.onMotionChange);
    this.dprQuery?.removeEventListener('change', this.onDprChange);
    this.dprQuery = null;
    document.removeEventListener('visibilitychange', this.onVisibility);
    this.canvas.remove();
  }

  private watchDpr(): void {
    this.dprQuery?.removeEventListener('change', this.onDprChange);
    this.dprQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
    this.dprQuery.addEventListener('change', this.onDprChange);
  }

  private onDprChange = () => {
    if (this.destroyed) return;
    this.watchDpr();
    if ((window.devicePixelRatio || 1) !== this.dpr) this.resize();
  };

  private onMotionChange = (e: MediaQueryListEvent) => {
    this.reduceMotion = e.matches;
    if (this.reduceMotion) {
      window.clearTimeout(this.startTimer);
      this.startTimer = 0;
      this.coasting = false;
      this.animation = null;
      this.followUntil = 0;
      this.bursting = false;
      if (!this.settled && this.sim) {
        this.sim.stop();
        for (let i = 0; i < 300; i += 1) this.sim.tick();
        this.settled = true;
        this.hullCache = null;
      }
      if (this.pendingFitNodes) {
        const { ids } = this.pendingFitNodes;
        this.pendingFitNodes = null;
        this.fitNodes(ids, 0);
      } else if (this.pendingFocus) {
        const { id } = this.pendingFocus;
        this.pendingFocus = null;
        this.focusNode(id, 0);
      } else if (!this.userInteracted) {
        this.fitTo(0, MAX_ZOOM, true);
      }
      this.requestDraw();
    } else if (this.settled && this.nodes.length && !document.hidden) {
      this.coastT0 = this.motionTime();
      this.coasting = true;
      this.requestDraw();
    }
  };

  setData(nodes: GraphNode[], edges: GraphEdge[], clusters: ClusterInfo[], clusterEdges?: readonly ClusterEdge[]): void {
    this.sim?.stop();
    this.settled = this.coasting = this.nodesAnimating = false;
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    window.clearTimeout(this.startTimer);
    window.clearTimeout(this.imageDrawTimer);
    this.imageDrawTimer = 0;
    this.imageQueue = [];
    this.spatial.clear();
    this.spatialSeq = -1;
    this.spatialSettledBuilt = false;
    this.filteredHighways = null;
    this.clusters = new Map(clusters.map((c) => [c.id, c]));
    const colorOf = new Map(clusters.map((c) => [c.id, c.color]));
    const wedge = new Map(clusters.map((c, i) => [c.id, (i / Math.max(clusters.length, 1)) * Math.PI * 2]));

    let precomputedCount = 0;
    for (const n of nodes) {
      if (typeof n.x === 'number' && Number.isFinite(n.x) && typeof n.y === 'number' && Number.isFinite(n.y)) {
        precomputedCount += 1;
      }
    }
    const hasPrecomputedLayout = nodes.length > 0 && precomputedCount >= nodes.length * 0.8;

    this.nodes = nodes.map((n) => {
      const hasXY = typeof n.x === 'number' && Number.isFinite(n.x) && typeof n.y === 'number' && Number.isFinite(n.y);
      const base = n.cluster_id != null ? wedge.get(n.cluster_id) : undefined;
      const angle = (base ?? hash01(n.id, 1) * Math.PI * 2) + (hash01(n.id, 2) - 0.5) * 0.9;
      const r = 4 + hash01(n.id, 3) * 26;
      return {
        id: n.id,
        name: n.name,
        cluster_id: n.cluster_id,
        color: (n.cluster_id != null && colorOf.get(n.cluster_id)) || COLORS.NODE_DEFAULT,
        radius: nodeRadius(n.stargazers_count),
        avatar: avatarUrl(n.owner_avatar_url),
        x: hasXY ? n.x! : Math.cos(angle) * r,
        y: hasXY ? n.y! : Math.sin(angle) * r,
        phase: hash01(n.id, 4) * Math.PI * 2,
        freq: 0.35 + hash01(n.id, 5) * 0.35,
        fade: 1,
        scalePop: 1,
      };
    });
    this.nodeById = new Map(this.nodes.map((n) => [n.id, n]));
    this.clusterOf = new Map(this.nodes.map((n) => [n.id, n.cluster_id]));
    this.links = edges
      .filter(([s, t]) => this.nodeById.has(s) && this.nodeById.has(t))
      .map(([s, t, weight]) => ({ source: this.nodeById.get(s)!, target: this.nodeById.get(t)!, sourceId: s, targetId: t, weight }));
    this.overview = buildOverviewLinks(this.links);
    if (clusterEdges && clusterEdges.length > 0) {
      this.clusterHighways = clusterEdges.map(([a, b, weight, count]) => ({ a, b, weight, count }));
    } else {
      const hwMap = new Map<string, { a: number; b: number; weight: number; count: number }>();
      for (const l of this.links) {
        const ca = l.source.cluster_id;
        const cb = l.target.cluster_id;
        if (ca == null || cb == null || ca === cb) continue;
        const lo = Math.min(ca, cb);
        const hi = Math.max(ca, cb);
        const k = `${lo}:${hi}`;
        const prev = hwMap.get(k);
        if (prev) {
          prev.weight += l.weight;
          prev.count += 1;
        } else hwMap.set(k, { a: lo, b: hi, weight: l.weight, count: 1 });
      }
      this.clusterHighways = [...hwMap.values()].sort((x, y) => y.weight - x.weight).slice(0, 36);
    }
    this.linkStylesReady = false;
    this.hullCache = null;
    this.userInteracted = false;
    this.pendingFocus = null;
    this.pendingFitNodes = null;
    this.bursting = !hasPrecomputedLayout && !this.reduceMotion && this.nodes.length > 0;
    this.transform = { k: 1, x: this.width / 2, y: this.height / 2 };

    if (hasPrecomputedLayout) {
      // Genuine 0ms cold-start: defer d3-force creation until the user actually drags a node.
      this.sim = null;
      this.settled = true;
      this.coastT0 = this.motionTime();
      this.coasting = !this.reduceMotion && this.nodes.length > 0 && !document.hidden;
      this.preloadAvatars();
      this.fitTo(0, MAX_ZOOM, true);
      this.requestDraw();
      return;
    }

    this.sim = this.createSimulation();
    if (this.reduceMotion || !this.nodes.length) {
      this.sim.stop();
      for (let i = 0; i < 300; i += 1) this.sim.tick();
      this.settled = true;
      this.fitTo(0);
      this.requestDraw();
      return;
    }
    this.sim.stop();
    this.preloadAvatars();
    this.fitTo(0, 0.6);
    this.requestDraw();
    this.startTimer = window.setTimeout(() => {
      this.followUntil = performance.now() + FOLLOW_MS;
      this.sim?.alpha(1).restart();
    }, AVATAR_PRELOAD_MS);
  }

  private finishBurst(): void {
    this.bursting = false;
    this.followUntil = 0;
    if (this.pendingFitNodes) {
      const { ids, duration } = this.pendingFitNodes;
      this.pendingFitNodes = null;
      this.fitNodes(ids, duration || 380);
    } else if (this.pendingFocus) {
      const { id, duration } = this.pendingFocus;
      this.pendingFocus = null;
      this.focusNode(id, duration || 380);
    } else {
      this.fitTo(this.reduceMotion ? 0 : 380, MAX_ZOOM, true);
    }
  }

  private ensureSimulation(): Simulation<SimNode, SimLink> {
    if (!this.sim) {
      this.sim = this.createSimulation();
      this.sim.stop();
    }
    return this.sim;
  }

  private createSimulation(): Simulation<SimNode, SimLink> {
    const degree = new Map<number, number>();
    for (const l of this.links) {
      degree.set(l.sourceId, (degree.get(l.sourceId) ?? 0) + 1);
      degree.set(l.targetId, (degree.get(l.targetId) ?? 0) + 1);
    }
    const sim = forceSimulation<SimNode, SimLink>(this.nodes)
      .alphaDecay(LAYOUT_PHYSICS.alphaDecay)
      .alphaTarget(0)
      .velocityDecay(LAYOUT_PHYSICS.velocityDecay)
      .force(
        'link',
        forceLink<SimNode, SimLink>(this.links)
          .distance(
            (l) =>
              LAYOUT_PHYSICS.linkDistanceBase +
              (1 - l.weight) * LAYOUT_PHYSICS.linkDistanceSpan +
              (l.source.radius + l.target.radius) * LAYOUT_PHYSICS.linkRadiusScale,
          )
          .strength(
            (l) =>
              (LAYOUT_PHYSICS.linkStrengthBase + l.weight * LAYOUT_PHYSICS.linkStrengthSpan) /
              Math.min(degree.get(l.sourceId) ?? 1, degree.get(l.targetId) ?? 1),
          ),
      )
      .force(
        'charge',
        forceManyBody<SimNode>()
          .strength((n) => LAYOUT_PHYSICS.chargeBase + n.radius * LAYOUT_PHYSICS.chargeRadiusFactor)
          .distanceMax(LAYOUT_PHYSICS.chargeMaxDistance),
      )
      .force(
        'collide',
        forceCollide<SimNode>((n) => n.radius + LAYOUT_PHYSICS.collidePadding)
          .strength(LAYOUT_PHYSICS.collideStrength)
          .iterations(LAYOUT_PHYSICS.collideIterations),
      )
      .force('cluster', clusterCohesion(LAYOUT_PHYSICS.clusterCohesion))
      .force('x', forceX<SimNode>(0).strength(LAYOUT_PHYSICS.centerStrength))
      .force('y', forceY<SimNode>(0).strength(LAYOUT_PHYSICS.centerStrength));
    sim.on('tick', () => {
      if (sim.alpha() > 0.05 || performance.now() - this.lastDraw >= IDLE_FRAME_MS) this.requestDraw();
    });
    sim.on('end', () => {
      for (const n of this.nodes) n.vx = n.vy = 0;
      this.settled = true;
      this.hullCache = null;
      this.coastT0 = this.motionTime();
      this.coasting = !this.reduceMotion && this.nodes.length > 0 && !document.hidden;
      if (!this.userInteracted) this.finishBurst();
      if (this.coasting) this.requestDraw();
    });
    return sim;
  }

  setView(view: GraphView): void {
    const emptyIds = new Set<number>();
    const paint =
      view.selectedId !== this.view.selectedId ||
      view.showTrajectories !== this.view.showTrajectories ||
      view.showClusterLabels !== this.view.showClusterLabels ||
      !sameIds(view.visible, this.view.visible) ||
      !sameIds(view.neighbors, this.view.neighbors) ||
      !sameIds(view.pathNodes ?? emptyIds, this.view.pathNodes ?? emptyIds);
    const hqChanged = view.hqRendering !== this.view.hqRendering;
    if (!paint && !hqChanged) return;
    this.view = view;
    if (paint) {
      this.linkStylesReady = false;
      this.hullCache = null;
    }
    if (hqChanged && view.hqRendering) this.preloadAvatars();
    this.requestDraw();
  }

  setExternalClusterHover(clusterId: number | null): void {
    if (clusterId === this.externalClusterId) return;
    this.externalClusterId = clusterId;
    this.linkStylesReady = false;
    this.requestDraw();
  }

  setExternalNodeHover(nodeId: number | null): void {
    if (nodeId === this.externalNodeId) return;
    this.externalNodeId = nodeId;
    this.linkStylesReady = false;
    this.requestDraw();
  }

  setRightInset(px: number): void {
    this.rightInset = Math.max(0, px);
  }

  private stageCenterX(): number {
    return Math.max(120, this.width - this.rightInset) / 2;
  }

  focusNode(id: number, duration = 380, { deferDuringBurst = false } = {}): void {
    if (deferDuringBurst && this.bursting && !this.userInteracted) {
      this.pendingFocus = { id, duration };
      return;
    }
    const node = this.nodeById.get(id);
    this.measure();
    if (!node || !this.width) return;
    this.followUntil = 0;
    this.bursting = false;
    this.pendingFocus = null;
    const p = this.place(node);
    this.animateTo({ k: FOCUS_ZOOM, x: this.stageCenterX() - p.x * FOCUS_ZOOM, y: this.height / 2 - p.y * FOCUS_ZOOM }, this.reduceMotion ? 0 : duration);
  }

  private fitNodesTransform(targets: SimNode[], onlyVisible = false): Transform | null {
    if (!targets.length || !this.width || !this.height) return null;
    const usableW = Math.max(120, this.width - this.rightInset);
    const pad = Math.max(24, Math.min(FIT_PADDING, Math.min(usableW, this.height) * 0.09));
    let [minX, maxX, minY, maxY] = [Infinity, -Infinity, Infinity, -Infinity];
    for (const n of targets) {
      const p = this.place(n);
      minX = Math.min(minX, p.x - n.radius);
      maxX = Math.max(maxX, p.x + n.radius);
      minY = Math.min(minY, p.y - n.radius);
      maxY = Math.max(maxY, p.y + n.radius);
    }
    const maxScale = onlyVisible && targets.length <= 4 ? Math.min(MAX_ZOOM, FOCUS_ZOOM) : MAX_ZOOM;
    const k = Math.min(maxScale, Math.max(MIN_ZOOM, Math.min((usableW - pad * 2) / Math.max(maxX - minX, 1), (this.height - pad * 2) / Math.max(maxY - minY, 1))));
    return { k, x: this.stageCenterX() - ((minX + maxX) / 2) * k, y: this.height / 2 - ((minY + maxY) / 2) * k };
  }

  private fitTransform(onlyVisible = false): Transform | null {
    if (!this.nodes.length || !this.width || !this.height) return null;
    const subset = onlyVisible && this.view.visible.size > 0 && this.view.visible.size < this.nodes.length ? this.nodes.filter((n) => this.view.visible.has(n.id)) : this.nodes;
    return this.fitNodesTransform(subset.length ? subset : this.nodes, onlyVisible);
  }

  fitNodes(ids: readonly number[], duration = 380, { deferDuringBurst = false } = {}): void {
    if (deferDuringBurst && this.bursting && !this.userInteracted) {
      this.pendingFitNodes = { ids: [...ids], duration };
      return;
    }
    this.measure();
    const targets = ids.map((id) => this.nodeById.get(id)).filter((n): n is SimNode => Boolean(n));
    const target = this.fitNodesTransform(targets, true);
    if (!target) return;
    this.takeOverViewport();
    this.animateTo(target, this.reduceMotion ? 0 : duration);
  }

  /** Export the current canvas view as a theme-backed PNG image blob. */
  async exportPng(): Promise<Blob | null> {
    if (!this.canvas.width || !this.canvas.height) return null;
    const out = document.createElement('canvas');
    out.width = this.canvas.width;
    out.height = this.canvas.height;
    const g = out.getContext('2d');
    if (!g) return null;
    g.fillStyle = this.isDark ? '#0a0a0a' : '#fafafa';
    g.fillRect(0, 0, out.width, out.height);
    const step = Math.max(12, Math.round(24 * this.dpr));
    g.fillStyle = this.isDark ? 'rgba(237, 237, 237, 0.075)' : 'rgba(23, 23, 23, 0.065)';
    const dotSize = Math.max(1, Math.round(this.dpr));
    for (let y = 0; y < out.height; y += step) {
      for (let x = 0; x < out.width; x += step) g.fillRect(x, y, dotSize, dotSize);
    }
    try {
      g.drawImage(this.canvas, 0, 0);
      return await new Promise<Blob | null>((resolve) => out.toBlob((blob) => resolve(blob), 'image/png'));
    } catch {
      return null;
    }
  }

  private fitTo(duration: number, maxZoom = MAX_ZOOM, onlyVisible = false): void {
    const target = this.fitTransform(onlyVisible);
    if (!target) return;
    if (target.k > maxZoom) {
      const ratio = maxZoom / target.k;
      const cx = this.stageCenterX();
      target.x = cx - (cx - target.x) * ratio;
      target.y = this.height / 2 - (this.height / 2 - target.y) * ratio;
      target.k = maxZoom;
    }
    this.animateTo(target, duration);
  }

  fitVisible(duration = 320): void {
    if (this.bursting) return;
    this.measure();
    if (this.width && this.height) this.fitTo(this.reduceMotion ? 0 : duration, MAX_ZOOM, true);
  }

  private zoomAt(cx: number, cy: number, factor: number, duration: number, origin = this.transform): void {
    const k = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, origin.k * factor));
    const ratio = k / origin.k;
    this.animateTo({ k, x: cx - (cx - origin.x) * ratio, y: cy - (cy - origin.y) * ratio }, this.reduceMotion ? 0 : duration);
  }

  zoomBy(factor: number): void {
    this.measure();
    if (!this.width || !this.height) return;
    this.takeOverViewport();
    this.zoomAt(this.stageCenterX(), this.height / 2, factor, 180);
  }

  resetView(): void {
    this.measure();
    if (!this.width || !this.height) return;
    this.takeOverViewport();
    this.fitTo(this.reduceMotion ? 0 : 280, MAX_ZOOM, true);
  }

  private animateTo(to: Transform, duration: number): void {
    if (duration <= 0) {
      this.animation = null;
      this.transform = to;
      this.requestDraw();
      return;
    }
    this.animation = { from: { ...this.transform }, to, start: performance.now(), duration };
    this.requestDraw();
  }

  private measure(): void {
    const rect = this.host.getBoundingClientRect();
    this.width = rect.width;
    this.height = rect.height;
  }

  private resize(): void {
    const prev = { width: this.width, height: this.height, left: this.left, viewportWidth: this.viewportWidth };
    this.measure();
    this.left = this.host.getBoundingClientRect().left;
    this.viewportWidth = window.innerWidth;
    this.dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.max(1, Math.round(this.width * this.dpr));
    this.canvas.height = Math.max(1, Math.round(this.height * this.dpr));
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    const dx = (this.width - prev.width) / 2;
    const dy = (this.height - prev.height) / 2;
    const centred = { ...this.transform, x: this.transform.x + dx, y: this.transform.y + dy };
    if (this.animation && prev.width) {
      this.animation.from.x += dx;
      this.animation.from.y += dy;
      this.animation.to.x += dx;
      this.animation.to.y += dy;
      this.transform = centred;
      this.requestDraw();
    } else if (prev.width && prev.viewportWidth === this.viewportWidth) {
      this.transform = { ...this.transform, x: this.transform.x + prev.left - this.left };
      this.animateTo(centred, this.reduceMotion ? 0 : 240);
    } else {
      this.transform = centred;
      this.requestDraw();
    }
  }

  private onVisibility = () => {
    if (!this.sim || this.reduceMotion) return;
    if (document.hidden) {
      this.hiddenAt = performance.now() / 1000;
      this.sim.stop();
      this.coasting = false;
      cancelAnimationFrame(this.frame);
      this.frame = 0;
      return;
    }
    if (this.hiddenAt) {
      this.paused += performance.now() / 1000 - this.hiddenAt;
      this.hiddenAt = 0;
    }
    if (this.settled) {
      this.coasting = this.nodes.length > 0;
      this.requestDraw();
    } else this.sim.restart();
  };

  private preloadAvatars(): void {
    if (!this.view.hqRendering) return;
    // Load prominent (larger/higher-star) nodes first with bounded concurrency so large graphs never saturate network queues.
    const ranked = [...this.nodes].sort((a, b) => b.radius - a.radius);
    for (const n of ranked) if (n.avatar) this.enqueueImage(n.avatar);
    this.pumpImageQueue();
  }

  private enqueueImage(url: string): void {
    if (this.images.has(url)) return;
    this.images.set(url, 'loading');
    this.imageQueue.push(url);
  }

  private scheduleAvatarRedraw(): void {
    if (this.destroyed || this.imageDrawTimer) return;
    this.imageDrawTimer = window.setTimeout(() => {
      this.imageDrawTimer = 0;
      if (!this.destroyed) this.requestDraw();
    }, 50);
  }

  private pumpImageQueue(): void {
    if (this.destroyed) return;
    const MAX_CONCURRENT = 12;
    while (this.imageInFlight < MAX_CONCURRENT && this.imageQueue.length) {
      const url = this.imageQueue.shift()!;
      this.imageInFlight += 1;
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.decoding = 'async';
      const done = (ok: boolean) => {
        this.imageInFlight = Math.max(0, this.imageInFlight - 1);
        if (this.destroyed) return;
        this.images.set(url, ok ? img : 'error');
        if (ok) this.scheduleAvatarRedraw();
        this.pumpImageQueue();
      };
      img.onload = () => done(true);
      img.onerror = () => done(false);
      img.src = url;
    }
  }

  private image(url: string): HTMLImageElement | null {
    const cached = this.images.get(url);
    if (cached instanceof HTMLImageElement) return cached;
    if (cached) return null;
    this.enqueueImage(url);
    this.pumpImageQueue();
    return null;
  }

  private avatarSprite(url: string): HTMLCanvasElement | null {
    const cached = this.sprites.get(url);
    if (cached) return cached;
    const img = this.image(url);
    if (!img) return null;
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

  private worldView(): Box {
    const { k, x, y } = this.transform;
    return { x0: -x / k, y0: -y / k, x1: (this.width - x) / k, y1: (this.height - y) / k };
  }

  private onScreen(x: number, y: number, pad: number, v: Box): boolean {
    return this.width <= 0 || this.height <= 0 || (x + pad >= v.x0 && x - pad <= v.x1 && y + pad >= v.y0 && y - pad <= v.y1);
  }

  private toWorld(clientX: number, clientY: number) {
    const rect = this.canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    return { sx, sy, x: (sx - this.transform.x) / this.transform.k, y: (sy - this.transform.y) / this.transform.k };
  }

  private hitTest(x: number, y: number): SimNode | null {
    const pad = Math.min(14, Math.max(3, 6 / Math.max(this.transform.k, 0.05)));
    if (this.nodes.length >= 64) {
      const staticReady = this.settled && !this.coasting && this.spatialSettledBuilt;
      if (!staticReady && this.spatialSeq !== this.drawSeq) {
        this.spatial.rebuild(this.nodes, (n) => (this.settled && !this.coasting ? { x: n.x ?? 0, y: n.y ?? 0 } : this.place(n)));
        this.spatialSeq = this.drawSeq;
        this.spatialSettledBuilt = this.settled && !this.coasting;
      }
      return this.spatial.findNearest(
        x,
        y,
        pad,
        (n) => this.view.visible.has(n.id) || n.id === this.view.selectedId || Boolean(this.view.pathNodes?.has(n.id)),
      );
    }
    let best: SimNode | null = null;
    let bestDistSq = Infinity;
    for (let i = this.nodes.length - 1; i >= 0; i -= 1) {
      const n = this.nodes[i];
      if (!this.view.visible.has(n.id) && n.id !== this.view.selectedId && !this.view.pathNodes?.has(n.id)) continue;
      const r = n.radius + pad;
      const p = this.place(n);
      const d2 = (p.x - x) ** 2 + (p.y - y) ** 2;
      if (d2 <= r * r && d2 < bestDistSq) {
        best = n;
        bestDistSq = d2;
      }
    }
    return best;
  }

  private hitTestClusterPill(x: number, y: number): number | null {
    for (let i = this.clusterPillBoxes.length - 1; i >= 0; i -= 1) {
      const b = this.clusterPillBoxes[i];
      if (x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1) return b.id;
    }
    return null;
  }

  private takeOverViewport(): void {
    this.userInteracted = true;
    this.bursting = false;
    this.pendingFocus = null;
    this.pendingFitNodes = null;
    this.followUntil = 0;
    this.animation = null;
  }

  private onPointerDown = (e: PointerEvent) => {
    this.canvas.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.takeOverViewport();
    if (this.pointers.size === 2) {
      const [a, b] = [...this.pointers.values()];
      const rect = this.canvas.getBoundingClientRect();
      this.gesture = { kind: 'pinch', distance: Math.hypot(a.x - b.x, a.y - b.y), origin: { ...this.transform }, center: { x: (a.x + b.x) / 2 - rect.left, y: (a.y + b.y) / 2 - rect.top } };
      return;
    }
    const { sx, sy, x, y } = this.toWorld(e.clientX, e.clientY);
    const node = this.hitTest(x, y);
    this.gesture = node ? { kind: 'drag', node, moved: false } : { kind: 'pan', startX: sx, startY: sy, origin: { ...this.transform }, moved: false };
    this.canvas.style.cursor = 'grabbing';
  };

  private onPointerMove = (e: PointerEvent) => {
    if (this.pointers.has(e.pointerId)) this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const { sx, sy, x, y } = this.toWorld(e.clientX, e.clientY);
    const g = this.gesture;
    if (g?.kind === 'pinch' && this.pointers.size === 2) {
      const [a, b] = [...this.pointers.values()];
      this.zoomAt(g.center.x, g.center.y, Math.hypot(a.x - b.x, a.y - b.y) / Math.max(1, g.distance), 0, g.origin);
    } else if (g?.kind === 'drag') {
      if (!g.moved) {
        g.moved = true;
        this.bakeDrift();
        this.settled = false;
        this.spatialSettledBuilt = false;
        this.hullCache = null;
        const sim = this.ensureSimulation();
        if (this.reduceMotion) sim.stop();
        else sim.alphaTarget(0.3).alpha(0.3).restart();
      }
      g.node.fx = x;
      g.node.fy = y;
      if (this.reduceMotion) Object.assign(g.node, { x, y });
      this.requestDraw();
    } else if (g?.kind === 'pan') {
      if (Math.hypot(sx - g.startX, sy - g.startY) > 3) g.moved = true;
      this.transform = { ...g.origin, x: g.origin.x + sx - g.startX, y: g.origin.y + sy - g.startY };
      this.requestDraw();
    } else if (e.pointerType === 'mouse') {
      const hitNode = this.hitTest(x, y);
      this.setHover(hitNode?.id ?? null, hitNode ? null : this.view.selectedId == null ? this.hitTestClusterPill(x, y) : null);
    }
  };

  private onPointerUp = (e: PointerEvent) => {
    this.pointers.delete(e.pointerId);
    const g = this.gesture;
    this.gesture = null;
    this.canvas.style.cursor = this.hoverId != null || this.hoverClusterId != null ? 'pointer' : 'grab';
    if (g?.kind === 'drag') {
      if (g.moved && this.reduceMotion) {
        const sim = this.ensureSimulation();
        sim.stop();
        sim.alphaTarget(0.3).alpha(0.3);
        for (let i = 0; i < 60; i += 1) sim.tick();
        sim.alphaTarget(0);
        this.settled = true;
        this.hullCache = null;
        this.coasting = false;
        this.requestDraw();
      }
      g.node.fx = g.node.fy = undefined;
      if (g.moved && !this.reduceMotion) this.sim?.alphaTarget(0);
      else if (!g.moved) {
        this.callbacks.onSelect(g.node.id);
        if (!this.view.pathNodes?.size) this.focusNode(g.node.id, 380);
      }
    } else if (g?.kind === 'pan' && !g.moved) {
      const { x, y } = this.toWorld(e.clientX, e.clientY);
      const pillCluster = this.view.selectedId == null ? this.hitTestClusterPill(x, y) : null;
      if (pillCluster != null && this.callbacks.onClusterClick) this.callbacks.onClusterClick(pillCluster);
      else this.callbacks.onSelect(null);
    }
  };

  private onPointerLeave = () => {
    if (!this.gesture) this.setHover(null, null);
  };

  private onDoubleClick = (e: MouseEvent) => {
    const { x, y } = this.toWorld(e.clientX, e.clientY);
    const node = this.hitTest(x, y);
    if (node) this.callbacks.onNodeDoubleClick?.(node.id);
    else this.resetView();
  };

  private onWheel = (e: WheelEvent) => {
    e.preventDefault();
    this.takeOverViewport();
    const { sx, sy } = this.toWorld(e.clientX, e.clientY);
    this.zoomAt(sx, sy, Math.exp(-e.deltaY * 0.002), 0);
  };

  private setHover(id: number | null, clusterId: number | null = null): void {
    if (id === this.hoverId && clusterId === this.hoverClusterId) return;
    const prevId = this.hoverId;
    this.hoverId = id;
    this.hoverClusterId = clusterId;
    this.linkStylesReady = false;
    if (!this.gesture) this.canvas.style.cursor = id != null || clusterId != null ? 'pointer' : 'grab';
    if (prevId !== id) this.callbacks.onHover(id);
    this.requestDraw();
  }

  private requestDraw(immediate = true): void {
    if (immediate) this.paintNow = true;
    if (!this.frame) this.frame = requestAnimationFrame(this.draw);
  }

  private motionTime(now = performance.now()): number {
    return now / 1000 - this.paused;
  }

  private sway(node: SimNode, t: number) {
    return { x: Math.sin(t * node.freq + node.phase) * DRIFT_PX, y: Math.cos(t * node.freq * 0.83 + node.phase * 1.7) * DRIFT_PX };
  }

  private place(node: SimNode, t = this.motionTime()) {
    const x = node.x ?? 0;
    const y = node.y ?? 0;
    if (!this.coasting) return { x, y };
    const now = this.sway(node, t);
    const origin = this.sway(node, this.coastT0);
    return { x: x + now.x - origin.x, y: y + now.y - origin.y };
  }

  private bakeDrift(): void {
    if (!this.coasting) return;
    const t = this.motionTime();
    for (const n of this.nodes) {
      const p = this.place(n, t);
      n.x = p.x;
      n.y = p.y;
      n.vx = n.vy = 0;
    }
    this.coasting = false;
  }

  private draw = (now: number) => {
    this.frame = 0;
    const painting = this.paintNow || !this.coasting || this.animation != null || this.nodesAnimating || (!this.userInteracted && now < this.followUntil) || now - this.lastDraw >= IDLE_FRAME_MS;
    this.paintNow = false;
    if (!painting) {
      this.requestDraw(false);
      return;
    }
    const dt = this.lastDraw ? Math.max(0.001, (now - this.lastDraw) / 1000) : 1 / 60;
    this.lastDraw = now;
    this.drawSeq += 1;

    if (this.animation) {
      const { from, to, start, duration } = this.animation;
      const t = Math.min(1, (now - start) / duration);
      const e = easeOutQuart(t);
      this.transform = { k: from.k + (to.k - from.k) * e, x: from.x + (to.x - from.x) * e, y: from.y + (to.y - from.y) * e };
      if (t >= 1) this.animation = null;
      else this.requestDraw();
    } else if (!this.userInteracted && now < this.followUntil) {
      const target = this.fitTransform();
      if (target) {
        if (target.k > 1.2) {
          const ratio = 1.2 / target.k;
          const cx = this.stageCenterX();
          target.x = cx - (cx - target.x) * ratio;
          target.y = this.height / 2 - (this.height / 2 - target.y) * ratio;
          target.k = 1.2;
        }
        const k = damp(5.5, dt);
        this.transform = {
          k: this.transform.k + (target.k - this.transform.k) * k,
          x: this.transform.x + (target.x - this.transform.x) * k,
          y: this.transform.y + (target.y - this.transform.y) * k,
        };
      }
      this.requestDraw();
    } else if (this.bursting && this.followUntil && now >= this.followUntil) {
      if (!this.settled) {
        this.followUntil = now + 1500;
        this.requestDraw();
      } else this.finishBurst();
    }

    const dark = document.documentElement.classList.contains('dark');
    if (dark !== this.isDark) {
      this.isDark = dark;
      this.linkStylesReady = false;
    }
    this.theme = canvasTheme(dark);

    const { ctx, transform: tf } = this;
    const zoomPct = Math.max(5, Math.round(tf.k * 100));
    if (zoomPct !== this.lastZoomPct) {
      this.lastZoomPct = zoomPct;
      this.callbacks.onZoomChange?.(zoomPct);
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.setTransform(this.dpr * tf.k, 0, 0, this.dpr * tf.k, this.dpr * tf.x, this.dpr * tf.y);

    const activeNodeHover = this.hoverId ?? this.externalNodeId;
    const activeClusterHover = this.hoverClusterId ?? this.externalClusterId;
    const hover = activeNodeHover != null ? (this.nodeById.get(activeNodeHover) ?? null) : activeClusterHover != null ? { id: -1, cluster_id: activeClusterHover } : null;
    const focus: FocusContext = { selectedId: this.view.selectedId ?? undefined, hover, neighbors: this.view.neighbors, visible: this.view.visible };

    const fadeStep = damp(14, dt);
    const popStep = damp(18, dt);
    const pathNodes = this.view.pathNodes;
    const pathActive = Boolean(pathNodes && pathNodes.size > 0);
    let animating = false;
    for (const node of this.nodes) {
      const onPath = pathActive && pathNodes!.has(node.id);
      const emph = node.id === focus.selectedId || node.id === focus.hover?.id || onPath;
      const targetFade = pathActive
        ? emph
          ? 1
          : UNFOCUSED_NODE_ALPHA
        : !focus.visible.has(node.id) && !emph
          ? 0.25
          : nodeDimmed(node, focus) && !emph
            ? UNFOCUSED_NODE_ALPHA
            : 1;
      const targetScale = node.id === focus.selectedId || node.id === focus.hover?.id ? 1.1 : onPath ? 1.06 : 1;
      if (this.reduceMotion || Math.abs(node.fade - targetFade) < 0.008) node.fade = targetFade;
      else {
        node.fade += (targetFade - node.fade) * fadeStep;
        animating = true;
      }
      if (this.reduceMotion || Math.abs(node.scalePop - targetScale) < 0.005) node.scalePop = targetScale;
      else {
        node.scalePop += (targetScale - node.scalePop) * popStep;
        animating = true;
      }
    }
    this.nodesAnimating = animating;
    if (animating) this.requestDraw();

    const view = this.worldView();
    const t = this.motionTime(now);
    const driftMargin = 48 / Math.max(tf.k, 0.25);
    for (const n of this.nodes) {
      const nx = n.x ?? 0;
      const ny = n.y ?? 0;
      // Skip sine-wave drift math for off-screen nodes when settled
      if (
        this.settled &&
        (nx + n.radius + driftMargin < view.x0 ||
          nx - n.radius - driftMargin > view.x1 ||
          ny + n.radius + driftMargin < view.y0 ||
          ny - n.radius - driftMargin > view.y1)
      ) {
        n.drawX = nx;
        n.drawY = ny;
      } else {
        const p = this.place(n, t);
        n.drawX = p.x;
        n.drawY = p.y;
      }
    }
    const hulls = this.settled ? (this.hullCache ??= this.computeClusterHulls(focus.visible)) : this.computeClusterHulls(focus.visible);
    const anchors = pathActive ? [] : this.drawHulls(hulls, focus, tf.k);
    const macroHighwaysActive = !pathActive && focus.selectedId === undefined && tf.k < 0.65 && hulls.length >= 2;
    if (macroHighwaysActive) {
      this.drawClusterHighways(hulls, focus, tf.k);
    }
    const macroLinkFade = macroHighwaysActive && this.view.showTrajectories && tf.k < 0.55
      ? Math.max(0.22, (tf.k - 0.25) / 0.3)
      : 1;
    this.drawLinks({ ...focus, showTrajectories: this.view.showTrajectories, clusterOf: this.clusterOf }, view, macroLinkFade);
    const emphasized: SimNode[] = [];
    const labelCandidates: SimNode[] = [];
    for (const node of this.nodes) {
      const onPath = pathActive && pathNodes!.has(node.id);
      if (onPath || showLabel(node.id, focus)) labelCandidates.push(node);
      if (onPath || node.id === focus.selectedId || node.id === hover?.id) emphasized.push(node);
      else this.drawNode(node, focus, tf.k, view);
    }
    emphasized.forEach((n) => this.drawNode(n, focus, tf.k, view));
    this.drawClusterLabels(anchors, focus, tf.k);
    this.drawNodeLabels(labelCandidates, focus, tf.k, view);
    if (this.coasting) this.requestDraw(false);
  };

  private traceSmoothHull(hull: { x: number; y: number }[], pad: number): void {
    const { ctx } = this;
    const cx = hull.reduce((s, p) => s + p.x, 0) / hull.length;
    const cy = hull.reduce((s, p) => s + p.y, 0) / hull.length;
    const pts = hull.map((p) => {
      const d = Math.hypot(p.x - cx, p.y - cy) || 1;
      return { x: p.x + ((p.x - cx) / d) * pad, y: p.y + ((p.y - cy) / d) * pad };
    });
    ctx.beginPath();
    ctx.moveTo((pts[pts.length - 1].x + pts[0].x) / 2, (pts[pts.length - 1].y + pts[0].y) / 2);
    for (let i = 0; i < pts.length; i += 1) {
      const curr = pts[i];
      const next = pts[(i + 1) % pts.length];
      ctx.quadraticCurveTo(curr.x, curr.y, (curr.x + next.x) / 2, (curr.y + next.y) / 2);
    }
    ctx.closePath();
  }

  private computeClusterHulls(visible: ReadonlySet<number>) {
    const groups = new Map<number, SimNode[]>();
    for (const n of this.nodes) {
      if (n.cluster_id == null || !visible.has(n.id)) continue;
      let list = groups.get(n.cluster_id);
      if (!list) groups.set(n.cluster_id, (list = []));
      list.push(n);
    }
    const out: { id: number; name: string; color: string; hull: { x: number; y: number }[]; cx: number; cy: number; count: number }[] = [];
    for (const [cid, members] of groups) {
      const c = this.clusters.get(cid);
      if (!c || members.length < 3) continue;
      const placed = members.map((n) => ({ x: this.settled ? n.x! : n.drawX!, y: this.settled ? n.y! : n.drawY! }));
      const hull = convexHull(placed);
      if (hull.length < 3) continue;
      out.push({ id: cid, name: c.name, color: c.color, hull, cx: placed.reduce((s, p) => s + p.x, 0) / placed.length, cy: placed.reduce((s, p) => s + p.y, 0) / placed.length, count: members.length });
    }
    return out;
  }

  private getActiveHighways(visible: ReadonlySet<number>): { a: number; b: number; weight: number; count: number }[] {
    if (visible.size >= this.nodes.length) return this.clusterHighways;
    if (this.filteredHighways && this.filteredHighways.visible === visible) {
      return this.filteredHighways.items;
    }
    const hwMap = new Map<string, { a: number; b: number; weight: number; count: number }>();
    for (const l of this.links) {
      if (!visible.has(l.sourceId) || !visible.has(l.targetId)) continue;
      const ca = l.source.cluster_id;
      const cb = l.target.cluster_id;
      if (ca == null || cb == null || ca === cb) continue;
      const lo = Math.min(ca, cb);
      const hi = Math.max(ca, cb);
      const k = `${lo}:${hi}`;
      const prev = hwMap.get(k);
      if (prev) {
        prev.weight += l.weight;
        prev.count += 1;
      } else hwMap.set(k, { a: lo, b: hi, weight: l.weight, count: 1 });
    }
    const items = [...hwMap.values()].sort((x, y) => y.weight - x.weight || y.count - x.count).slice(0, 36);
    this.filteredHighways = { visible, items };
    return items;
  }

  /** Macro zoom-out LOD: curved inter-cluster highway arcs weighted by cross-domain bridge volume. */
  private drawClusterHighways(
    hulls: { id: number; cx: number; cy: number; color: string }[],
    focus: FocusContext,
    scale: number,
  ): void {
    if (!this.view.showTrajectories) return;
    const highways = this.getActiveHighways(focus.visible);
    if (!highways.length) return;
    const centroidById = new Map(hulls.map((h) => [h.id, h]));
    const fade = Math.max(0, Math.min(1, (0.65 - scale) / 0.35));
    if (fade <= 0.02) return;
    const focusedCluster = focusClusterId(focus);
    const { ctx } = this;
    ctx.save();
    for (const hw of highways) {
      const a = centroidById.get(hw.a);
      const b = centroidById.get(hw.b);
      if (!a || !b) continue;
      const emphasized = focusedCluster != null && (focusedCluster === hw.a || focusedCluster === hw.b);
      if (focusedCluster != null && !emphasized) continue;
      const mx = (a.cx + b.cx) / 2;
      const my = (a.cy + b.cy) / 2;
      const dx = b.cx - a.cx;
      const dy = b.cy - a.cy;
      const cpx = mx - dy * 0.14;
      const cpy = my + dx * 0.14;
      const focusColor = focusedCluster === hw.b ? b.color : a.color;
      ctx.beginPath();
      ctx.moveTo(a.cx, a.cy);
      ctx.quadraticCurveTo(cpx, cpy, b.cx, b.cy);
      ctx.strokeStyle = emphasized
        ? hexAlpha(focusColor, 0.42 * fade)
        : this.isDark
          ? `rgba(255, 255, 255, ${(0.12 * fade).toFixed(3)})`
          : `rgba(0, 0, 0, ${(0.1 * fade).toFixed(3)})`;
      ctx.lineWidth = (1 + Math.min(4, Math.log1p(hw.count))) / scale;
      ctx.stroke();
    }
    ctx.restore();
  }

  private drawHulls(
    hulls: { id: number; name: string; color: string; hull: { x: number; y: number }[]; cx: number; cy: number; count: number }[],
    focus: FocusContext,
    scale: number,
  ) {
    const anchors: { id: number; name: string; color: string; x: number; y: number; count: number; focused: boolean }[] = [];
    const focusedCluster = focusClusterId(focus);
    if (focus.selectedId !== undefined && focusedCluster == null) return anchors;
    const { ctx } = this;
    for (const item of hulls) {
      const isFocused = focusedCluster === item.id;
      if (focusedCluster != null && !isFocused) continue;
      this.traceSmoothHull(item.hull, 16 / Math.max(scale, 0.5));
      ctx.fillStyle = hexAlpha(item.color, isFocused ? this.theme.hullFocusFillAlpha : this.theme.hullRestFillAlpha);
      ctx.fill();
      ctx.strokeStyle = hexAlpha(item.color, isFocused ? this.theme.hullFocusStrokeAlpha : this.theme.hullRestStrokeAlpha);
      ctx.lineWidth = (isFocused ? 1.5 : 1) / scale;
      ctx.stroke();
      if (item.name) anchors.push({ id: item.id, name: item.name, color: item.color, x: item.cx, y: item.cy, count: item.count, focused: isFocused });
    }
    return anchors;
  }

  private measureLabelWidth(weight: 500 | 600, fontSize: number, text: string): number {
    const key = `${weight}|${text}`;
    let baseWidth = this.textWidths.get(key);
    if (baseWidth === undefined) {
      if (this.textWidths.size > 4000) this.textWidths.clear();
      const prevFont = this.ctx.font;
      this.ctx.font = `${weight} 12px ${FONT}`;
      baseWidth = this.ctx.measureText(text).width;
      this.ctx.font = prevFont;
      this.textWidths.set(key, baseWidth);
    }
    return baseWidth * (fontSize / 12);
  }

  private drawPill(x: number, y: number, w: number, h: number, r: number, fill: string, stroke: string, lineWidth: number, shadow = false): void {
    const { ctx } = this;
    const rad = Math.min(r, w / 2, h / 2);
    const trace = (ox = 0, oy = 0) => {
      const px = x + ox;
      const py = y + oy;
      ctx.beginPath();
      ctx.moveTo(px + rad, py);
      ctx.arcTo(px + w, py, px + w, py + h, rad);
      ctx.arcTo(px + w, py + h, px, py + h, rad);
      ctx.arcTo(px, py + h, px, py, rad);
      ctx.arcTo(px, py, px + w, py, rad);
      ctx.closePath();
    };
    trace();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
    if (shadow) {
      // Crisp outer bottom-edge elevation rim: avoids Canvas 2D shadowBlur stalls
      // and prevents dark bleed through translucent pill backgrounds.
      ctx.beginPath();
      ctx.moveTo(x + rad, y + h + lineWidth * 0.75);
      ctx.lineTo(x + w - rad, y + h + lineWidth * 0.75);
      ctx.strokeStyle = this.isDark ? 'rgba(0, 0, 0, 0.42)' : 'rgba(15, 23, 42, 0.1)';
      ctx.lineWidth = lineWidth * 1.25;
      ctx.stroke();
    }
  }

  private drawClusterLabels(anchors: { id: number; name: string; color: string; x: number; y: number; count: number; focused: boolean }[], focus: FocusContext, scale: number): void {
    this.clusterPillBoxes = [];
    if (!anchors.length || focus.selectedId !== undefined) return;
    const focusedHover = focusClusterId(focus) != null;
    if (!this.view.showClusterLabels && !focusedHover) return;
    if (!focusedHover && (scale > 1.65 || (anchors.length === 1 && scale > 1.15))) return;
    const zoomFade = focusedHover ? 1 : scale > 1.2 ? Math.max(0, 1 - (scale - 1.2) / 0.45) : 1;
    if (zoomFade <= 0.05) return;

    const { ctx } = this;
    const compact = this.width < 520;
    const ordered = [...anchors].sort((a, b) => Number(b.focused) - Number(a.focused) || b.count - a.count);
    const boxes: Box[] = [];
    const fontPx = (compact ? 10 : 11.5) / scale;
    const dotR = (compact ? 2.5 : 3) / scale;
    const gap = (compact ? 4 : 5) / scale;
    const padX = (compact ? 5.5 : 7) / scale;
    const padY = (compact ? 3 : 4) / scale;
    const margin = (compact ? 5 : 4) / scale;
    const maxChars = compact ? 10 : 16;

    ctx.save();
    ctx.font = `500 ${fontPx}px ${FONT}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    for (const a of ordered) {
      const label = a.name.length > maxChars ? `${a.name.slice(0, maxChars - 1)}…` : a.name;
      const boxW = padX * 2 + dotR * 2 + gap + this.measureLabelWidth(500, fontPx, label);
      const boxH = fontPx + padY * 2;
      const x0 = a.x - boxW / 2;
      const y0 = a.y - boxH / 2;
      const rect = { x0: x0 - margin, y0: y0 - margin, x1: x0 + boxW + margin, y1: y0 + boxH + margin };
      if (!a.focused && boxes.some((b) => overlaps(rect, b))) continue;
      boxes.push(rect);
      this.clusterPillBoxes.push({ id: a.id, x0, y0, x1: x0 + boxW, y1: y0 + boxH });
      ctx.globalAlpha = a.focused ? 0.98 : 0.92 * zoomFade;
      this.drawPill(x0, y0, boxW, boxH, 6 / scale, a.focused ? this.theme.labelBg : this.theme.clusterPillBg, a.focused ? hexAlpha(a.color, 0.65) : this.theme.clusterPillBorder, (a.focused ? 1.25 : 1) / scale, true);
      ctx.beginPath();
      ctx.arc(x0 + padX + dotR, a.y, dotR, 0, Math.PI * 2);
      ctx.fillStyle = a.color;
      ctx.fill();
      ctx.fillStyle = a.focused ? this.theme.labelText : this.theme.clusterPillText;
      ctx.fillText(label, x0 + padX + dotR * 2 + gap, a.y + 0.5 / scale);
    }
    ctx.restore();
  }

  private drawNodeLabels(candidates: SimNode[], focus: FocusContext, scale: number, view: Box): void {
    if (!candidates.length) return;
    const { ctx } = this;
    const pathNodes = this.view.pathNodes;
    const prio = (id: number) => (id === focus.selectedId ? 4 : pathNodes?.has(id) ? 3 : id === focus.hover?.id ? 2 : 1);
    const ordered = [...candidates].sort((a, b) => prio(b.id) - prio(a.id) || b.radius - a.radius).slice(0, 18);
    const placed: Box[] = [];
    const fontSize = Math.min(20, 12 / scale);
    const padX = 5.5 / scale;
    const padY = 2.5 / scale;
    const margin = 3 / scale;

    ctx.save();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const n of ordered) {
      const onPath = Boolean(pathNodes?.has(n.id));
      const primary = n.id === focus.selectedId || n.id === focus.hover?.id || onPath;
      const x = n.drawX!;
      const y = n.drawY!;
      if (!this.onScreen(x, y, n.radius + fontSize * 8, view)) continue;
      const weight = primary ? 600 : 500;
      ctx.font = `${weight} ${fontSize}px ${FONT}`;
      const boxW = this.measureLabelWidth(weight, fontSize, n.name) + padX * 2;
      const boxH = fontSize + padY * 2;
      const bx = x - boxW / 2;
      const by = y + n.radius * n.scalePop + 4 / scale;
      const rect = { x0: bx - margin, y0: by - margin, x1: bx + boxW + margin, y1: by + boxH + margin };
      if (!primary && placed.some((b) => overlaps(rect, b))) continue;
      placed.push(rect);
      ctx.globalAlpha = primary ? 1 : Math.min(0.95, n.fade);
      this.drawPill(bx, by, boxW, boxH, 4 / scale, this.theme.labelBg, primary ? hexAlpha(this.theme.selected, 0.45) : this.theme.labelBorder, 1 / scale);
      ctx.fillStyle = this.theme.labelText;
      ctx.fillText(n.name, x, by + boxH / 2 + 0.5 / scale);
    }
    ctx.restore();
  }

  private drawLinks(context: LinkContext, view: Box, macroAlphaScale = 1): void {
    const { ctx } = this;
    const pathEdges = this.view.pathEdges;
    const pathActive = Boolean(pathEdges && pathEdges.size > 0);
    if (!this.linkStylesReady) {
      const colors = { hidden: COLORS.TRANSPARENT, ghost: this.theme.ghostLink, active: this.theme.linkActive, default: this.theme.linkDefault, dim: this.theme.linkDim };
      const baseLinks: SimLink[] = [];
      const activeLinks: SimLink[] = [];
      for (const l of this.links) {
        if (pathActive && pathEdges!.has(pathEdgeKey(l.sourceId, l.targetId))) {
          l.stroke = { color: this.theme.linkActive, width: 2.5 };
          activeLinks.push(l);
          continue;
        }
        const kind = pathActive ? (context.showTrajectories && this.overview.has(l) ? 'dim' : 'hidden') : classifyLink(l, context, this.overview.has(l));
        const width = LINK_WIDTH[kind];
        l.stroke = { color: colors[kind], width };
        if (width) (kind === 'active' ? activeLinks : baseLinks).push(l);
      }
      this.paintedLinks = [...baseLinks, ...activeLinks];
      this.linkStylesReady = true;
    }
    // Batch consecutive links with identical (color, width, quantized alpha) into one path to cut stroke() overhead.
    let curColor = '';
    let curWidth = -1;
    let curAlpha = -1;
    let pathOpen = false;
    const flush = () => {
      if (!pathOpen) return;
      ctx.stroke();
      pathOpen = false;
    };
    for (const l of this.paintedLinks) {
      const x1 = l.source.drawX!;
      const y1 = l.source.drawY!;
      const x2 = l.target.drawX!;
      const y2 = l.target.drawY!;
      const bulge = Math.hypot(x2 - x1, y2 - y1) * 0.1;
      if (this.width > 0 && (Math.max(x1, x2) + bulge < view.x0 || Math.min(x1, x2) - bulge > view.x1 || Math.max(y1, y2) + bulge < view.y0 || Math.min(y1, y2) - bulge > view.y1)) continue;
      const rawAlpha = Math.min(l.source.fade, l.target.fade, 1) ** 0.5 * macroAlphaScale;
      if (rawAlpha <= 0) continue;
      const alpha = Math.round(rawAlpha * 10) / 10;
      const { color, width } = l.stroke!;
      if (color !== curColor || width !== curWidth || alpha !== curAlpha) {
        flush();
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.beginPath();
        curColor = color;
        curWidth = width;
        curAlpha = alpha;
        pathOpen = true;
      }
      ctx.moveTo(x1, y1);
      ctx.quadraticCurveTo((x1 + x2) / 2 + (y2 - y1) * 0.1, (y1 + y2) / 2 - (x2 - x1) * 0.1, x2, y2);
    }
    flush();
    ctx.globalAlpha = 1;
  }

  private drawNode(node: SimNode, focus: FocusContext, scale: number, view: Box): void {
    const { ctx } = this;
    const r = node.radius * node.scalePop;
    const x = node.drawX!;
    const y = node.drawY!;
    if (!this.onScreen(x, y, r + 6 / scale, view)) return;
    const visible = focus.visible.has(node.id);
    const isSelected = focus.selectedId === node.id;
    const isHovered = focus.hover?.id === node.id;
    const onPath = Boolean(this.view.pathNodes?.has(node.id));
    const dimmed = nodeDimmed(node, focus);
    const resting = focus.selectedId === undefined && focus.hover == null && !onPath;
    const ghost = !visible && !isSelected && !isHovered && !onPath;
    const color = ghost ? this.theme.ghostNode : dimmed && !onPath ? COLORS.NODE_DEFAULT : nodeColor(node, focus);

    ctx.globalAlpha = node.fade;
    const sprite = this.view.hqRendering && node.avatar && !ghost ? this.avatarSprite(node.avatar) : null;
    if (sprite) {
      ctx.drawImage(sprite, x - r, y - r, r * 2, r * 2);
      if (!isSelected && !isHovered && !onPath) {
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.strokeStyle = resting && node.cluster_id != null && node.color ? hexAlpha(node.color, 0.55) : this.theme.ring;
        ctx.lineWidth = (resting && node.cluster_id != null ? 1.35 : 1) / scale;
        ctx.stroke();
      }
    } else {
      ctx.beginPath();
      ctx.arc(x, y, ghost ? r * 0.8 : r, 0, Math.PI * 2);
      ctx.fillStyle = (resting || onPath) && !ghost && node.cluster_id != null && node.color ? node.color : color;
      ctx.fill();
    }
    if ((showClusterHue(node, focus) && !dimmed && !isSelected && !isHovered) || isSelected || isHovered || onPath) {
      ctx.beginPath();
      ctx.arc(x, y, r + 1.5 / scale, 0, Math.PI * 2);
      ctx.strokeStyle = isSelected || onPath ? this.theme.selected : isHovered ? this.theme.hover : color;
      ctx.lineWidth = (isSelected || isHovered || onPath ? 2 : 1.35) / scale;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
}
