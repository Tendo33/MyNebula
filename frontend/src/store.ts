import type { GraphNode, GraphPayload, StarListInfo } from './types';
import { UNCATEGORIZED_LIST_ID } from './types';
import { buildAdjacency, emptyFilters, filterNodes, type Filters } from './filters';
import { buildWeightedAdjacency, computeBridgeRepos, type BridgeInfo, type WeightedNeighbor } from './graph/path';
import { upgradeClusterColor } from './graph/style';
import { buildRepoSearchText, normalizeTag } from './search';

export interface Settings {
  showTrajectories: boolean;
  hqRendering: boolean;
  showClusterLabels: boolean;
}

export type Topic = 'data' | 'filters' | 'selection' | 'settings';

const SETTINGS_KEY = 'nebula_graph_settings';
const DEFAULT_SETTINGS: Settings = {
  showTrajectories: true,
  hqRendering: true,
  showClusterLabels: true,
};

const loadSettings = (): Settings => {
  try {
    const stored = localStorage.getItem(SETTINGS_KEY);
    return stored ? { ...DEFAULT_SETTINGS, ...JSON.parse(stored) } : DEFAULT_SETTINGS;
  } catch {
    return DEFAULT_SETTINGS;
  }
};

const dataUrl = (file: string) => `${import.meta.env.BASE_URL}data/${file}`;

/** Current exports use string list ids. Older graph.json used one numeric id, with -1 for none. */
const normalizeNode = (node: GraphNode & { star_list_id?: number | string | null }): GraphNode => {
  if (Array.isArray(node.star_list_ids)) return { ...node, star_list_ids: node.star_list_ids.map(String) };
  const legacy = node.star_list_id;
  const star_list_ids =
    legacy == null || legacy === ''
      ? []
      : legacy === -1 || legacy === '-1'
        ? [UNCATEGORIZED_LIST_ID]
        : [String(legacy)];
  return { ...node, star_list_ids };
};

const normalizeList = (list: Omit<StarListInfo, 'id'> & { id: number | string }): StarListInfo => {
  const id = String(list.id);
  return { ...list, id: id === '-1' ? UNCATEGORIZED_LIST_ID : id };
};

/**
 * App state: the loaded snapshot, filters, selection, and display settings.
 *
 * Subscribers register for topics so a selection change does not re-render the
 * Data table, and a filter change does not rebuild graph layout.
 */
class Store {
  data: GraphPayload | null = null;
  loading = true;
  error: string | null = null;
  selectedId: number | null = null;
  filters: Filters = emptyFilters();
  settings: Settings = loadSettings();

  nodeById = new Map<number, GraphNode>();
  adjacency = new Map<number, Set<number>>();
  weightedAdjacency = new Map<number, WeightedNeighbor[]>();
  bridgeByNode = new Map<number, BridgeInfo>();
  bridgeIds = new Set<number>();
  normalizedTagsByNode = new Map<number, ReadonlySet<string>>();
  nodesByTag = new Map<string, GraphNode[]>();
  nodesByLanguage = new Map<string, GraphNode[]>();
  private searchText = new Map<number, string>();
  private visibleCache: { filters: Filters; data: GraphPayload; nodes: GraphNode[] } | null = null;
  private listeners = new Map<Topic, Set<() => void>>();

  subscribe(topics: Topic[], fn: () => void): () => void {
    topics.forEach((topic) => {
      if (!this.listeners.has(topic)) this.listeners.set(topic, new Set());
      this.listeners.get(topic)!.add(fn);
    });
    return () => topics.forEach((topic) => this.listeners.get(topic)?.delete(fn));
  }

  private emit(topic: Topic): void {
    this.listeners.get(topic)?.forEach((fn) => fn());
  }

  async load(): Promise<void> {
    this.loading = true;
    this.error = null;
    this.emit('data');
    try {
      const response = await fetch(dataUrl('graph.json'), { cache: 'no-cache' });
      // No export yet. Hosts with an SPA fallback answer 200 with index.html.
      if (response.status === 404 || !response.headers.get('content-type')?.includes('json')) {
        this.setData(null);
        return;
      }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      this.setData((await response.json()) as GraphPayload);
    } catch (err) {
      this.error = err instanceof Error ? err.message : String(err);
      this.loading = false;
      this.emit('data');
    }
  }

  private setData(data: GraphPayload | null): void {
    this.data = data && {
      ...data,
      nodes: data.nodes.map((node) => normalizeNode(node)),
      clusters: data.clusters.map((cluster, index) => ({
        ...cluster,
        color: upgradeClusterColor(cluster.color, index),
      })),
      star_lists: data.star_lists.map((list) => normalizeList(list)),
    };
    this.loading = false;
    const nodes = this.data?.nodes ?? [];
    this.nodeById = new Map(nodes.map((node) => [node.id, node]));
    this.adjacency = buildAdjacency(this.data?.edges ?? []);
    this.weightedAdjacency = buildWeightedAdjacency(this.data?.edges ?? []);
    this.bridgeByNode = computeBridgeRepos(nodes, this.weightedAdjacency);
    this.bridgeIds = new Set(this.bridgeByNode.keys());
    this.normalizedTagsByNode = new Map(
      nodes.map((node) => [node.id, new Set([...(node.ai_tags ?? []), ...(node.topics ?? [])].map(normalizeTag).filter(Boolean))]),
    );
    const byTag = new Map<string, GraphNode[]>();
    for (const node of nodes) {
      for (const tag of this.normalizedTagsByNode.get(node.id) ?? []) {
        let bucket = byTag.get(tag);
        if (!bucket) byTag.set(tag, (bucket = []));
        bucket.push(node);
      }
    }
    this.nodesByTag = byTag;
    const byLang = new Map<string, GraphNode[]>();
    for (const node of nodes) {
      if (!node.language) continue;
      let list = byLang.get(node.language);
      if (!list) byLang.set(node.language, (list = []));
      list.push(node);
    }
    for (const list of byLang.values()) list.sort((a, b) => b.stargazers_count - a.stargazers_count || a.id - b.id);
    this.nodesByLanguage = byLang;
    this.searchText = new Map(nodes.map((node) => [node.id, buildRepoSearchText(node)]));
    this.visibleCache = null;
    this.emit('data');
  }

  get nodes(): GraphNode[] {
    return this.data?.nodes ?? [];
  }

  /** Search text built once at load. Data and the palette reuse it. */
  get repoSearchText(): ReadonlyMap<number, string> {
    return this.searchText;
  }

  get visibleNodes(): GraphNode[] {
    if (!this.data) return [];
    const cache = this.visibleCache;
    if (cache && cache.filters === this.filters && cache.data === this.data) return cache.nodes;
    const nodes = filterNodes(this.data.nodes, this.data.timeline, this.filters, this.searchText, this.bridgeIds);
    this.visibleCache = { filters: this.filters, data: this.data, nodes };
    return nodes;
  }

  get selected(): GraphNode | null {
    return this.selectedId == null ? null : (this.nodeById.get(this.selectedId) ?? null);
  }

  select(id: number | null): void {
    if (id === this.selectedId) return;
    this.selectedId = id;
    this.emit('selection');
  }

  /** Filters are replaced, never mutated, so identity doubles as a change marker. */
  setFilters(patch: Partial<Filters>): void {
    this.filters = { ...this.filters, ...patch };
    this.emit('filters');
  }

  toggleIn<K extends 'clusters' | 'lists' | 'languages'>(key: K, value: Filters[K] extends Set<infer V> ? V : never): void {
    const next = new Set(this.filters[key] as Set<unknown>);
    if (next.has(value)) next.delete(value);
    else next.add(value);
    const extra: Partial<Filters> = key === 'clusters' ? { subcluster: null } : {};
    this.setFilters({ [key]: next, ...extra } as Partial<Filters>);
  }

  clearFilters(): void {
    this.filters = emptyFilters();
    this.emit('filters');
  }

  updateSettings(patch: Partial<Settings>): void {
    this.settings = { ...this.settings, ...patch };
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.settings));
    } catch {
      // Settings still apply for this session.
    }
    this.emit('settings');
  }
}

export const store = new Store();
