import { describe, expect, it } from 'vitest';

import { detectSubclusters, GROUP_ALGO } from './cluster.ts';
import { annotateEdgeSignals, ensureLayout, type Edge } from './graph.ts';
import { computeLayout } from './layout.ts';
import { buildWeightedAdjacency, computeBridgeRepos, discoverSemanticNeighborhood, findStrongestPath } from '../frontend/src/graph/path.ts';
import { readGraphLink, writeGraphLink } from '../frontend/src/graph/route.ts';
import { buildTagFacets } from '../frontend/src/search.ts';
import { emptyFilters, facetNodes } from '../frontend/src/filters.ts';
import type { GraphNode } from '../frontend/src/types.ts';
import type { Repo, State } from './sync.ts';

const makeRepo = (id: number, patch: Partial<Repo> = {}): Repo => ({
  id,
  full_name: `org/repo-${id}`,
  owner: 'org',
  name: `repo-${id}`,
  description: null,
  language: 'TypeScript',
  topics: [],
  html_url: `https://github.com/org/repo-${id}`,
  owner_avatar_url: null,
  stargazers_count: 100,
  starred_at: '2026-01-01T00:00:00Z',
  last_commit_time: '2026-01-01T00:00:00Z',
  star_list_ids: [],
  ...patch,
});

describe('computeLayout', () => {
  it('produces deterministic finite coordinates and preserves spatial stability on incremental warm-start', () => {
    const nodes = [1, 2, 3, 4, 5, 6].map((id) => ({
      id,
      cluster_id: id <= 3 ? 0 : 1,
      stargazers_count: id * 100,
    }));
    const edges: Edge[] = [
      [1, 2, 0.85],
      [2, 3, 0.8],
      [4, 5, 0.85],
      [5, 6, 0.8],
      [3, 4, 0.3],
    ];

    const first = computeLayout(nodes, edges, [0, 1]);
    const repeat = computeLayout(nodes, edges, [0, 1]);
    expect(first).toEqual(repeat);
    for (const [x, y] of Object.values(first)) {
      expect(Number.isFinite(x)).toBe(true);
      expect(Number.isFinite(y)).toBe(true);
    }

    // Add 1 new node attached to cluster 0 and warm-start from `first`
    const extendedNodes = [...nodes, { id: 7, cluster_id: 0, stargazers_count: 50 }];
    const extendedEdges: Edge[] = [...edges, [1, 7, 0.9], [2, 7, 0.85]];
    const warm = computeLayout(extendedNodes, extendedEdges, [0, 1], first);
    expect(warm['7']).toBeDefined();
    // New node should settle much closer to cluster 0 (node 1) than cluster 1 (node 6)
    const dist = (a: [number, number], b: [number, number]) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    expect(dist(warm['7'], warm['1'])).toBeLessThan(dist(warm['7'], warm['6']));
  });

  it('settles every group into its own island, even when groups are linked', () => {
    const nodes = Array.from({ length: 60 }, (_, i) => ({ id: i + 1, cluster_id: i % 4, stargazers_count: 10 ** (i % 5) }));
    const edges: Edge[] = nodes.flatMap((n, i): Edge[] => (i + 4 < 60 ? [[n.id, n.id + 4, 0.7], [n.id, n.id + 1, 0.5]] : []));
    const at = computeLayout(nodes, edges, [0, 1, 2, 3]);
    const centre = [0, 1, 2, 3].map((c) => {
      const own = nodes.filter((n) => n.cluster_id === c).map((n) => at[String(n.id)]);
      return [own.reduce((s, p) => s + p[0], 0) / own.length, own.reduce((s, p) => s + p[1], 0) / own.length];
    });
    const nearest = nodes.filter((n) => {
      const d = centre.map(([x, y]) => Math.hypot(at[String(n.id)][0] - x, at[String(n.id)][1] - y));
      return d.indexOf(Math.min(...d)) === n.cluster_id;
    });
    expect(nearest.length).toBe(nodes.length);
  });
});

describe('detectSubclusters', () => {
  it('subdivides a macro cluster with two dense communities into named subclusters', () => {
    const ids = Array.from({ length: 12 }, (_, i) => i + 1);
    const edges: Edge[] = [];
    // Clique A: 1..6 (mcp / agent)
    for (let i = 1; i <= 6; i += 1) {
      for (let j = i + 1; j <= 6; j += 1) edges.push([i, j, 0.9]);
    }
    // Clique B: 7..12 (rag / vector)
    for (let i = 7; i <= 12; i += 1) {
      for (let j = i + 1; j <= 12; j += 1) edges.push([i, j, 0.9]);
    }
    edges.push([6, 7, 0.15]);

    const tags = new Map<number, string[]>(
      ids.map((id) => [id, id <= 6 ? ['mcp', 'agent'] : ['rag', 'vector']]),
    );
    const langs = new Map<number, string>(ids.map((id) => [id, 'TypeScript']));

    const subs = detectSubclusters(0, ids, edges, tags, langs);
    expect(subs.length).toBe(2);
    expect(subs.map((s) => s.members.length).sort()).toEqual([6, 6]);
    expect(subs.every((s) => s.id.startsWith('0.'))).toBe(true);
  });
});

describe('annotateEdgeSignals', () => {
  it('records semantic, tag, star-list, and language-only signal breakdowns accurately', () => {
    const r1 = makeRepo(1, { topics: ['mcp', 'llm'], star_list_ids: ['list-a'], language: 'TypeScript', embedding: [1, 0, 0, 0] });
    const r2 = makeRepo(2, { topics: ['mcp', 'agent'], star_list_ids: ['list-a'], language: 'TypeScript', embedding: [0.8, 0.6, 0, 0] });
    const r3 = makeRepo(3, { topics: ['css'], star_list_ids: [], language: 'TypeScript', embedding: [0, 0, 1, 0] });

    const annotated = annotateEdgeSignals([r1, r2, r3], [
      [1, 2, 0.72],
      [1, 3, 0.05],
    ]);
    // Embeddings are mean-centered inside `prepare()`, so r1/r2 stays positive while orthogonal r1/r3 drops to 0.
    expect(annotated[0][3].sem).toBeGreaterThan(0.2);
    expect(annotated[0][3].mode).toBe('hybrid');
    expect(annotated[0][3].tag).toBeGreaterThan(0);
    expect(annotated[0][3].list).toBe(1);
    expect(annotated[0][3].lang).toBe(1);

    // Language-only edge has `lang: 1` and `mode: 'hybrid'` (both had embeddings)
    expect(annotated[1][3]).toEqual({ mode: 'hybrid', lang: 1 });
  });
});

describe('computeBridgeRepos and findStrongestPath', () => {
  it('filters noisy weak connectors via participation coefficient and uses binary-heap strongest path', () => {
    const nodes: GraphNode[] = [
      { id: 1, full_name: 'a/1', name: '1', owner: 'a', html_url: '', stargazers_count: 10, cluster_id: 0, star_list_ids: [] },
      { id: 2, full_name: 'a/2', name: '2', owner: 'a', html_url: '', stargazers_count: 10, cluster_id: 1, star_list_ids: [] },
      { id: 3, full_name: 'a/3', name: '3', owner: 'a', html_url: '', stargazers_count: 10, cluster_id: 2, star_list_ids: [] },
      { id: 4, full_name: 'a/4', name: '4', owner: 'a', html_url: '', stargazers_count: 10, cluster_id: 0, star_list_ids: [] },
    ];
    // Node 2 strongly bridges clusters 0 & 2 (high participation).
    // Node 4 sits overwhelmingly inside cluster 0 (weight 3.0 to node 1) with two tiny 0.05 external edges -> NOT a bridge.
    const adj = buildWeightedAdjacency([
      [1, 3, 0.05, { lang: 1 }],
      [1, 2, 0.9, { sem: 0.92 }],
      [2, 3, 0.9, { sem: 0.91 }],
      [4, 1, 3.0, { sem: 0.95 }],
      [4, 2, 0.05, { lang: 1 }],
      [4, 3, 0.05, { lang: 1 }],
    ]);

    const bridges = computeBridgeRepos(nodes, adj);
    expect(bridges.has(2)).toBe(true);
    expect(bridges.get(2)!.externalClusters).toEqual([0, 2]);
    expect(bridges.get(2)!.participation).toBeGreaterThanOrEqual(0.42);
    expect(bridges.has(4)).toBe(false);

    const path = findStrongestPath(adj, 1, 3);
    expect(path?.nodes).toEqual([1, 2, 3]);
  });

  it('discovers 2-hop kindred repositories while excluding direct 1-hop neighbors', () => {
    // 1 connects to 2 and 3; both 2 and 3 connect to 4 (multi-path 2-hop); only 2 connects to 5
    const adj = buildWeightedAdjacency([
      [1, 2, 0.85],
      [1, 3, 0.8],
      [2, 4, 0.85],
      [3, 4, 0.8],
      [2, 5, 0.5],
    ]);
    const discovered = discoverSemanticNeighborhood(1, adj, 5);
    expect(discovered.map((d) => d.id)).toEqual([4, 5]);
    expect(discovered[0].via.sort()).toEqual([2, 3]);
    expect(discovered[0].viaCount).toBe(2);
    expect(discovered[1].viaCount).toBe(1);
  });

  it('deduplicates overlapping ai_tags and topics per repo in buildTagFacets and computes contextual bridge counts', () => {
    const nodes: GraphNode[] = [
      { id: 1, full_name: 'a/one', name: 'one', owner: 'a', html_url: '', stargazers_count: 100, language: 'Python', cluster_id: 0, star_list_ids: [], topics: ['LLM', 'agent'], ai_tags: ['llm', 'Agent'] },
      { id: 2, full_name: 'a/two', name: 'two', owner: 'a', html_url: '', stargazers_count: 50, language: 'Rust', cluster_id: 1, star_list_ids: [], topics: ['llm'], ai_tags: [] },
    ];
    const facets = buildTagFacets(nodes, 10);
    const llmEntry = facets.find(([k]) => k.toLowerCase() === 'llm');
    expect(llmEntry?.[1]).toBe(2);
    const agentEntry = facets.find(([k]) => k.toLowerCase() === 'agent');
    expect(agentEntry?.[1]).toBe(1);

    const bridgeIds = new Set([1, 2]);
    const filters = { ...emptyFilters(), languages: new Set(['Python']), bridgesOnly: true };
    const ctxBridges = facetNodes(nodes, [], filters, 'bridges', new Map(), bridgeIds).filter((n) => bridgeIds.has(n.id));
    expect(ctxBridges.map((n) => n.id)).toEqual([1]);
  });
});

describe('incremental DAG invariants: zero-drift layout_key, stable subcluster IDs, and URL route sync', () => {
  it('skips layout simulation with 0 drift when inputs are unchanged and bumps GROUP_ALGO >= 2', () => {
    expect(GROUP_ALGO).toBeGreaterThanOrEqual(2);
    const r1 = makeRepo(1);
    const r2 = makeRepo(2);
    const state: State = {
      version: 1,
      repos: { '1': r1, '2': r2 },
      clusters: { '0': { name: 'Core', description: null, keywords: ['ts'], members: [1, 2], named_by: 'tags' } },
      star_lists: [],
    };
    const analysis = { repos: [r1, r2], edges: [[1, 2, 0.8]] as Edge[], reused: false };

    const firstChanged = ensureLayout(state, analysis);
    expect(firstChanged).toBe(true);
    const snapshot = structuredClone(state.layout_coords);

    const secondChanged = ensureLayout(state, analysis);
    expect(secondChanged).toBe(false);
    expect(state.layout_coords).toEqual(snapshot);
  });

  it('preserves subcluster IDs across syncs via Jaccard matching even when sizes swap', () => {
    const ids = Array.from({ length: 12 }, (_, i) => i + 1);
    const edges: Edge[] = [];
    for (let i = 1; i <= 6; i += 1) for (let j = i + 1; j <= 6; j += 1) edges.push([i, j, 0.9]);
    for (let i = 7; i <= 12; i += 1) for (let j = i + 1; j <= 12; j += 1) edges.push([i, j, 0.9]);
    edges.push([6, 7, 0.15]);

    const tags = new Map<number, string[]>(ids.map((id) => [id, id <= 6 ? ['mcp'] : ['rag']]));
    const langs = new Map<number, string>(ids.map((id) => [id, 'TypeScript']));

    const previous = [
      { id: '0.9', name: 'MCP', keywords: ['mcp'], members: [1, 2, 3, 4, 5, 6] },
      { id: '0.4', name: 'RAG', keywords: ['rag'], members: [7, 8, 9, 10, 11, 12] },
    ];
    const next = detectSubclusters(0, ids, edges, tags, langs, 5, previous);
    const byMember1 = next.find((s) => s.members.includes(1));
    const byMember7 = next.find((s) => s.members.includes(7));
    expect(byMember1?.id).toBe('0.9');
    expect(byMember7?.id).toBe('0.4');
  });

  it('round-trips subcluster and bridgesOnly in GraphLink URL params', () => {
    const params = writeGraphLink({
      nodeId: 42,
      clusters: [2],
      subcluster: '2.1',
      bridgesOnly: true,
      lists: [],
      languages: [],
      query: '',
      from: null,
      to: null,
    });
    expect(params.get('sub')).toBe('2.1');
    expect(params.get('bridges')).toBe('1');
    const parsed = readGraphLink(params);
    expect(parsed.subcluster).toBe('2.1');
    expect(parsed.bridgesOnly).toBe(true);
  });
});
