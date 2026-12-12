import { describe, expect, it } from 'vitest';

import { detectSubclusters } from './cluster.ts';
import { annotateEdgeSignals, type Edge } from './graph.ts';
import { computeLayout } from './layout.ts';
import { buildWeightedAdjacency, computeBridgeRepos, findStrongestPath } from '../frontend/src/graph/path.ts';
import type { GraphNode } from '../frontend/src/types.ts';
import type { Repo } from './sync.ts';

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
    expect(annotated[0][3].tag).toBeGreaterThan(0);
    expect(annotated[0][3].list).toBe(1);
    expect(annotated[0][3].lang).toBe(1);

    // Language-only edge has only `lang: 1`
    expect(annotated[1][3]).toEqual({ lang: 1 });
  });
});

describe('computeBridgeRepos and findStrongestPath', () => {
  it('identifies cross-community bridge repos and prefers strong semantic paths over weak shortcuts', () => {
    const nodes: GraphNode[] = [
      { id: 1, full_name: 'a/1', name: '1', owner: 'a', html_url: '', stargazers_count: 10, cluster_id: 0, star_list_ids: [] },
      { id: 2, full_name: 'a/2', name: '2', owner: 'a', html_url: '', stargazers_count: 10, cluster_id: 1, star_list_ids: [] },
      { id: 3, full_name: 'a/3', name: '3', owner: 'a', html_url: '', stargazers_count: 10, cluster_id: 2, star_list_ids: [] },
    ];
    // Weak direct edge 1-3 (0.05) vs strong 2-hop semantic bridge 1-2-3 (0.9, 0.9)
    const adj = buildWeightedAdjacency([
      [1, 3, 0.05, { lang: 1 }],
      [1, 2, 0.9, { sem: 0.92 }],
      [2, 3, 0.9, { sem: 0.91 }],
    ]);

    const bridges = computeBridgeRepos(nodes, adj);
    expect(bridges.has(2)).toBe(true);
    expect(bridges.get(2)!.externalClusters).toEqual([0, 2]);

    const path = findStrongestPath(adj, 1, 3);
    expect(path?.nodes).toEqual([1, 2, 3]);
  });
});
