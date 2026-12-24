import { describe, expect, it } from 'vitest';

import { buildAdjacency, emptyFilters, facetNodes, filterNodes, hasActiveFilters, recentTimelineRange, timelineFacets } from './filters';
import { buildWeightedAdjacency, findShortestPath, pathEdgeSet } from './graph/path';
import { currentClusters, monthsFromTimeRange, readGraphLink, sharedViewParams, timeRangeFromMonths, writeGraphLink } from './graph/route';
import { egoLayout, settleEgo } from './graph/ego';
import { BoxGrid, placeLabel, placeTheme } from './graph/labels';
import { buildOverviewLinks, readableInk, upgradeClusterColor, CLUSTER_PALETTE } from './graph/style';
import { filterRepos, nextSort, pageContaining, readLanguages, readLists, readMonth, readPage, readPageSize, readSort, clusterFacetCounts, sortRepos, starMonth, writeLists } from './pages/dataQuery';
import { formatInlineCode, highlightMatch, repoNameMarkup, reposToCsv, reposToMarkdown, reposToObsidianCanvas, stripInlineCode } from './format';
import { loadErrorDetail } from './loadError';
import { barIndexAt, timelineYears } from './graph/timelineMath';
import { boundarySelectIndex, computeSelectPlacement, matchSelectTypeahead, renderSelect, stepSelectIndex, type SelectOption } from './select';
import { buildLanguageFacets, buildTagFacets, detailTopicLabels, isOperatorOnlyQuery, normalizeTag, paletteTarget, parseStarsThreshold } from './search';
import { createRepoSearch, queryTerms } from './searchIndex';
import type { ClusterInfo, GraphNode } from './types';

const node = (id: number, patch: Partial<GraphNode> = {}): GraphNode => ({
  id,
  full_name: `o/repo-${id}`,
  name: `repo-${id}`,
  owner: 'o',
  html_url: '',
  stargazers_count: id * 10,
  cluster_id: id % 2,
  star_list_ids: [],
  ...patch,
});

const matchesRepoSearch = (repo: GraphNode, query: string) => createRepoSearch([repo])(query).has(repo.id);

describe('search', () => {
  it('matches across text fields and supports stars:>N', () => {
    const repo = node(1, { ai_tags: ['Vector DB'], stargazers_count: 500 });
    expect(matchesRepoSearch(repo, 'vector')).toBe(true);
    expect(matchesRepoSearch(repo, 'stars:>499')).toBe(true);
    expect(matchesRepoSearch(repo, 'stars:>500')).toBe(false);
    expect(parseStarsThreshold(' STARS: > 10 ')).toBe(10);
    expect(paletteTarget('/data')).toBe('/data');
    expect(paletteTarget('/settings')).toBe('/');
    expect(paletteTarget('/graph')).toBe('/');
  });

  it('keeps GitHub topics filterable and leaves AI-only labels as text', () => {
    expect(detailTopicLabels(['RAG', 'cli'], ['rag', 'agent'])).toEqual([
      { label: 'RAG', filterable: true },
      { label: 'cli', filterable: true },
      { label: 'agent', filterable: false },
    ]);
    expect(detailTopicLabels([...'abcdefghij'], []).map((item) => item.label)).toEqual([...'abcdefgh']);
  });

  it('pools ai tags and topics into one facet without double-counting per repo', () => {
    const facets = buildTagFacets([
      node(1, { ai_tags: ['rag'], topics: ['rag'] }),
      node(2, { topics: ['rag', 'cli'] }),
    ]);
    expect(facets[0]).toEqual(['rag', 2]);
    expect(facets[1]).toEqual(['cli', 1]);
  });

  it('normalizes tags like the pipeline', () => {
    expect(normalizeTag(' AI_Agents ')).toBe('agent');
    expect(normalizeTag('检索增强生成')).toBe('rag');
    expect(normalizeTag('检索 增强')).toBe('检索-增强');
    expect(matchesRepoSearch(node(1, { ai_tags: ['智能体'] }), 'agent')).toBe(true);
  });

  it('supports multi-term AND queries and inline stars:>N filters', () => {
    const repo = node(1, { name: 'rag-engine', language: 'Python', ai_tags: ['rag'], stargazers_count: 1500 });
    expect(matchesRepoSearch(repo, 'python rag')).toBe(true);
    expect(matchesRepoSearch(repo, 'python rust')).toBe(false);
    expect(matchesRepoSearch(repo, 'stars:>1000 python')).toBe(true);
    expect(matchesRepoSearch(repo, 'stars:>2000 python')).toBe(false);
  });

  it('splits Chinese questions, drops filler, and says why a repo matched', () => {
    expect(queryTerms('怎么把 PDF 转成 markdown').map((term) => term.text)).toEqual(['pdf', '转成', 'markdown']);
    // Filler alone is still a query.
    expect(queryTerms('怎么').map((term) => term.text)).toEqual(['怎么']);
    const asr = node(1, { ai_tags: ['语音识别'], ai_summary: '实时字幕服务' });
    const other = [2, 3, 4, 5].map((id) => node(id, { ai_summary: '网页抓取' }));
    const hits = createRepoSearch([asr, ...other])('speech to text');
    expect([...hits.keys()]).toEqual([1]);
    expect(hits.get(1)?.reasons).toEqual([{ field: 'tag', text: '语音识别' }]);
  });

  it('ranks exact and prefix name matches above description-only hits', () => {
    const exact = node(1, { name: 'rag', full_name: 'a/rag' });
    const prefix = node(2, { name: 'rag-anything', full_name: 'b/rag-anything' });
    const descOnly = node(3, { name: 'storage', full_name: 'c/storage', description: 'fast storage' });
    expect([...createRepoSearch([descOnly, prefix, exact])('rag').keys()]).toEqual([1, 2, 3]);
  });

  it('supports power search operators, ranges, aliases, flags, and negation', () => {
    const repo = node(1, {
      name: 'mcp-toolkit',
      owner: 'acme-dev',
      full_name: 'acme-dev/mcp-toolkit',
      language: 'TypeScript',
      stargazers_count: 1500,
      ai_tags: ['model-context-protocol'],
      ai_summary: 'Fast MCP server toolkit',
      homepage: 'https://mcp.dev',
      license: 'MIT',
      archived: true,
    });
    expect(matchesRepoSearch(repo, 'lang:ts owner:acme tag:mcp')).toBe(true);
    expect(matchesRepoSearch(repo, 'lang:rust')).toBe(false);
    expect(matchesRepoSearch(repo, '-lang:python toolkit')).toBe(true);
    expect(matchesRepoSearch(repo, '-lang:ts toolkit')).toBe(false);
    expect(matchesRepoSearch(repo, 'stars:1000..2000')).toBe(true);
    expect(matchesRepoSearch(repo, 'stars:<1000')).toBe(false);
    expect(matchesRepoSearch(repo, 'stars:>=1500 stars:<=1500')).toBe(true);
    expect(matchesRepoSearch(repo, 'is:archived has:summary has:homepage has:license license:mit')).toBe(true);
    expect(matchesRepoSearch(repo, 'is:active')).toBe(false);
    expect(matchesRepoSearch(repo, 'toolkit -rust')).toBe(true);
    expect(matchesRepoSearch(repo, 'toolkit -server')).toBe(false);
    expect(queryTerms('lang:ts stars:>100 -python mcp toolkit').map((term) => term.text)).toEqual(['mcp', 'toolkit']);
    expect(isOperatorOnlyQuery('lang:ts stars:>100')).toBe(true);
    expect(isOperatorOnlyQuery('lang:ts mcp')).toBe(false);
    expect(buildLanguageFacets(Array.from({ length: 12 }, (_, i) => node(i + 1, { language: `Lang${i}` })), Infinity)).toHaveLength(12);
  });

  it('reads a misspelled word as the closest one in the library and says so', () => {
    const repo = (id: number, name: string, tags: string[] = []): GraphNode => ({ id, name, full_name: `acme/${name}`, owner: 'acme', html_url: '', stargazers_count: 1, cluster_id: null, star_list_ids: [], ai_tags: tags });
    const search = createRepoSearch([repo(1, 'firecrawl'), repo(2, 'pytorch-lab', ['PyTorch']), repo(3, 'rust-ui')]);
    expect([...search('firecral').keys()]).toEqual([1]);
    expect(search('firecral').corrections).toEqual([{ from: 'firecral', to: 'firecrawl' }]);
    expect([...search('pytorhc').keys()]).toEqual([2]);
    // A correct word is left alone, and short or unrelated words are not guessed at.
    expect(search('firecrawl').corrections).toBeUndefined();
    expect(search('rsu').size).toBe(0);
    expect(search('weather').size).toBe(0);
  });
});

describe('semantic path finder', () => {
  it('finds shortest-hop path and breaks ties by highest cumulative edge weight', () => {
    const adj = buildWeightedAdjacency([
      [1, 2, 0.4],
      [2, 4, 0.5],
      [1, 3, 0.9],
      [3, 4, 0.8],
      [4, 5, 0.7],
      [6, 7, 0.9],
    ]);
    // Both 1->2->4 (0.9) and 1->3->4 (1.7) are 2 hops; must prefer stronger bridge 3.
    const path = findShortestPath(adj, 1, 5);
    expect(path).toEqual({ nodes: [1, 3, 4, 5], weights: [0.9, 0.8, 0.7] });
    expect([...pathEdgeSet(path!.nodes)]).toEqual(['1:3', '3:4', '4:5']);
    expect(findShortestPath(adj, 1, 6)).toBeNull();
    expect(findShortestPath(adj, 1, 1)).toEqual({ nodes: [1], weights: [] });
  });

  it('round-trips ?path=a,b in graph links', () => {
    const params = writeGraphLink({ nodeId: null, clusters: [], lists: [], languages: [], query: '', from: null, to: null, path: [10, 20] });
    expect(params.get('path')).toBe('10,20');
    expect(readGraphLink(params).path).toEqual([10, 20]);
    expect(readGraphLink(new URLSearchParams('path=10,10')).path).toBeNull();
    expect(readGraphLink(new URLSearchParams('path=bad')).path).toBeNull();
  });
});

describe('graph filters', () => {
  const nodes = [
    node(1, { language: 'Go', starred_at: '2024-01-02' }),
    node(2, { language: 'Rust', starred_at: '2024-03-02' }),
  ];
  const timeline = [
    { date: '2024-01', count: 1, repos: [], top_languages: [], top_topics: [] },
    { date: '2024-03', count: 1, repos: [], top_languages: [], top_topics: [] },
  ];

  it('combines cluster, language, query, and time range', () => {
    const filters = { ...emptyFilters(), languages: new Set(['Rust']) };
    expect(filterNodes(nodes, timeline, filters, new Map()).map((n) => n.id)).toEqual([2]);
    expect(filterNodes(nodes, timeline, { ...emptyFilters(), timeRange: [0, 0] }, new Map()).map((n) => n.id)).toEqual([1]);
    expect(filterNodes(nodes, timeline, { ...emptyFilters(), clusters: new Set([1]) }, new Map()).map((n) => n.id)).toEqual([1]);
    expect(hasActiveFilters(emptyFilters())).toBe(false);
  });

  it('keeps a repo that shares any selected star list', () => {
    const listed = [
      node(1, { star_list_ids: ['alpha', 'beta'] }),
      node(2, { star_list_ids: ['beta'] }),
      node(3, { star_list_ids: ['uncategorized'] }),
    ];
    expect(filterNodes(listed, [], { ...emptyFilters(), lists: new Set(['alpha']) }, new Map()).map((n) => n.id)).toEqual([1]);
    expect(filterNodes(listed, [], { ...emptyFilters(), lists: new Set(['beta']) }, new Map()).map((n) => n.id)).toEqual([1, 2]);
  });

  it('opens a retired cluster link on the clusters its repos moved to', () => {
    const cluster = (id: number) => ({ id }) as ClusterInfo;
    const data = { clusters: [cluster(3), cluster(4)], cluster_aliases: { '0': [4, 3], '1': [9] } };
    expect(currentClusters([3], data)).toEqual([3]);
    expect(currentClusters([0, 3], data)).toEqual([4, 3]);
    expect(currentClusters([1, 7], data)).toEqual([]);
  });

  it('counts a facet inside the search but without its own selection', () => {
    const all = new Map(nodes.map((n) => [n.id, true]));
    const filters = { ...emptyFilters(), languages: new Set(['Rust']), clusters: new Set([1]), query: 'zzz' };
    expect(facetNodes(nodes, timeline, filters, 'clusters', all).map((n) => n.id)).toEqual([2]);
    expect(facetNodes(nodes, timeline, filters, 'clusters', new Map([[1, true]]))).toEqual([]);
    expect(facetNodes(nodes, timeline, filters, 'languages', all).map((n) => n.id)).toEqual([1]);
  });

  it('counts timeline months inside the search but without the selected window', () => {
    const filters = { ...emptyFilters(), languages: new Set(['Go']), timeRange: [0, 0] as [number, number], query: 'zzz' };
    const facets = timelineFacets(
      [
        node(1, { language: 'Go', starred_at: '2024-01-02' }),
        node(2, { language: 'Rust', starred_at: '2024-01-03' }),
        node(3, { language: 'Go', starred_at: '2024-03-02' }),
      ],
      timeline,
      filters,
      new Map([[1, true], [2, true], [3, true]]),
    );
    expect(facets.map((facet) => facet.count)).toEqual([1, 1]);
    expect(facets[0]?.topLanguages).toEqual(['Go']);
  });

  it('round-trips list ids and months instead of timeline indexes', () => {
    const timeline = [
      { date: '2024-01' },
      { date: '2024-03' },
      { date: '2024-06' },
    ];
    const params = writeGraphLink({
      nodeId: 7,
      clusters: [2, 1],
      lists: ['beta', 'alpha'],
      languages: ['Go'],
      query: 'stars:>1000',
      from: '2024-03',
      to: '2024-03',
    });
    expect(params.toString()).toBe('node=7&clusters=1%2C2&lists=alpha%2Cbeta&language=Go&q=stars%3A%3E1000&from=2024-03&to=2024-03');
    const link = readGraphLink(params);
    expect(link.lists).toEqual(['alpha', 'beta']);
    expect(link.languages).toEqual(['Go']);
    expect(readGraphLink(new URLSearchParams('languages=Python,Go')).languages).toEqual(['Python', 'Go']);
    expect(timeRangeFromMonths(timeline, link.from, link.to)).toEqual([1, 1]);
    expect(timeRangeFromMonths(timeline, '2024-01', '2024-06')).toBeNull();
    expect(monthsFromTimeRange(timeline, [0, 1])).toEqual({ from: '2024-01', to: '2024-03' });
    expect(readGraphLink(new URLSearchParams('tag=old&list=alpha')).query).toBe('old');
    expect(readGraphLink(new URLSearchParams('list=alpha')).lists).toEqual(['alpha']);
    const carried = sharedViewParams(
      new URLSearchParams('q=rag&node=7&cluster=0&lists=alpha&from=2024-03&to=2024-03&month=2024-06&sort=stargazers_count&page=2'),
    );
    expect(carried.toString()).toBe('q=rag&node=7&cluster=0&lists=alpha');
    expect(sharedViewParams(new URLSearchParams('tag=agent&languages=Go,Python')).toString()).toBe('q=agent&languages=Go%2CPython');
  });

  it('builds an undirected adjacency index', () => {
    const index = buildAdjacency([[1, 2, 0.5]]);
    expect([...index.get(2)!]).toEqual([1]);
  });
});

describe('timeline bar', () => {
  it('picks the bar under the pointer, whatever the padding and gaps', () => {
    // 38 bars of 5px with 1px gaps after 8px of padding: the pointer has to land on each one's centre.
    const bars = Array.from({ length: 38 }, (_, i) => ({ left: 8 + i * 6, right: 13 + i * 6 }));
    expect(bars.map((b) => barIndexAt(bars, (b.left + b.right) / 2))).toEqual(bars.map((_, i) => i));
    expect(barIndexAt(bars, -50)).toBe(0);
    expect(barIndexAt(bars, 9999)).toBe(37);
  });

  it('groups points by year even when months are missing', () => {
    expect(timelineYears(['2023-07', '2023-10', '2024-01', '2026-02', '2026-03'].map((date) => ({ date })))).toEqual([
      { year: '2023', range: [0, 1] },
      { year: '2024', range: [2, 2] },
      { year: '2026', range: [3, 4] },
    ]);
  });
});

describe('graph map', () => {
  it('keeps only the strongest link of each repository at rest', () => {
    const links = [
      { sourceId: 1, targetId: 2, weight: 0.9 },
      { sourceId: 2, targetId: 3, weight: 0.8 },
      { sourceId: 1, targetId: 3, weight: 0.1 },
    ];
    expect([...buildOverviewLinks(links)]).toEqual([links[0], links[1]]);
  });

  it('gives colours from older data files their current counterpart', () => {
    expect(upgradeClusterColor('#FFEAA7', 3)).toBe(CLUSTER_PALETTE[4]);
    expect(upgradeClusterColor('#ea580c', 0)).toBe(CLUSTER_PALETTE[6]);
    expect(upgradeClusterColor('#123456', 0)).toBe('#123456');
  });

  it('darkens or lightens every group hue until its name is readable', () => {
    const lum = (css: string) => {
      const [r, g, b] = (css.match(/\d+/g) ?? []).map((v) => Number(v) / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    for (const color of CLUSTER_PALETTE) {
      expect((lum('rgb(250, 250, 250)') + 0.05) / (lum(readableInk(color, false)) + 0.05)).toBeGreaterThanOrEqual(4.5);
      expect((lum(readableInk(color, true)) + 0.05) / (lum('rgb(10, 10, 10)') + 0.05)).toBeGreaterThanOrEqual(4.5);
    }
  });

  it('places a label on the first free side and leaves it out when none is free', () => {
    const grid = new BoxGrid();
    const node = { x: 0, y: 0, r: 5, w: 40, h: 16 };
    expect(placeLabel(grid, node)?.side).toBe('right');
    grid.add({ x0: 8, y0: -10, x1: 60, y1: 6 });
    expect(placeLabel(grid, node)?.side).toBe('below');
    expect(placeLabel(grid, node, { previous: 'left' })?.side).toBe('left');
    grid.add({ x0: -100, y0: -100, x1: 100, y1: 100 });
    expect(placeLabel(grid, node)).toBeNull();
  });

  it('moves a group name to the side that covers no repository', () => {
    const grid = new BoxGrid();
    const island = { x0: 0, y0: 0, x1: 100, y1: 100 };
    expect(placeTheme(grid, island, 60, 20, [])?.y1).toBeLessThanOrEqual(0);
    grid.add({ x0: -50, y0: -60, x1: 150, y1: 0 });
    expect(placeTheme(grid, island, 60, 20, [])?.y0).toBeGreaterThanOrEqual(100);
    // Nowhere clear: no name rather than one on top of an avatar.
    grid.add({ x0: -500, y0: -500, x1: 600, y1: 600 });
    expect(placeTheme(grid, island, 60, 20, [])).toBeNull();
  });

  it('keeps avatars and names around a selection apart, dropping the weakest where there is no room', () => {
    const size = { half: 40, top: 12, bottom: 34 };
    const slot = (dx: number, dy: number) => ({ dx, dy, hop: 1 as const, via: 1 });
    const all = () => new Map([[2, slot(5, 0)], [3, slot(6, 1)], [4, slot(-5, 0)], [5, slot(0, 5)]]);
    const apart = (slots: Map<number, { dx: number; dy: number }>) => {
      const at = [{ dx: 0, dy: 0 }, ...slots.values()];
      return at.every((a, i) => at.slice(i + 1).every((b) => Math.abs(a.dx - b.dx) >= 80 || Math.abs(a.dy - b.dy) >= 46));
    };
    const roomy = all();
    settleEgo(roomy, size, () => size, { x0: -200, y0: -120, x1: 200, y1: 120 });
    expect(roomy.size).toBe(4);
    expect(apart(roomy)).toBe(true);
    const tight = all();
    settleEgo(tight, size, () => size, { x0: -130, y0: -20, x1: 130, y1: 40 });
    expect([...tight.keys()]).toEqual([2, 3]);
    expect(apart(tight)).toBe(true);
  });

  it('spreads a selection around the stage and borrows second-step neighbours when links are few', () => {
    const near: Record<number, { id: number; weight: number }[]> = {
      1: [{ id: 2, weight: 0.8 }],
      2: [{ id: 1, weight: 0.8 }, { id: 3, weight: 0.6 }, { id: 4, weight: 0.5 }, { id: 5, weight: 0.4 }],
    };
    const layout = (id: number, links = near) =>
      egoLayout({ selectedId: id, linksOf: (n) => links[n] ?? [], positionOf: (n) => ({ x: n * 10, y: n % 3 }), width: 900, height: 600 });
    const sparse = layout(1);
    expect(sparse.get(2)?.hop).toBe(1);
    expect([3, 4, 5].map((id) => sparse.get(id)?.via)).toEqual([2, 2, 2]);
    const xs = [...sparse.values()].map((s) => s.dx);
    expect(Math.max(...xs) - Math.min(...xs)).toBeGreaterThan(450);

    const many = { 1: Array.from({ length: 30 }, (_, i) => ({ id: i + 2, weight: 1 - i / 40 })) };
    const dense = [...layout(1, many)];
    expect(dense.length).toBe(22);
    for (const [id, s] of dense) {
      expect(Math.abs(s.dx)).toBeLessThanOrEqual(450.01);
      expect(Math.abs(s.dy)).toBeLessThanOrEqual(300.01);
      for (const [other, o] of dense) if (other !== id) expect(Math.hypot(s.dx - o.dx, s.dy - o.dy)).toBeGreaterThan(60);
    }
  });
});

describe('load error detail', () => {
  it('keeps a short reason and caps a long one', () => {
    expect(loadErrorDetail(' HTTP  500 ')).toBe('HTTP 500');
    expect(loadErrorDetail('HTTP 404')).toBe('HTTP 404');
    expect(loadErrorDetail(null)).toBe('');
    expect(loadErrorDetail('Unexpected token < in JSON at position 0')).toBe('');
    expect(loadErrorDetail('x'.repeat(200))).toBe('');
  });
});

describe('data page query', () => {
  const nodes = [
    node(1, { name: 'b', topics: ['CLI'], starred_at: '2024-05-01' }),
    node(2, { name: 'a', language: 'Go', starred_at: '2024-06-01' }),
    node(3, { name: 'c', starred_at: null }),
  ];

  it('filters by topic, month, language, and star list', () => {
    const base = { query: '', clusters: new Set<number>(), languages: new Set<string>(), lists: new Set<string>(), month: null, topic: null };
    expect(filterRepos(nodes, { ...base, topic: 'cli' }).map((n) => n.id)).toEqual([1]);
    expect(filterRepos(nodes, { ...base, month: '2024-06' }).map((n) => n.id)).toEqual([2]);
    expect(filterRepos(nodes, { ...base, languages: new Set(['Go']) }).map((n) => n.id)).toEqual([2]);
    const listed = [node(1, { star_list_ids: ['alpha'] }), node(2, { star_list_ids: ['beta'] })];
    expect(filterRepos(listed, { ...base, lists: new Set(['beta']) }).map((n) => n.id)).toEqual([2]);
    expect(filterRepos(nodes, { ...base, query: 'vector' })).toEqual([]);
    expect(filterRepos(nodes, { ...base, query: 'vector' }, new Map([[1, true]])).map((n) => n.id)).toEqual([1]);
    expect([...clusterFacetCounts(nodes, { ...base, languages: new Set(['Go']), clusters: new Set([1]) })]).toEqual([[0, 1]]);
  });

  it('sorts with missing values last in both directions and falls back to description for summary sort', () => {
    expect(sortRepos(nodes, { field: 'starred_at', direction: 'desc' }).map((n) => n.id)).toEqual([2, 1, 3]);
    expect(sortRepos(nodes, { field: 'starred_at', direction: 'asc' }).map((n) => n.id)).toEqual([1, 2, 3]);
    const summaryNodes = [
      node(1, { ai_summary: null, description: 'Alpha desc' }),
      node(2, { ai_summary: 'Beta summary', description: null }),
      node(3, { ai_summary: null, description: null }),
    ];
    expect(sortRepos(summaryNodes, { field: 'summary', direction: 'asc' }).map((n) => n.id)).toEqual([1, 2, 3]);
    expect(nextSort({ field: 'name', direction: 'asc' }, 'name')).toEqual({ field: 'name', direction: 'desc' });
    for (const field of ['stargazers_count', 'starred_at', 'last_commit_time'] as const) {
      expect(nextSort({ field: 'name', direction: 'desc' }, field).direction).toBe('desc');
      expect(nextSort({ field, direction: 'desc' }, field).direction).toBe('asc');
    }
    expect(nextSort({ field: 'stargazers_count', direction: 'desc' }, 'name').direction).toBe('asc');
  });

  it('reads a shared sort, page, and page size', () => {
    const params = new URLSearchParams('sort=stargazers_count&dir=asc&page=2&size=50');
    expect(readSort(params)).toEqual({ field: 'stargazers_count', direction: 'asc' });
    expect(readPage(params)).toBe(2);
    expect(readPageSize(params)).toBe(50);
    expect(readSort(new URLSearchParams('sort=nope'))).toEqual({ field: 'starred_at', direction: 'desc' });
    expect(readPage(new URLSearchParams('page=0'))).toBe(1);
    expect(pageContaining([10, 20, 30], 30, 2)).toBe(2);
    expect(pageContaining([10, 20, 30], 99, 2)).toBeNull();
    expect(readPageSize(new URLSearchParams('size=15'))).toBe(25);
    expect(readLanguages(new URLSearchParams('language=Python'))).toEqual(['Python']);
    expect(readLanguages(new URLSearchParams('languages=Go,Python'))).toEqual(['Go', 'Python']);
    expect(readLists(new URLSearchParams('list=fav'))).toEqual(['fav']);
    expect(readLists(new URLSearchParams('lists=b,a'))).toEqual(['b', 'a']);
    const lp = new URLSearchParams();
    writeLists(lp, ['b', 'a']);
    expect(lp.toString()).toBe('lists=a%2Cb');
    expect(starMonth('2024-06-01T00:00:00Z')).toBe('2024-06');
    expect(starMonth(null)).toBeNull();
    expect(readMonth(new URLSearchParams('month=2024-06'))).toBe('2024-06');
    expect(readMonth(new URLSearchParams('month=nope'))).toBeNull();
  });

  it('exports RFC-4180 CSV with UTF-8 BOM and escapes quotes, commas, and newlines', () => {
    const csv = reposToCsv(
      [
        node(1, {
          full_name: 'a/b',
          html_url: 'https://github.com/a/b',
          language: 'TypeScript',
          cluster_id: 0,
          ai_summary: 'Fast, "clean"\nmultiline',
          topics: ['rag', 'cli'],
        }),
      ],
      [{ id: 0, name: 'Core', keywords: [], color: '#E04F5F', repo_count: 1 }],
    );
    expect(csv.startsWith('\uFEFFfull_name,url,stars')).toBe(true);
    expect(csv).toContain('"Fast, ""clean""\nmultiline"');
    expect(csv).toContain('rag; cli');
  });

  it('escapes HTML safely in highlightMatch and repoNameMarkup', () => {
    expect(highlightMatch('<script>rag</script>', 'rag').value).toBe('&lt;script&gt;<mark class="hl">rag</mark>&lt;/script&gt;');
    expect(highlightMatch('fast rag engine', 'lang:rust rag -slow').value).toBe('fast <mark class="hl">rag</mark> engine');
    expect(repoNameMarkup('<owner>', 'repo').value).toBe('<span class="repo-owner">&lt;owner&gt;/</span><span class="repo-name">repo</span>');
    expect(repoNameMarkup('vercel', 'next.js', 'next').value).toBe('<span class="repo-owner">vercel/</span><span class="repo-name"><mark class="hl">next</mark>.js</span>');
    expect(formatInlineCode('Run `mem0 init --agent` for <img onerror=1>').value).toBe('Run <code class="inline-code">mem0 init --agent</code> for &lt;img onerror=1&gt;');
    expect(stripInlineCode('Run `npx designlang` now')).toBe('Run npx designlang now');
  });

  it('exports grouped Awesome-list Markdown safely', () => {
    const md = reposToMarkdown(
      [
        node(1, { full_name: 'a/alpha', html_url: 'https://github.com/a/alpha', stargazers_count: 2500, language: 'Rust', cluster_id: 0, ai_summary: 'Fast engine' }),
        node(2, { full_name: 'b/beta', html_url: 'https://github.com/b/beta', stargazers_count: 500, language: 'Go', cluster_id: 0, archived: true, description: 'Legacy tool' }),
        node(3, { full_name: 'c/gamma', html_url: 'https://github.com/c/gamma', stargazers_count: 100, cluster_id: null }),
      ],
      [{ id: 0, name: 'Systems', description: 'Core infra', keywords: [], color: '#E04F5F', repo_count: 2 }],
      'My Stars',
    );
    expect(md).toContain('# My Stars');
    expect(md).toContain('## Systems (2)');
    expect(md).toContain('- **[a/alpha](https://github.com/a/alpha)** (★ 2.5k · Rust) — Fast engine');
    expect(md).toContain('- **[b/beta](https://github.com/b/beta)** (★ 500 · Go · Archived) — Legacy tool');
    expect(md).toContain('## Other (1)');
  });

  it('neutralizes spreadsheet formula prefixes in exported CSV text cells', () => {
    const csv = reposToCsv(
      [node(1, { description: '=HYPERLINK("http://evil")', ai_summary: '+1+2', full_name: 'o/r' })],
      [],
    );
    expect(csv).toContain("\"'=HYPERLINK(\"\"http://evil\"\")\"");
    expect(csv).toContain("'+1+2");
  });
});

describe('custom select', () => {
  const opts: SelectOption[] = [
    { value: '', label: 'All languages' },
    { value: 'multi', label: '2 languages', disabled: true },
    { value: 'TypeScript', label: 'TypeScript', count: 120 },
    { value: 'Python', label: 'Python', count: 85 },
    { value: 'Perl', label: 'Perl', count: 12 },
  ];

  it('steps through enabled options, skips disabled entries, and finds boundaries', () => {
    expect(boundarySelectIndex(opts, 'first')).toBe(0);
    expect(boundarySelectIndex(opts, 'last')).toBe(4);
    expect(stepSelectIndex(opts, 0, 1)).toBe(2);
    expect(stepSelectIndex(opts, 2, -1)).toBe(0);
    expect(stepSelectIndex(opts, 4, 1)).toBe(4);
    expect(stepSelectIndex(opts, 0, -1)).toBe(0);
  });

  it('matches typeahead prefixes and cycles repeated single characters', () => {
    expect(matchSelectTypeahead(opts, 'p', 0)).toBe(3);
    expect(matchSelectTypeahead(opts, 'pp', 3)).toBe(4);
    expect(matchSelectTypeahead(opts, 'pe', 3)).toBe(4);
    expect(matchSelectTypeahead(opts, '2', 0)).toBe(-1);
  });

  it('flips upward near the bottom edge and clamps horizontally within viewport', () => {
    const bottomMenu = computeSelectPlacement(
      { top: 48, bottom: 80, left: 24, right: 160, width: 136 },
      { width: 180, height: 220 },
      { width: 1280, height: 800 },
    );
    expect(bottomMenu).toMatchObject({ side: 'bottom', align: 'start', left: 24, top: 84 });

    const flippedUp = computeSelectPlacement(
      { top: 740, bottom: 768, left: 20, right: 84, width: 64 },
      { width: 96, height: 120 },
      { width: 1280, height: 800 },
    );
    expect(flippedUp).toMatchObject({ side: 'top', align: 'start', left: 20, bottom: 64 });

    const rightClamped = computeSelectPlacement(
      { top: 60, bottom: 86, left: 320, right: 382, width: 62 },
      { width: 140, height: 110 },
      { width: 390, height: 844 },
    );
    expect(rightClamped).toMatchObject({ side: 'bottom', align: 'end', left: 242 });
  });

  it('renders accessible combobox markup with escaped option metadata', () => {
    const markup = renderSelect({
      value: 'TypeScript',
      ariaLabel: 'Language',
      className: 'data-select is-active',
      options: [
        { value: '', label: 'All' },
        { value: 'TypeScript', label: 'TypeScript <5>', count: 12 },
      ],
    }).value;
    expect(markup).toContain('role="combobox"');
    expect(markup).toContain('aria-haspopup="listbox"');
    expect(markup).toContain('aria-expanded="false"');
    expect(markup).toContain('TypeScript &lt;5&gt;');
  });

  it('exports clusters, positioned repo cards, and strongest semantic edges to Obsidian Canvas 1.0 JSON', () => {
    const raw = reposToObsidianCanvas(
      [
        {
          id: 1,
          name: 'to-md-mcp',
          full_name: 'Tendo33/to-md-mcp',
          owner: 'Tendo33',
          html_url: 'https://github.com/Tendo33/to-md-mcp',
          description: 'Unified MCP router',
          language: 'JavaScript',
          stargazers_count: 50,
          topics: ['mcp'],
          ai_summary: 'Unified MCP router',
          ai_tags: ['mcp', 'obsidian'],
          cluster_id: 10,
          star_list_ids: [],
        },
        {
          id: 2,
          name: 'servers',
          full_name: 'modelcontextprotocol/servers',
          owner: 'modelcontextprotocol',
          html_url: 'https://github.com/modelcontextprotocol/servers',
          description: 'Reference MCP servers',
          language: 'TypeScript',
          stargazers_count: 42000,
          topics: ['mcp'],
          ai_summary: 'Reference MCP servers',
          ai_tags: ['mcp'],
          cluster_id: 10,
          star_list_ids: [],
        },
      ],
      [[1, 2, 0.85], [2, 1, 0.85]],
      [{ id: 10, name: 'AI Agents', keywords: ['mcp'], color: '#0070f3', repo_count: 2 }],
    );
    const parsed = JSON.parse(raw);
    expect(parsed.nodes.some((n: { type: string; id: string }) => n.type === 'group' && n.id === 'group-10')).toBe(true);
    expect(parsed.nodes.filter((n: { type: string }) => n.type === 'text')).toHaveLength(2);
    expect(parsed.edges).toHaveLength(1);
    expect(parsed.edges[0]).toMatchObject({ fromNode: 'repo-1', toNode: 'repo-2', label: '85%' });
  });

  it('computes inclusive recent timeline index windows safely', () => {
    const pt = (date: string, count: number) => ({
      date,
      count,
      repos: [] as string[],
      top_languages: [] as string[],
      top_topics: [] as string[],
    });
    expect(recentTimelineRange([], 3)).toBeNull();
    expect(recentTimelineRange([pt('2026-10', 2)], 3)).toEqual([0, 0]);
    expect(
      recentTimelineRange(
        [pt('2026-08', 1), pt('2026-09', 2), pt('2026-10', 3), pt('2026-11', 4), pt('2026-12', 5)],
        3,
      ),
    ).toEqual([2, 4]);
  });
});
