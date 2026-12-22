import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';

import { META_WEIGHTS } from '../shared/graph-contract.ts';
import { aliasRetired, deduplicateNames, detectCommunities, GROUP_ALGO, louvain, matchPrevious, sanitizeClusterName, tagNames } from './cluster.ts';
import { adaptiveThreshold, analyze, buildEdges, forEachPair, graphKey, normalizeTag, normalizeTags, scorePairs, tagOverlap, writeSite, type Edge } from './graph.ts';
import { embeddingText, embedWithSplit, fallbackTags, mapStarredItem, parseSummaryJson, pickReadmeOid, readmeSignal, retryDelayMs, sanitizeHomepage, stripThinkBlocks } from './remote.ts';
import { applyContentHash, assertAllowedApiHost, assignClusters, cacheDiagnostics, checkApiHosts, contentHash, enrich, legacyContentHash, loadSettings, loadState, markForEnrichment, saveState, shouldReuseClusters, summarizeState, type Repo, type State } from './sync.ts';

const repo = (id: number, patch: Partial<Repo> = {}): Repo => ({
  id,
  full_name: `o/r${id}`,
  owner: 'o',
  name: `r${id}`,
  description: null,
  language: null,
  topics: [],
  html_url: '',
  owner_avatar_url: null,
  stargazers_count: 100 - id,
  starred_at: null,
  last_commit_time: null,
  star_list_ids: [],
  ...patch,
});

/**
 * Neighbours a full stable sort would keep. Independent of the pipeline's
 * top-k heap: score, rank, then the same cutoff (the best three always, then
 * anything at or above the sampled threshold, at most 6).
 */
const stableEdges = (repos: Repo[]): Edge[] => {
  const scores = scorePairs(repos);
  const { n, score } = scores;
  const threshold = adaptiveThreshold(scores);
  const ids = repos.map((item) => item.id);
  const pairs = new Map<string, Edge>();
  for (let i = 0; i < n; i += 1) {
    const ranked: { j: number; w: number }[] = [];
    for (let j = 0; j < n; j += 1) if (j !== i) ranked.push({ j, w: score[i * n + j] });
    ranked.sort((a, b) => b.w - a.w || a.j - b.j);
    for (let rank = 0; rank < Math.min(6, ranked.length); rank += 1) {
      const { j, w } = ranked[rank];
      if (w <= 0 || (w < threshold && rank >= 3)) break;
      const [s, t] = ids[i] < ids[j] ? [ids[i], ids[j]] : [ids[j], ids[i]];
      pairs.set(`${s}:${t}`, [s, t, Math.round(w * 1e4) / 1e4]);
    }
  }
  return [...pairs.values()];
};

/** Three well-separated themes of ten repos each. */
const syntheticState = (): State => {
  let seed = 1;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.6;
  const repos: Record<string, Repo> = {};
  for (let i = 0; i < 30; i += 1) {
    const theme = Math.floor(i / 10);
    const embedding = Array.from({ length: 16 }, (_, d) => (d === theme ? 5 : 0) + rand());
    repos[String(i + 1)] = repo(i + 1, {
      language: ['Go', 'Rust', 'Python'][theme],
      topics: [`t${theme}`],
      starred_at: `2025-0${theme + 1}-01T00:00:00Z`,
      star_list_ids: i < 5 ? ['fav'] : [],
      embedding,
    });
  }
  return { version: 1, repos, clusters: {}, star_lists: [{ id: 'fav', name: 'Fav', description: null }] };
};

const settings = () => ({ ...loadSettings(), llmApiKey: '', maxClusters: 12, llmClusterNames: false });

describe('tags and scores', () => {
  it('normalizes tags with synonyms and splitting', () => {
    expect(normalizeTag(' AI_Agents ')).toBe('agent');
    expect(normalizeTag('检索增强生成')).toBe('rag');
    expect(normalizeTag('!!!')).toBe('');
    expect(normalizeTags(['RAG, agents'], ['rag', 'Vector DB'])).toEqual(['rag', 'agent', 'vector', 'db']);
  });

  it('counts a rare shared tag for more than a common one', () => {
    const stats = { total: 100, counts: { ai: 60, ocr: 3, rag: 20, agent: 20 } };
    expect(tagOverlap(['ocr', 'rag'], ['ocr', 'agent'], stats)).toBeGreaterThan(tagOverlap(['ai', 'rag'], ['ai', 'agent'], stats));
    expect(tagOverlap(['ocr'], ['ocr'], stats)).toBeCloseTo(1);
    expect(tagOverlap([], ['x'], stats)).toBe(0);
    // A tag that names an Object.prototype member must not read as a count.
    expect(tagOverlap(['constructor'], ['constructor'], stats)).toBeCloseTo(1);
  });

  it('keeps edges undirected and every node attached', () => {
    const scores = scorePairs(Object.values(syntheticState().repos));
    expect(adaptiveThreshold(scores)).toBeGreaterThan(0);
    const edges = buildEdges(Array.from({ length: 30 }, (_, i) => i + 1), scores);
    expect(edges.every(([s, t]) => s < t)).toBe(true);
    expect(new Set(edges.map(([s, t]) => `${s}:${t}`)).size).toBe(edges.length);
    expect(new Set(edges.flatMap(([s, t]) => [s, t])).size).toBe(30);
  });

  it('streams the same edges as the full score matrix', () => {
    const state = syntheticState();
    const repos = Object.values(state.repos)
      .filter((repo) => repo.embedding?.length)
      .sort((a, b) => (b.starred_at ?? '').localeCompare(a.starred_at ?? ''));
    expect(analyze(state).edges).toEqual(buildEdges(repos.map((repo) => repo.id), scorePairs(repos)));
  });

  it('visits every pair once with the same dot as the scalar loop', () => {
    for (const n of [1, 2, 3, 4, 5, 7, 8, 9, 17]) {
      const dim = 6;
      const unit = new Float32Array(n * dim);
      for (let k = 0; k < unit.length; k += 1) unit[k] = Math.sin((k + 1) * (n + 3)) * 0.5;
      const seen = new Map<string, number>();
      let order = 0;
      forEachPair(unit, dim, n, (i, j, dot) => {
        expect(i).toBeLessThan(j);
        seen.set(`${i}:${j}`, dot);
        order += 1;
      });
      expect(order).toBe((n * (n - 1)) / 2);
      expect(seen.size).toBe(order);
      for (let i = 0; i < n; i += 1) {
        for (let j = i + 1; j < n; j += 1) {
          let naive = 0;
          for (let d = 0; d < dim; d += 1) naive += unit[i * dim + d] * unit[j * dim + d];
          expect(seen.get(`${i}:${j}`)).toBe(naive);
        }
      }
    }
  });

  it('keeps the neighbours a full stable sort would keep', () => {
    const state = syntheticState();
    const repos = Object.values(state.repos).filter((item) => item.embedding?.length);
    const byStar = repos.slice().sort((a, b) => (b.starred_at ?? '').localeCompare(a.starred_at ?? ''));
    const key = (edges: Edge[]) => edges.map(([s, t, w]) => `${s}:${t}:${w}`).sort();
    expect(key(buildEdges(repos.map((item) => item.id), scorePairs(repos)))).toEqual(key(stableEdges(repos)));
    expect(key(analyze(state).edges)).toEqual(key(stableEdges(byStar)));
  });

  it('prefers the earlier repo when every score ties', () => {
    const repos = Array.from({ length: 10 }, (_, i) =>
      repo(i + 1, { embedding: [1, 0], language: 'Go', starred_at: '2024-01-01T00:00:00Z' }),
    );
    const scores = scorePairs(repos);
    const off: number[] = [];
    for (let i = 0; i < 10; i += 1) for (let j = i + 1; j < 10; j += 1) off.push(scores.score[i * 10 + j]);
    expect(new Set(off).size).toBe(1);
    expect(off[0]).toBeGreaterThan(0);
    const edges = buildEdges(repos.map((item) => item.id), scores);
    const key = (rows: Edge[]) => rows.map(([s, t, w]) => `${s}:${t}:${w}`).sort();
    expect(key(edges)).toEqual(key(stableEdges(repos)));
    expect(edges.some(([s, t]) => s === 9 && t === 10)).toBe(false);
    expect(edges.some(([s, t]) => s === 1 && t === 2)).toBe(true);
    const state: State = {
      version: 1,
      repos: Object.fromEntries(repos.map((item) => [String(item.id), item])),
      clusters: {},
      star_lists: [],
    };
    expect(key(analyze(state).edges)).toEqual(key(stableEdges(repos)));
  });

  it('reuses edges when only display fields change', () => {
    const state = syntheticState();
    const repos = Object.values(state.repos)
      .filter((item) => item.embedding?.length)
      .sort((a, b) => (b.starred_at ?? '').localeCompare(a.starred_at ?? ''));
    const first = analyze(state);
    expect(first.reused).toBe(false);
    expect(state.graph_key).toBe(graphKey(repos));
    state.repos['1'].stargazers_count = 1;
    state.repos['1'].ai_summary = 'rewritten blurb';
    const again = analyze(state);
    expect(again.reused).toBe(true);
    expect(again.edges).toEqual(first.edges);

    state.repos['1'].language = 'Zig';
    expect(analyze(state).reused).toBe(false);
    state.repos['1'].language = 'Go';
    expect(analyze(state).reused).toBe(false);
    expect(analyze(state).reused).toBe(true);
    state.repos['1'].star_list_ids = ['other'];
    expect(analyze(state).reused).toBe(false);
  });

  it('changes the scoring key when the cutoff sample changes order', () => {
    const state = syntheticState();
    analyze(state);
    const before = state.graph_key;
    const early = state.repos['1'];
    const late = state.repos['30'];
    [early.starred_at, late.starred_at] = [late.starred_at, early.starred_at];
    expect(analyze(state).reused).toBe(false);
    expect(state.graph_key).not.toBe(before);
  });

  it('keeps list ids and tags from sliding across the scoring key', () => {
    const state = syntheticState();
    const repo1 = state.repos['1'];
    repo1.star_list_ids = ['agent', 'llm'];
    repo1.topics = ['tool'];
    repo1.ai_tags = [];
    analyze(state);
    const split = state.graph_key;
    repo1.star_list_ids = ['llm', 'agent'];
    expect(analyze(state).reused).toBe(true);

    repo1.star_list_ids = ['agent'];
    repo1.topics = ['llm', 'tool'];
    expect(analyze(state).reused).toBe(false);
    expect(state.graph_key).not.toBe(split);
  });

  it('keeps the scoring key when tags normalize to the same tokens', () => {
    const state = syntheticState();
    state.repos['1'].topics = ['agent'];
    analyze(state);
    const before = state.graph_key;
    state.repos['1'].topics = ['AI_Agents'];
    expect(analyze(state).reused).toBe(true);
    expect(state.graph_key).toBe(before);
  });

  it('reuses groups only when the edges and the naming inputs still match', () => {
    const state = syntheticState();
    analyze(state);
    state.graph_max_clusters = 12;
    state.graph_group_algo = GROUP_ALGO;
    state.clusters = { '0': { name: 'A', description: null, keywords: [], members: [1], named_by: 'tags' } };
    expect(shouldReuseClusters(true, state, 12, false, false)).toBe(true);
    expect(shouldReuseClusters(false, state, 12, false, false)).toBe(false);
    expect(shouldReuseClusters(true, state, 8, false, false)).toBe(false);
    expect(shouldReuseClusters(true, state, 12, true, false)).toBe(false);
    expect(shouldReuseClusters(true, state, 12, false, true)).toBe(false);
    state.graph_group_algo = 0;
    expect(shouldReuseClusters(true, state, 12, false, false)).toBe(false);
    state.graph_group_algo = GROUP_ALGO;
    state.clusters['0'].named_by = 'llm';
    expect(shouldReuseClusters(true, state, 12, false, true)).toBe(true);
  });

  it('separates neighbours that share a dominant embedding direction', () => {
    // Every vector leans on one shared dimension, as real embeddings do; themes differ only slightly.
    const crowded = Object.values(syntheticState().repos).map((r) =>
      ({ ...r, language: null, topics: [], star_list_ids: [], embedding: r.embedding!.map((x, d) => (d === 15 ? 40 : x / 5)) }));
    const scores = scorePairs(crowded);
    const theme = (i: number) => Math.floor(i / 10);
    const edges = buildEdges(crowded.map((r) => r.id), scores);
    expect(edges.every(([s, t]) => theme(s - 1) === theme(t - 1))).toBe(true);
  });

  it('links repos with no embeddings from topics, lists, and language', () => {
    const state = syntheticState();
    for (const repo of Object.values(state.repos)) delete repo.embedding;
    const analysis = analyze(state);
    expect(analysis.repos).toHaveLength(30);
    expect(analysis.edges.length).toBeGreaterThan(0);
    // The synthetic themes differ by language and topic, so those edges must be within a theme.
    const theme = (i: number) => Math.floor((i - 1) / 10);
    expect(analysis.edges.every(([s, t]) => theme(s) === theme(t))).toBe(true);
    expect(analysis.edges.every(([, , w]) => w > 0 && w <= 1)).toBe(true);
  });

  it('keeps a metadata-only repo in the graph instead of dropping it', () => {
    const state = syntheticState();
    delete state.repos['1'].embedding;
    const analysis = analyze(state);
    expect(analysis.repos.some((repo) => repo.id === 1)).toBe(true);
    expect(analysis.edges.some(([s, t]) => s === 1 || t === 1)).toBe(true);
  });

  it('scores a pair without vectors on the non-semantic weights alone', () => {
    const repos = [
      repo(1, { language: 'Go', topics: ['cli'], starred_at: '2024-01-02T00:00:00Z' }),
      repo(2, { language: 'Go', topics: ['cli'], starred_at: '2024-01-01T00:00:00Z' }),
      repo(3, { language: 'Rust', topics: ['web'], starred_at: '2024-01-03T00:00:00Z' }),
    ];
    const state: State = {
      version: 1,
      repos: Object.fromEntries(repos.map((item) => [String(item.id), item])),
      clusters: {},
      star_lists: [],
    };
    const edges = analyze(state).edges;
    const between = edges.find(([s, t]) => (s === 1 && t === 2) || (s === 2 && t === 1));
    expect(between).toBeDefined();
    // Same tags and language, no shared list: everything but the list weight.
    const { tag, list, language } = META_WEIGHTS;
    expect(between![2]).toBeCloseTo((tag + language) / (tag + list + language), 4);
    expect(edges.some(([s, t]) => (s === 1 && t === 3) || (s === 1 && t === 3))).toBe(false);
  });

  it('changes the scoring key when embeddings appear or disappear', () => {
    const state = syntheticState();
    analyze(state);
    const withVectors = state.graph_key;
    delete state.repos['1'].embedding;
    expect(analyze(state).reused).toBe(false);
    expect(state.graph_key).not.toBe(withVectors);
    state.repos['1'].embedding = Array.from({ length: 16 }, () => 0.25);
    expect(analyze(state).reused).toBe(false);
  });

  it('ignores mismatched or non-finite embedding vectors instead of producing NaN scores', () => {
    const state = syntheticState();
    state.repos['1'].embedding = [1, 2, 3]; // shorter than dim 16
    state.repos['2'].embedding = Array.from({ length: 16 }, () => Number.NaN);
    const analysis = analyze(state);
    expect(analysis.edges.length).toBeGreaterThan(0);
    expect(analysis.edges.every(([, , w]) => Number.isFinite(w) && w > 0 && w <= 1)).toBe(true);
    // Mismatched repos still remain in the graph via metadata scoring.
    expect(analysis.repos.some((r) => r.id === 1)).toBe(true);
    expect(analysis.repos.some((r) => r.id === 2)).toBe(true);
  });
});

describe('text helpers', () => {
  it('parses model JSON with fences, thinking blocks, or garbage', () => {
    expect(parseSummaryJson('```json\n{"summary": "Fast", "tags": ["a", "b"]}\n```')).toEqual(['Fast', ['a', 'b']]);
    expect(parseSummaryJson('noise "summary": "S" , "tags": ["x", "y"')[0]).toBe('S');
    expect(
      parseSummaryJson('<think>Consider {draft} structure first.</think>\n{"summary": "Clean summary", "tags": ["mcp", "cli"]}'),
    ).toEqual(['Clean summary', ['mcp', 'cli']]);
    expect(stripThinkBlocks('draft reasoning</think>Name|Desc|a,b')).toBe('Name|Desc|a,b');
  });

  it('sanitizes homepages and extracts rich GitHub metadata from starred items', () => {
    expect(sanitizeHomepage('https://example.com/docs')).toBe('https://example.com/docs');
    expect(sanitizeHomepage('docs.example.com/start')).toBe('https://docs.example.com/start');
    expect(sanitizeHomepage('javascript:alert(1)')).toBeNull();
    expect(sanitizeHomepage('https://user:pass@example.com')).toBeNull();
    expect(sanitizeHomepage('not a url')).toBeNull();
    expect(sanitizeHomepage('')).toBeNull();

    const mapped = mapStarredItem({
      starred_at: '2026-01-01T00:00:00Z',
      repo: {
        id: 42,
        full_name: 'a/b',
        owner: { login: 'a', avatar_url: 'https://avatars.example/1' },
        name: 'b',
        description: 'desc',
        language: 'Rust',
        topics: ['k8s'],
        html_url: 'https://github.com/a/b',
        stargazers_count: 10,
        pushed_at: '2026-01-02T00:00:00Z',
        archived: true,
        fork: true,
        homepage: 'b.dev',
        license: { spdx_id: 'MIT' },
      },
    });
    expect(mapped).toMatchObject({ archived: true, fork: true, homepage: 'https://b.dev/', license: 'MIT' });
    const noAssert = mapStarredItem({ repo: { id: 43, full_name: 'a/c', name: 'c', html_url: '', license: { spdx_id: 'NOASSERTION' } } });
    expect(noAssert.license).toBeNull();
    expect(noAssert.archived).toBe(false);
  });

  it('splits embedding batches on 400/413/422 to isolate a bad input and fails fast on 401', async () => {
    const calls: number[] = [];
    const partial = await embedWithSplit(
      ['ok-1', 'BAD', 'ok-2', 'ok-3'],
      async (chunk) => {
        calls.push(chunk.length);
        if (chunk.includes('BAD')) throw new Error('HTTP 413: payload too large');
        return chunk.map((t) => [t.length]);
      },
      4,
    );
    expect(partial).toEqual([[4], null, [4], [4]]);
    expect(calls[0]).toBe(4);
    expect(calls).toContain(2);

    await expect(
      embedWithSplit(['a', 'b'], async () => {
        throw new Error('HTTP 401: invalid api key');
      }, 2),
    ).rejects.toThrow(/401/);
  });

  it('normalizes expanded modern dev and bilingual synonyms', () => {
    expect(normalizeTag('Model-Context-Protocol')).toBe('mcp');
    expect(normalizeTag('k8s')).toBe('kubernetes');
    expect(normalizeTag('向量数据库')).toBe('vector-db');
    expect(normalizeTag('命令行')).toBe('cli');
  });

  it('never returns empty fallback tags', () => {
    expect(fallbackTags(repo(1, { name: 'my-tool' }), 'en')).toEqual(['my', 'open-source']);
    expect(fallbackTags(repo(1, { language: 'Go' }), 'zh')).toEqual(['Go', '开源项目']);
  });

  it('prefers feature sections, strips badge/HTML noise, and prefers AI fields', () => {
    expect(readmeSignal('# Title\nintro text\n## Features\nfast things\n## License\nMIT')).toBe('features: fast things');
    expect(
      readmeSignal('# Demo\n[![CI](https://img.shields.io/badge/ci-ok.svg)](https://example.com)\n<p align="center"><img src="logo.png" /></p>\n## Overview\n[Fast engine](https://example.com) for graphs\n```bash\nnpm install demo\n```'),
    ).toBe('overview: Fast engine for graphs');
    const text = embeddingText(repo(1, { full_name: 'o/r', language: 'Python', description: 'raw', ai_summary: 'smart', ai_tags: ['AI Agents'], topics: ['x'] }), null);
    expect(text).toBe('o/r\nLanguage: Python\nsmart\nTags: agent, AI Agents');
  });

  it('re-embeds without re-summarizing when only the embedding is missing', () => {
    const digest = contentHash({ description: 'd', topics: [] });
    const failedBatch = repo(1, { hash: digest, ai_summary: 'paid', ai_tags: ['x'] });
    expect(markForEnrichment(failedBatch, digest, false)).toBe(true);
    expect(failedBatch.ai_summary).toBe('paid');

    const changed = repo(2, { hash: 'old', ai_summary: 'stale', embedding: [1] });
    expect(markForEnrichment(changed, digest, false)).toBe(true);
    expect(changed.ai_summary).toBeUndefined();

    const fresh = repo(3, { hash: digest, ai_summary: 's', embedding: [1] });
    expect(markForEnrichment(fresh, digest, false)).toBe(false);
    expect(markForEnrichment(fresh, digest, true)).toBe(true);
    expect(fresh.embedding).toBeUndefined();

    // Missing summary retries when LLM summary is configured, keeping the paid embedding.
    const missingSummary = repo(4, { hash: digest, embedding: [1] });
    expect(markForEnrichment(missingSummary, digest, false, false)).toBe(false);
    expect(markForEnrichment(missingSummary, digest, false, true)).toBe(true);
    expect(missingSummary.embedding).toEqual([1]);
  });

  it('honors Retry-After and GitHub rate-limit reset headers in retryDelayMs', () => {
    const r429 = new Response(null, { status: 429, headers: { 'Retry-After': '5' } });
    expect(retryDelayMs(r429, 1)).toBe(5000);
    const capped = new Response(null, { status: 429, headers: { 'Retry-After': '3600' } });
    expect(retryDelayMs(capped, 1, 10_000)).toBe(10_000);
    const resetAt = Math.floor(Date.now() / 1000) + 8;
    const r403 = new Response(null, {
      status: 403,
      headers: { 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': String(resetAt) },
    });
    const delay = retryDelayMs(r403, 1);
    expect(delay).toBeGreaterThan(5000);
    expect(delay).toBeLessThanOrEqual(10_000);
  });

  it('hashes topics order-independently', () => {
    expect(contentHash({ description: 'd', topics: ['a', 'b'] })).toBe(contentHash({ description: 'd', topics: ['b', 'a'] }));
    expect(contentHash({ description: 'd', topics: [], readme_sha: 'abc' })).not.toBe(legacyContentHash({ description: 'd', topics: [] }));
  });

  it('records a README id without discarding the summary already paid for', () => {
    const legacy = legacyContentHash({ description: 'd', topics: [] });
    const kept = repo(1, { description: 'd', hash: legacy, ai_summary: 'paid', embedding: [1], readme_sha: 'abc' });
    expect(applyContentHash(kept, true, false)).toBe(false);
    expect(kept.ai_summary).toBe('paid');
    expect(kept.hash).toBe(contentHash(kept));

    kept.readme_sha = 'def';
    expect(applyContentHash(kept, true, false)).toBe(true);
    expect(kept.ai_summary).toBeUndefined();
  });

  it('leaves the old fingerprint alone when the README lookup does not run', () => {
    const legacy = legacyContentHash({ description: 'd', topics: [] });
    const kept = repo(1, { description: 'd', hash: legacy, ai_summary: 'paid', embedding: [1] });
    expect(applyContentHash(kept, false, false)).toBe(false);
    expect(kept.hash).toBe(legacy);
    expect(kept.ai_summary).toBe('paid');
  });

  it('adopts the README id after a description edit made while the lookup was down', () => {
    const kept = repo(1, { description: 'd', hash: legacyContentHash({ description: 'd', topics: [] }), ai_summary: 'paid', embedding: [1] });
    kept.description = 'e';
    expect(applyContentHash(kept, false, false)).toBe(true);
    Object.assign(kept, { ai_summary: 'fresh', embedding: [1] });

    kept.readme_sha = 'abc';
    expect(applyContentHash(kept, true, false)).toBe(false);
    expect(kept.ai_summary).toBe('fresh');
  });

  it('picks the README GitHub would serve', () => {
    expect(pickReadmeOid([
      { name: 'README', oid: 'plain', type: 'blob' },
      { name: 'README.md', oid: 'md', type: 'blob' },
      { name: 'docs', oid: 'dir', type: 'tree' },
    ])).toBe('md');
    expect(pickReadmeOid([{ name: 'lib', oid: 'x', type: 'blob' }])).toBeNull();
  });

  it('sends API keys only to hosts the workflow names', () => {
    const allow = ['api.siliconflow.cn', 'api.deepseek.com'];
    expect(() => assertAllowedApiHost('EMBEDDING_BASE_URL', 'https://api.siliconflow.cn/v1', allow)).not.toThrow();
    expect(() => assertAllowedApiHost('LLM_BASE_URL', 'https://api.deepseek.com', allow)).not.toThrow();
    expect(() => assertAllowedApiHost('EMBEDDING_BASE_URL', 'https://evil.example/v1', allow)).toThrow(/ALLOWED_API_HOSTS/);
    expect(() => assertAllowedApiHost('EMBEDDING_BASE_URL', 'http://api.siliconflow.cn/v1', allow)).toThrow(/https/);
    expect(() => assertAllowedApiHost('EMBEDDING_BASE_URL', 'https://user:k@api.siliconflow.cn/v1', allow)).toThrow(/credentials/);
    const settings = {
      embeddingApiKey: 'k',
      embeddingBaseUrl: 'http://localhost:11434/v1',
      llmApiKey: '',
      llmBaseUrl: 'http://localhost:11434/v1',
    };
    expect(() => checkApiHosts(settings, { ci: false, allowlist: [] })).not.toThrow();
    expect(() => checkApiHosts(settings, { ci: true, allowlist: [] })).toThrow(/ALLOWED_API_HOSTS/);
    expect(() => checkApiHosts(settings, { ci: true, allowlist: allow })).toThrow(/https/);
  });
});

describe('clusters', () => {
  it('finds dense communities and folds stragglers', () => {
    const edges: Edge[] = [[1, 2, 0.9], [2, 3, 0.9], [1, 3, 0.9], [4, 5, 0.9], [5, 6, 0.9], [4, 6, 0.9], [1, 7, 0.5], [3, 4, 0.1]];
    const groups = detectCommunities([1, 2, 3, 4, 5, 6, 7, 8], edges, 8);
    expect(groups.map((g) => [...g].sort())).toEqual([[1, 2, 3, 7], [4, 5, 6]]);
  });

  it('lowers resolution to respect maxClusters', () => {
    const edges: Edge[] = [];
    for (let a = 0; a < 6; a += 1) {
      for (let i = 0; i < 3; i += 1) for (let j = 0; j < i; j += 1) edges.push([a * 10 + i, a * 10 + j, 0.9]);
      if (a < 5) edges.push([a * 10, (a + 1) * 10, 0.2]);
    }
    const ids = [...new Set(edges.flatMap(([s, t]) => [s, t]))];
    expect(detectCommunities(ids, edges, 8)).toHaveLength(6);
    expect(detectCommunities(ids, edges, 3).length).toBeLessThanOrEqual(3);
    expect(louvain([1, 2], [])).toEqual([[1], [2]]);
  });

  it('reuses previous ids by overlap', () => {
    const previous = { '4': { name: 'x', description: null, keywords: [], members: [1, 2, 3, 4], named_by: 'tags' as const } };
    const matched = matchPrevious([new Set([1, 2, 3]), new Set([20, 21, 22])], previous);
    expect(matched[0]).toEqual([4, previous['4']]);
    expect(matched[1]).toEqual([5, null]);
  });

  it('gives a new group a colour no other group has', () => {
    const info = (members: number[]) => ({ name: 'x', description: null, keywords: [], members, named_by: 'tags' as const });
    const previous = { '1': info([1, 2, 3]), '12': info([4, 5, 6]) };
    const ids = matchPrevious([new Set([1, 2, 3]), new Set([20, 21, 22])], previous).map(([id]) => id);
    expect(ids).toEqual([1, 14]);
    expect(matchPrevious([new Set([20, 21, 22])], {}, [7]).map(([id]) => id)).toEqual([8]);
  });

  it('follows a retired group to where its repos went, across several runs', () => {
    const [most, rest] = [{ members: [1, 2, 3, 4, 5, 9] }, { members: [6, 7] }];
    const first = aliasRetired({ '0': { members: [1, 2, 3, 4, 5, 6] } }, { '1': most, '2': rest });
    expect(first).toEqual({ '0': [1] });
    expect(aliasRetired({ '1': most, '2': rest }, { '2': rest, '3': most }, first)).toEqual({ '0': [3], '1': [3] });
    // Split evenly, the old link opens both halves.
    expect(aliasRetired({ '0': { members: [1, 2, 6, 7] } }, { '1': most, '2': rest })).toEqual({ '0': [1, 2] });
    expect(aliasRetired({ '1': { members: [1] } }, { '1': { members: [1] } })).toEqual({});
  });

  it('names a group by topics, not languages, and adds what the first word leaves out', () => {
    const group = [['rust', 'ocr', 'pdf'], ['rust', 'ocr', 'pdf'], ['rust', 'ocr', 'pdf'], ['rust', 'speech'], ['rust', 'speech']];
    expect(tagNames([group, [['cli']]], [['Rust'], ['Go']])[0][0]).toBe('OCR / Speech');
  });

  it('names groups by distinctive tags and de-duplicates', () => {
    const named = tagNames([[['llm', 'rag'], ['llm', 'rag', 'vector-db']], [['llm', 'cli'], ['cli', 'rust']]], [['Python', 'Python'], ['Rust', 'Go']]);
    expect(named[0][0]).toBe('RAG');
    expect(named[1][0].startsWith('CLI')).toBe(true);
    expect(sanitizeClusterName('  Dev 工具集 ')).toBe('Dev 工具');
    const entries = deduplicateNames([
      { name: 'Tools', keywords: ['cli'], members: [1, 2, 3] },
      { name: 'Tools', keywords: [], members: Array.from({ length: 9 }, (_, i) => i) },
    ]);
    expect(entries.map((e) => e.name)).toEqual(['Tools · cli', 'Tools']);
  });
});

describe('end to end', () => {
  it('writes a consistent site payload and keeps cluster ids across runs', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'nebula-'));
    const state = syntheticState();
    await assignClusters(state, analyze(state), settings(), { reset: false, llmNames: false });
    const meta = writeSite(state, analyze(state), dir);
    const graph = JSON.parse(readFileSync(join(dir, 'graph.json'), 'utf8'));

    expect(meta).toMatchObject({ nodes: 30, clusters: 3 });
    const ids = new Set(graph.nodes.map((n: { id: number }) => n.id));
    expect(graph.edges.every(([s, t]: Edge) => ids.has(s) && ids.has(t))).toBe(true);
    const languagesByCluster = new Map<number, Set<string>>();
    for (const n of graph.nodes) languagesByCluster.set(n.cluster_id, (languagesByCluster.get(n.cluster_id) ?? new Set()).add(n.language));
    expect([...languagesByCluster.values()].every((s) => s.size === 1)).toBe(true);
    expect(graph.star_lists.map((l: { id: string }) => l.id)).toEqual(['fav', 'uncategorized']);
    expect(graph.nodes.find((n: { id: number }) => n.id === 1).star_list_ids).toEqual(['fav']);
    expect(graph.nodes.find((n: { id: number }) => n.id === 6).star_list_ids).toEqual(['uncategorized']);
    expect(graph.timeline.map((p: { date: string }) => p.date)).toEqual(['2025-01', '2025-02', '2025-03']);

    const before = Object.keys(state.clusters).sort();
    state.repos['99'] = { ...state.repos['1'], id: 99, full_name: 'o/new' };
    await assignClusters(state, analyze(state), settings(), { reset: false, llmNames: false });
    expect(Object.keys(state.clusters).sort()).toEqual(before);
    expect(Object.values(state.clusters).some((c) => c.members.includes(99))).toBe(true);

    saveState(state, join(dir, 'cache.json.gz'));
    const loaded = loadState(join(dir, 'cache.json.gz'));
    expect(loaded.repos['99'].full_name).toBe('o/new');
    expect(loaded.graph_key).toBe(state.graph_key);
    expect(loaded.graph_edges).toEqual(state.graph_edges);
    expect(loaded.graph_max_clusters).toBe(12);
    expect(loaded.graph_group_algo).toBe(GROUP_ALGO);
  });

  it('keeps a repo on every star list and reads a legacy numeric cache', () => {
    const dir = mkdtempSync(join(tmpdir(), 'nebula-'));
    const state = syntheticState();
    state.star_lists.push({ id: 'beta', name: 'Beta', description: null });
    state.repos['1'].star_list_ids = ['fav', 'beta'];
    writeSite(state, analyze(state), dir);
    const written = JSON.parse(readFileSync(join(dir, 'graph.json'), 'utf8'));
    expect(written.nodes.find((n: { id: number }) => n.id === 1).star_list_ids).toEqual(['fav', 'beta']);
    expect(written.star_lists.find((list: { id: string }) => list.id === 'fav').repo_count).toBe(5);
    expect(written.star_lists.find((list: { id: string }) => list.id === 'beta').repo_count).toBe(1);

    const legacy = repo(1);
    delete (legacy as { star_list_ids?: string[] }).star_list_ids;
    (legacy as { star_list_id?: number }).star_list_id = 3;
    const cache = join(dir, 'legacy.json.gz');
    writeFileSync(cache, gzipSync(JSON.stringify({
      version: 1,
      repos: { '1': legacy },
      clusters: {},
      star_lists: [{ id: 3, name: 'Old', description: null }],
    })));
    const loaded = loadState(cache);
    expect(loaded.repos['1'].star_list_ids).toEqual(['3']);
    expect(loaded.star_lists[0].id).toBe('3');
    expect('star_list_id' in loaded.repos['1']).toBe(false);
  });

  it('skips enrichment entirely without an LLM or embedding key', async () => {
    const state = syntheticState();
    for (const repo of Object.values(state.repos)) delete repo.embedding;
    const keys = Object.keys(state.repos);
    const bare = { ...settings(), llmApiKey: '', embeddingApiKey: '' };
    // No network is reachable from a test; returning 0 rather than throwing is the point.
    await expect(enrich(state, bare, keys)).resolves.toBe(0);
    for (const repo of Object.values(state.repos)) {
      expect(repo.embedding).toBeUndefined();
      expect(repo.ai_summary).toBeUndefined();
    }
  });

  it('degrades gracefully without throwing when LLM and embedding keys return HTTP 401', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'nebula-401-'));
    const state = syntheticState();
    delete state.repos['1'].embedding;
    delete state.repos['2'].embedding;
    const originalFetch = globalThis.fetch;
    let llmCalls = 0;
    let embedCalls = 0;
    globalThis.fetch = (async (input: string | URL | Request) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      if (url.includes('/readme')) return new Response('# Test README', { status: 200 });
      if (url.includes('/chat/completions')) {
        llmCalls += 1;
        return new Response('{"message":"Token is invalid."}', { status: 401 });
      }
      if (url.includes('/embeddings')) {
        embedCalls += 1;
        return new Response('{"message":"Token is invalid."}', { status: 401 });
      }
      return new Response('not found', { status: 404 });
    }) as typeof fetch;
    try {
      const cfg = {
        ...settings(),
        cachePath: join(dir, 'cache.json.gz'),
        batchSize: 1,
        llmConcurrency: 1,
        llmApiKey: 'expired-llm-key',
        embeddingApiKey: 'expired-embed-key',
        llmBaseUrl: 'https://api.example.test/v1',
        embeddingBaseUrl: 'https://api.example.test/v1',
      };
      const failed = await enrich(state, cfg, ['1', '2']);
      // Batch 1 hits 401 on both endpoints and disables both keys before batch 2 runs.
      expect(failed).toBe(1);
      expect(llmCalls).toBe(1);
      expect(embedCalls).toBe(1);
      // Previously cached embeddings stay intact.
      expect(state.repos['3'].embedding?.length).toBeGreaterThan(0);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('links and clusters a site built without any model key', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'nebula-'));
    const state = syntheticState();
    for (const repo of Object.values(state.repos)) delete repo.embedding;
    const analysis = analyze(state);
    expect(analysis.repos).toHaveLength(30);
    await assignClusters(state, analysis, settings(), { reset: false, llmNames: false });
    const meta = writeSite(state, analysis, dir);
    expect(meta.nodes).toBe(30);
    expect(meta.edges).toBeGreaterThan(0);
    expect(meta.clusters).toBeGreaterThan(0);
    const graph = JSON.parse(readFileSync(join(dir, 'graph.json'), 'utf8'));
    expect(graph.edges.length).toBeGreaterThan(0);
    expect(graph.nodes.every((n: { ai_summary?: string | null }) => !n.ai_summary)).toBe(true);
    expect(readdirSync(dir).filter((f) => f.endsWith('.tmp'))).toEqual([]);
  });

  it('throws a clear error when cache.json.gz is corrupted', () => {
    const dir = mkdtempSync(join(tmpdir(), 'nebula-corrupt-'));
    const bad = join(dir, 'cache.json.gz');
    writeFileSync(bad, 'not-valid-gzip');
    expect(() => loadState(bad)).toThrow(/unreadable or corrupted/);
  });

  it('summarizes cache health accurately', () => {
    const state = syntheticState();
    state.repos['1'].ai_summary = 'Summary 1';
    delete state.repos['2'].embedding;
    state.clusters = {
      '0': { name: 'A', description: null, keywords: [], members: [1, 2], named_by: 'llm' },
      '1': { name: 'B', description: null, keywords: [], members: [3, 4], named_by: 'tags' },
    };
    const stats = summarizeState(state);
    expect(stats).toEqual({
      repos: 30,
      summarized: 1,
      embedded: 29,
      embeddingDims: [16],
      clusters: 2,
      llmClusters: 1,
      starLists: 1,
      cachedEdges: 0,
    });
    state.repos['1'].archived = true;
    state.repos['1'].homepage = 'https://example.com';
    state.repos['1'].license = 'MIT';
    state.graph_edges = [[1, 2, 0.8]];
    expect(cacheDiagnostics(state)).toEqual({
      missingSummary: 29,
      missingEmbedding: 1,
      unclusteredRepos: 26,
      isolatedRepos: 28,
      avgDegree: 0.07,
      archivedRepos: 1,
      withHomepage: 1,
      withLicense: 1,
    });
  });

  it('exports optional repo metadata sparsely without invalidating graph_key', () => {
    const dir = mkdtempSync(join(tmpdir(), 'nebula-meta-'));
    const state = syntheticState();
    analyze(state);
    const keyBefore = state.graph_key;
    state.repos['1'].archived = true;
    state.repos['1'].homepage = 'https://example.dev/';
    state.repos['1'].license = 'Apache-2.0';
    state.repos['1'].fork = true;
    const second = analyze(state);
    expect(second.reused).toBe(true);
    expect(state.graph_key).toBe(keyBefore);

    writeSite(state, second, dir);
    const graph = JSON.parse(readFileSync(join(dir, 'graph.json'), 'utf8'));
    const r1 = graph.nodes.find((n: { id: number }) => n.id === 1);
    const r2 = graph.nodes.find((n: { id: number }) => n.id === 2);
    expect(r1).toMatchObject({ archived: true, homepage: 'https://example.dev/', license: 'Apache-2.0', fork: true });
    expect('archived' in r2).toBe(false);
    expect('homepage' in r2).toBe(false);
    expect('license' in r2).toBe(false);
    expect('fork' in r2).toBe(false);
  });

  it('round-trips MN01 binary embedding cache with stable graph_key', () => {
    const dir = mkdtempSync(join(tmpdir(), 'nebula-mn01-'));
    const cachePath = join(dir, 'cache.json.gz');
    const state = syntheticState();
    const first = analyze(state);
    saveState(state, cachePath);
    const loaded = loadState(cachePath);
    expect(loaded.repos['1'].embedding).toBeInstanceOf(Float32Array);
    expect(loaded.graph_key).toBe(state.graph_key);
    const second = analyze(loaded);
    expect(second.reused).toBe(true);
    expect(second.edges).toEqual(first.edges);
  });

  it('builds and incrementally updates large graphs via CountSketch IVF and top-K delta index', () => {
    const state: State = { version: 1, repos: {}, clusters: {}, star_lists: [] };
    let seed = 7;
    const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
    for (let i = 1; i <= 620; i += 1) {
      const c = i % 6;
      const emb = Float32Array.from({ length: 32 }, (_, d) => (d % 6 === c ? 3 : 0) + (rand() - 0.5) * 0.4);
      state.repos[String(i)] = repo(i, {
        language: ['TypeScript', 'Python', 'Go'][c % 3],
        topics: [`theme-${c}`],
        starred_at: `2025-01-${String((i % 28) + 1).padStart(2, '0')}T00:00:00Z`,
        embedding: emb,
      });
    }
    const base = analyze(state);
    expect(base.reused).toBe(false);
    expect(base.edges.length).toBeGreaterThan(600);
    expect(state.graph_index?.top_k.length).toBe(620);

    // Incremental 1-repo add reuses top-K delta path and links into its matching theme.
    state.repos['999'] = repo(999, {
      language: 'TypeScript',
      topics: ['theme-0'],
      starred_at: '2024-06-01T00:00:00Z',
      embedding: Float32Array.from({ length: 32 }, (_, d) => (d % 6 === 0 ? 3 : 0)),
    });
    const added = analyze(state);
    expect(added.reused).toBe(false);
    const linksForNew = added.edges.filter(([s, t]) => s === 999 || t === 999);
    expect(linksForNew.length).toBeGreaterThan(0);

    // Incremental 1-repo removal leaves zero dangling edges.
    delete state.repos['999'];
    const removed = analyze(state);
    expect(removed.edges.some(([s, t]) => s === 999 || t === 999)).toBe(false);
  });

  it('never prunes metadata-only full-score edges in mixed-embedding graphs', () => {
    const state: State = { version: 1, repos: {}, clusters: {}, star_lists: [] };
    for (let i = 1; i <= 209; i += 1) {
      state.repos[String(i)] = repo(i, {
        language: 'Go',
        topics: [`t-${i % 5}`],
        embedding: Array.from({ length: 8 }, (_, d) => (d === i % 8 ? 1 : 0.1)),
      });
    }
    state.repos['210'] = repo(210, { language: 'Rust', topics: ['unique-meta'], star_list_ids: ['L1'] });
    state.repos['211'] = repo(211, { language: 'Rust', topics: ['unique-meta'], star_list_ids: ['L1'] });
    const res = analyze(state);
    expect(res.edges.some(([s, t, w]) => s === 210 && t === 211 && w === 1)).toBe(true);
  });

  it('keeps incremental deletion and sample reorder consistent with full rebuild (no duplicate TopK slots)', () => {
    const makeState = (): State => {
      const s: State = { version: 1, repos: {}, clusters: {}, star_lists: [] };
      for (let i = 1; i <= 20; i += 1) {
        s.repos[String(i)] = repo(i, { language: 'TypeScript', starred_at: `2025-01-${String(i).padStart(2, '0')}T00:00:00Z` });
      }
      return s;
    };
    const incr = makeState();
    analyze(incr);
    delete incr.repos['9'];
    const incrRes = analyze(incr);

    const fresh = makeState();
    delete fresh.repos['9'];
    const freshRes = analyze(fresh);
    expect(incrRes.edges).toEqual(freshRes.edges);
  });

  it('does not isolate metadata-only repos in large sparse-embedding graphs', () => {
    const state: State = { version: 1, repos: {}, clusters: {}, star_lists: [] };
    for (let i = 1; i <= 601; i += 1) {
      state.repos[String(i)] = repo(i, {
        language: 'Python',
        ...(i === 601 ? { embedding: [1, 0, 0, 0] } : {}),
      });
    }
    const res = analyze(state);
    expect(res.edges.some(([s, t]) => s === 601 || t === 601)).toBe(true);
  });

  it('rejects truncated or checksum-corrupted MN01 embedding slabs', () => {
    const dir = mkdtempSync(join(tmpdir(), 'nebula-mn01-bad-'));
    const cachePath = join(dir, 'cache.json.gz');
    const state = syntheticState();
    saveState(state, cachePath);
    const bytes = readFileSync(cachePath);
    // Truncate last 4 bytes of embedding slab
    const trunc = join(dir, 'trunc.json.gz');
    writeFileSync(trunc, bytes.subarray(0, bytes.length - 4));
    expect(() => loadState(trunc)).toThrow(/unreadable or corrupted/);
    // Flip a byte inside the embedding slab (checksum mismatch)
    const flipped = Buffer.from(bytes);
    flipped[flipped.length - 1] ^= 0xff;
    const badCsum = join(dir, 'bad-csum.json.gz');
    writeFileSync(badCsum, flipped);
    expect(() => loadState(badCsum)).toThrow(/unreadable or corrupted/);
  });
});
