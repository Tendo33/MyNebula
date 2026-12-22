/**
 * MyNebula pipeline.
 *
 *   node pipeline/sync.ts sync     fetch stars, enrich, link, group, write site data
 *   node pipeline/sync.ts export   rebuild links, groups, and site data from the cache
 *
 * State lives in a gzip JSON cache, so reruns only pay for new or changed repos.
 */

import { createHash } from 'node:crypto';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { gunzipSync, gzipSync } from 'node:zlib';

import { aliasRetired, deduplicateNames, detectCommunities, detectSubclusters, GROUP_ALGO, matchPrevious, tagNames, type ClusterInfo } from './cluster.ts';
import { analyze, atomicWrite, decodeF32, encodeF32, ensureLayout, normalizeTags, writeSite, type Analysis, type GraphIndex } from './graph.ts';
import type { Lang } from './prompts.ts';
import { ai, embeddingText, github, isAuthError, pool } from './remote.ts';

const CACHE_VERSION = 1;
const log = (...args: unknown[]) => console.log(new Date().toISOString(), ...args);

export interface Repo {
  id: number;
  full_name: string;
  owner: string;
  name: string;
  description: string | null;
  language: string | null;
  topics: string[];
  html_url: string;
  owner_avatar_url: string | null;
  stargazers_count: number;
  starred_at: string | null;
  last_commit_time: string | null;
  archived?: boolean;
  homepage?: string | null;
  license?: string | null;
  fork?: boolean;
  /** GitHub star-list ids. A repo may belong to several lists. */
  star_list_ids: string[];
  hash?: string;
  /** Blob id of the README GitHub would serve. Cache-only; absent until a lookup succeeds. */
  readme_sha?: string | null;
  ai_summary?: string;
  ai_tags?: string[];
  embedding?: number[] | Float32Array;
}

export interface State {
  version: number;
  repos: Record<string, Repo>;
  clusters: Record<string, ClusterInfo>;
  star_lists: { id: string; name: string; description: string | null }[];
  /** Scoring input for `graph_edges`. Absent until one analyze has been saved. */
  graph_key?: string;
  graph_edges?: [number, number, number][];
  /** Compact incremental top-K index for O(Δ·N) updates when a few repos change. */
  graph_index?: GraphIndex;
  /** `maxClusters` and the grouping algorithm used when `clusters` was last built. */
  graph_max_clusters?: number;
  graph_group_algo?: number;
  /** Retired cluster id -> the clusters its repos moved to. */
  cluster_aliases?: Record<string, number[]>;
  /** Persistent offline layout fingerprint + coordinates (`repoId -> [x, y]`) reused across syncs. */
  layout_key?: string;
  /** `LAYOUT_ALGO_VERSION` the coordinates came from; a newer one starts the layout over. */
  layout_algo?: number;
  layout_coords?: Record<string, [number, number]>;
}

export interface Settings {
  githubToken: string;
  embeddingApiKey: string;
  embeddingBaseUrl: string;
  embeddingModel: string;
  llmApiKey: string;
  llmBaseUrl: string;
  llmModel: string;
  outputLanguage: Lang;
  batchSize: number;
  embedBatchSize: number;
  readmeMaxLength: number;
  readmeConcurrency: number;
  llmConcurrency: number;
  maxClusters: number;
  llmClusterNames: boolean;
  cachePath: string;
  outputDir: string;
}

export const loadSettings = (): Settings => {
  if (existsSync('.env')) process.loadEnvFile('.env');
  const env = (name: string, fallback = '') => process.env[name]?.trim() || fallback;
  const int = (name: string, fallback: number) => {
    const parsed = Number.parseInt(env(name), 10);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
  };
  return {
    githubToken: env('GITHUB_TOKEN'),
    embeddingApiKey: env('EMBEDDING_API_KEY'),
    embeddingBaseUrl: env('EMBEDDING_BASE_URL', 'https://api.siliconflow.cn/v1'),
    embeddingModel: env('EMBEDDING_MODEL', 'BAAI/bge-m3'),
    llmApiKey: env('LLM_API_KEY'),
    llmBaseUrl: env('LLM_BASE_URL', 'https://api.siliconflow.cn/v1'),
    llmModel: env('LLM_MODEL', 'Qwen/Qwen3-30B-A3B-Instruct-2507'),
    outputLanguage: env('LLM_OUTPUT_LANGUAGE', 'zh') === 'en' ? 'en' : 'zh',
    batchSize: int('SYNC_BATCH_SIZE', 100),
    embedBatchSize: int('SYNC_EMBED_BATCH_SIZE', 32),
    readmeMaxLength: int('SYNC_README_MAX_LENGTH', 10000),
    readmeConcurrency: int('SYNC_README_CONCURRENCY', 6),
    llmConcurrency: int('SYNC_LLM_CONCURRENCY', 4),
    maxClusters: int('GRAPH_MAX_CLUSTERS', 12),
    llmClusterNames: ['1', 'true', 'yes'].includes(env('GRAPH_LLM_NAMES').toLowerCase()),
    cachePath: env('NEBULA_CACHE', 'data/cache.json.gz'),
    outputDir: env('NEBULA_OUTPUT', 'frontend/public/data'),
  };
};

const MAGIC = Buffer.from('MN01', 'ascii');

interface EmbPack {
  dim: number;
  keys: string[];
  data?: string;
  slab_sha256?: string;
}

/** Older caches stored one numeric list id per repo or JSON float arrays for embeddings. */
const migrateState = (
  state: State & {
    repos: Record<string, Repo & { star_list_id?: number | null; emb_f32?: string }>;
    emb_pack?: EmbPack;
  },
  rawSlab?: Float32Array,
): State => {
  state.star_lists = state.star_lists.map((list) => ({ ...list, id: String(list.id) }));
  if (state.emb_pack && state.emb_pack.dim > 0 && Array.isArray(state.emb_pack.keys)) {
    const { dim, keys, data } = state.emb_pack;
    const flat = rawSlab ?? (data ? decodeF32(data) : null);
    if (!flat || flat.length !== keys.length * dim) {
      throw new Error(`Truncated or mismatched embedding slab (expected ${keys.length * dim} floats, got ${flat?.length ?? 0})`);
    }
    for (let i = 0; i < keys.length; i += 1) {
      const repo = state.repos[keys[i]];
      if (repo) repo.embedding = flat.subarray(i * dim, (i + 1) * dim);
    }
    delete state.emb_pack;
  }
  for (const repo of Object.values(state.repos)) {
    if (!Array.isArray(repo.star_list_ids)) {
      const legacy = repo.star_list_id;
      repo.star_list_ids = legacy != null && legacy !== -1 ? [String(legacy)] : [];
    }
    delete repo.star_list_id;
    if (typeof repo.emb_f32 === 'string') {
      repo.embedding = decodeF32(repo.emb_f32);
      delete repo.emb_f32;
    }
  }
  return state;
};

export const loadState = (path: string): State => {
  if (existsSync(path)) {
    let state: State & { emb_pack?: EmbPack };
    let rawSlab: Float32Array | undefined;
    try {
      const file = readFileSync(path);
      if (file.length >= 8 && file[0] === MAGIC[0] && file[1] === MAGIC[1] && file[2] === MAGIC[2] && file[3] === MAGIC[3]) {
        const metaLen = file.readUInt32LE(4);
        if (8 + metaLen > file.length) throw new Error('Truncated MN01 cache header');
        state = JSON.parse(gunzipSync(file.subarray(8, 8 + metaLen)).toString('utf8'));
        const slabBytes = file.subarray(8 + metaLen);
        const pack = state.emb_pack;
        if (pack) {
          const expectedBytes = pack.dim * pack.keys.length * 4;
          if (slabBytes.byteLength !== expectedBytes) {
            throw new Error(`MN01 slab length mismatch (${slabBytes.byteLength} != ${expectedBytes})`);
          }
          if (pack.slab_sha256) {
            const actual = createHash('sha256').update(slabBytes).digest('hex');
            if (actual !== pack.slab_sha256) throw new Error('MN01 slab checksum mismatch');
          }
          const aligned = new Uint8Array(slabBytes.byteLength);
          aligned.set(slabBytes);
          rawSlab = new Float32Array(aligned.buffer, 0, pack.dim * pack.keys.length);
        }
      } else {
        state = JSON.parse(gunzipSync(file).toString('utf8'));
      }
      if (state.version === CACHE_VERSION) return migrateState(state, rawSlab);
    } catch (err) {
      throw new Error(`Cache file "${path}" is unreadable or corrupted: ${err instanceof Error ? err.message : String(err)}`);
    }
    log(`Ignoring cache with unknown version: ${path}`);
  }
  return { version: CACHE_VERSION, repos: {}, clusters: {}, star_lists: [] };
};

export const saveState = (state: State, path: string) => {
  // Hybrid MN01 format: gzip only JSON metadata (~3ms) + checksummed raw Float32 embedding slab (~2ms).
  const entries = Object.entries(state.repos);
  const firstDim = entries.find(([, r]) => r.embedding?.length)?.[1].embedding?.length ?? 0;
  const packKeys: string[] = [];
  if (firstDim > 0) {
    for (const [k, repo] of entries) {
      if (repo.embedding?.length === firstDim) packKeys.push(k);
    }
  }
  const flat = firstDim > 0 && packKeys.length > 0 ? new Float32Array(packKeys.length * firstDim) : null;
  const packedRepos: Record<string, unknown> = {};
  let packIdx = 0;
  for (const [k, repo] of entries) {
    const emb = repo.embedding;
    if (emb?.length) {
      const { embedding: _drop, ...rest } = repo;
      if (flat && emb.length === firstDim) {
        flat.set(emb, packIdx * firstDim);
        packIdx += 1;
        packedRepos[k] = rest;
      } else {
        packedRepos[k] = { ...rest, emb_f32: encodeF32(emb) };
      }
    } else {
      packedRepos[k] = repo;
    }
  }
  const slab = flat ? Buffer.from(flat.buffer, flat.byteOffset, flat.byteLength) : Buffer.alloc(0);
  const wire: Record<string, unknown> = { ...state, repos: packedRepos };
  if (flat && packKeys.length > 0) {
    wire.emb_pack = {
      dim: firstDim,
      keys: packKeys,
      slab_sha256: createHash('sha256').update(slab).digest('hex'),
    };
  }
  const metaGz = gzipSync(JSON.stringify(wire), { level: 1 });
  const header = Buffer.allocUnsafe(8);
  MAGIC.copy(header, 0);
  header.writeUInt32LE(metaGz.byteLength, 4);
  atomicWrite(path, Buffer.concat([header, metaGz, slab]));
};

const fingerprint = (repo: Pick<Repo, 'description' | 'topics'>, readmeSha: string) =>
  createHash('md5')
    .update(`${repo.description ?? ''}\x00${[...(repo.topics ?? [])].sort().join(',')}${readmeSha}`)
    .digest('hex');

/** Description + topics fingerprint already stored in caches from before README tracking. */
export const legacyContentHash = (repo: Pick<Repo, 'description' | 'topics'>) => fingerprint(repo, '');

/** Description + topics + README blob id. A README edit retriggers summarize and embed. */
export const contentHash = (repo: Pick<Repo, 'description' | 'topics' | 'readme_sha'>) =>
  fingerprint(repo, `\x00${repo.readme_sha ?? ''}`);

/**
 * Record the content fingerprint. The first successful README lookup adopts the
 * new fingerprint without discarding a summary that was already paid for.
 * A lookup that did not run leaves the previous fingerprint alone.
 */
export const applyContentHash = (repo: Repo, observed: boolean, full: boolean, needsSummary = false): boolean => {
  const legacy = legacyContentHash(repo);
  // Until one lookup succeeds, the old fingerprint stays, even across description edits.
  const tracked = observed || repo.readme_sha !== undefined;
  const digest = tracked ? contentHash(repo) : legacy;
  if (!full && observed && repo.hash === legacy && digest !== legacy) {
    repo.hash = digest;
    return !repo.embedding?.length || (needsSummary && !repo.ai_summary);
  }
  return markForEnrichment(repo, digest, full, needsSummary);
};

const hostAllowlist = (raw: string | undefined): string[] =>
  (raw ?? '').split(',').map((item) => item.trim().toLowerCase()).filter(Boolean);

/** Refuse to send a key to a host the workflow did not name. Local runs stay open for Ollama. */
export const assertAllowedApiHost = (label: string, baseUrl: string, allowlist: string[]) => {
  let url: URL;
  try {
    url = new URL(baseUrl);
  } catch {
    throw new Error(`${label} is not a valid URL`);
  }
  if (url.protocol !== 'https:' || url.username || url.password) {
    throw new Error(`${label} must be https and must not contain credentials`);
  }
  const host = url.hostname.toLowerCase().replace(/\.$/, '');
  if (!allowlist.includes(host)) throw new Error(`${label} host "${host}" is not in ALLOWED_API_HOSTS`);
};

export const checkApiHosts = (
  settings: Pick<Settings, 'embeddingApiKey' | 'embeddingBaseUrl' | 'llmApiKey' | 'llmBaseUrl'>,
  opts: { ci: boolean; allowlist: string[] },
) => {
  if (!opts.ci && opts.allowlist.length === 0) return;
  if (opts.allowlist.length === 0) throw new Error('ALLOWED_API_HOSTS is empty; refusing to send API keys');
  if (settings.embeddingApiKey) assertAllowedApiHost('EMBEDDING_BASE_URL', settings.embeddingBaseUrl, opts.allowlist);
  if (settings.llmApiKey) assertAllowedApiHost('LLM_BASE_URL', settings.llmBaseUrl, opts.allowlist);
};

/**
 * Decide whether a repo needs enrichment, clearing only what is stale.
 * Changed content (or `--full`) drops the summary, tags, and embedding; a repo
 * that merely lost its embedding (a failed batch) keeps its paid summary.
 */
export const markForEnrichment = (repo: Repo, digest: string, full: boolean, needsSummary = false): boolean => {
  const changed = full || repo.hash !== digest;
  if (changed) {
    delete repo.ai_summary;
    delete repo.ai_tags;
    delete repo.embedding;
  }
  repo.hash = digest;
  return changed || !repo.embedding?.length || (needsSummary && !repo.ai_summary);
};

/** Refresh metadata from GitHub; returns keys of repos that need enrichment. */
const fetchStars = async (state: State, settings: Settings, full: boolean): Promise<string[]> => {
  if (!settings.githubToken) throw new Error('GITHUB_TOKEN is not set');
  const gh = github(settings.githubToken);
  const [starred, lists] = await Promise.all([gh.starred(), gh.starLists()]);

  const previous = state.repos;
  const repos: Record<string, Repo> = {};
  const dirty: string[] = [];
  const names = starred.flatMap((meta) => (meta.full_name?.includes('/') ? [meta.full_name] : []));
  let identities: Map<string, string | null> | null = null;
  try {
    identities = await gh.readmeShas(names);
  } catch (err) {
    log('README identities unavailable, hashing description and topics only:', String(err));
  }
  const needsSummary = Boolean(settings.llmApiKey);
  for (const meta of starred) {
    const key = String(meta.id);
    const prior = previous[key];
    const repo = { ...prior, ...meta, star_list_ids: prior?.star_list_ids ?? [] } as Repo;
    const observed = identities?.has(repo.full_name) ?? false;
    if (observed) repo.readme_sha = identities?.get(repo.full_name) ?? null;
    if (applyContentHash(repo, observed, full, needsSummary)) dirty.push(key);
    repos[key] = repo;
  }
  const removed = Object.keys(previous).filter((k) => !(k in repos)).length;
  state.repos = repos;

  // A failed lists request must not wipe memberships; repos keep their previous ones.
  if (lists) {
    const memberOf = new Map<number, string[]>();
    state.star_lists = lists.map((list) => {
      list.repo_ids.forEach((id) => {
        const membership = memberOf.get(id) ?? [];
        if (!membership.includes(list.id)) membership.push(list.id);
        memberOf.set(id, membership);
      });
      return { id: list.id, name: list.name, description: list.description };
    });
    for (const repo of Object.values(repos)) repo.star_list_ids = memberOf.get(repo.id) ?? [];
  }

  log(`Stars: ${starred.length} total, ${dirty.length} need enrichment, ${removed} removed, ${state.star_lists.length} star lists`);
  return dirty;
};

/**
 * README -> LLM summary/tags (if configured) -> embedding, saved per batch so a
 * crash resumes. Both paid steps are optional: with neither key the sync still
 * links repos by topics, star lists, and language.
 */
export const enrich = async (state: State, settings: Settings, keys: string[]): Promise<number> => {
  if (!keys.length) return 0;
  let wantsSummary = Boolean(settings.llmApiKey);
  let wantsEmbedding = Boolean(settings.embeddingApiKey);
  if (!wantsSummary && !wantsEmbedding) {
    log('No LLM or embedding key: repos stay metadata-only and link by topics, lists, and language');
    return 0;
  }
  // Retry only what this tier can actually fill, so a metadata-only run does not
  // re-fetch READMEs for repos it cannot summarize or embed.
  const pending = keys.filter((key) => {
    const repo = state.repos[key];
    return (wantsSummary && !repo.ai_summary) || (wantsEmbedding && !repo.embedding?.length);
  });
  if (!pending.length) return 0;
  const gh = github(settings.githubToken);
  const model = ai(settings);
  let failed = 0;
  let attemptedEmbed = 0;
  let summaryFailed = 0;
  let embedAuthRejected = false;
  for (let start = 0; start < pending.length; start += settings.batchSize) {
    if (!wantsSummary && !wantsEmbedding) break;
    const batch = pending.slice(start, start + settings.batchSize).map((k) => state.repos[k]);
    const readmes = await gh.readmes(
      batch.map((r) => r.full_name),
      settings.readmeMaxLength,
      settings.readmeConcurrency,
    );
    if (wantsSummary) {
      const unsummarized = batch.filter((repo) => !repo.ai_summary);
      await pool(unsummarized, settings.llmConcurrency, async (repo) => {
        const result = await model.summarize(repo, readmes.get(repo.full_name));
        if (result) {
          [repo.ai_summary, repo.ai_tags] = result;
        } else {
          summaryFailed += 1;
        }
      });
      if (model.isLlmAuthRejected()) wantsSummary = false;
    }
    if (wantsEmbedding) {
      const unembedded = batch.filter((repo) => !repo.embedding?.length);
      if (unembedded.length) {
        attemptedEmbed += unembedded.length;
        try {
          const vectors = await model.embed(unembedded.map((r) => embeddingText(r, readmes.get(r.full_name))));
          unembedded.forEach((repo, i) => {
            const vec = vectors[i];
            if (vec?.length) repo.embedding = vec.map((v) => Math.round(v * 1e6) / 1e6);
            else failed += 1;
          });
        } catch (err) {
          failed += unembedded.length;
          if (isAuthError(err)) {
            embedAuthRejected = true;
            wantsEmbedding = false;
            const msg = err instanceof Error ? err.message : String(err);
            log(`::warning::EMBEDDING_API_KEY rejected (${msg}); preserving cached vectors and linking unembedded repos by metadata`);
          } else {
            log(`Embedding batch failed (${unembedded.length} repos):`, String(err));
          }
        }
      }
    }
    saveState(state, settings.cachePath);
    log(`Enriched ${Math.min(start + batch.length, pending.length)}/${pending.length}`);
  }
  if (summaryFailed) log(`${summaryFailed} repos failed to summarize and will be retried next run`);
  if (!embedAuthRejected && wantsEmbedding && attemptedEmbed > 0 && failed === attemptedEmbed) {
    throw new Error('Every embedding batch failed; check EMBEDDING_* settings');
  }
  return failed;
};

/** Group repos by graph community; keep ids, colours, and LLM names stable across runs. */
export const assignClusters = async (
  state: State,
  analysis: Analysis,
  settings: Settings,
  { reset, llmNames }: { reset: boolean; llmNames: boolean },
) => {
  const groups = detectCommunities(
    analysis.repos.map((r) => r.id),
    analysis.edges,
    settings.maxClusters,
  );
  const matched = matchPrevious(groups, reset ? {} : state.clusters, reset ? [] : Object.keys(state.cluster_aliases ?? {}).map(Number));
  const byId = new Map(analysis.repos.map((r) => [r.id, r]));
  const membersOf = groups.map((g) =>
    [...g].map((id) => byId.get(id)!).sort((a, b) => b.stargazers_count - a.stargazers_count || a.full_name.localeCompare(b.full_name)),
  );
  const fallback = tagNames(
    membersOf.map((m) => m.map((r) => normalizeTags(r.ai_tags, r.topics))),
    membersOf.map((m) => m.map((r) => r.language ?? '')),
  );
  const model = llmNames && settings.llmApiKey ? ai(settings) : null;

  const tagsById = new Map<number, string[]>(analysis.repos.map((r) => [r.id, normalizeTags(r.ai_tags, r.topics)]));
  const langById = new Map<number, string>(analysis.repos.map((r) => [r.id, r.language ?? '']));

  const entries: (ClusterInfo & { id: number })[] = new Array(matched.length);
  const tasks = matched.map(([id, prior], i) => ({ i, id, prior }));
  await pool(tasks, model ? settings.llmConcurrency : 1, async ({ i, id, prior }) => {
    let named: [string, string | null, string[]] | null = null;
    if (model) {
      const siblings = fallback.filter((_, j) => j !== i).map(([n]) => n);
      named = prior?.named_by === 'llm' ? [prior.name, prior.description, prior.keywords] : await model.nameCluster(membersOf[i], siblings);
    }
    const [name, description, keywords] = named ?? fallback[i];
    const memberIds = membersOf[i].map((r) => r.id).sort((a, b) => a - b);
    const subclusters = detectSubclusters(
      id,
      memberIds,
      analysis.edges,
      tagsById,
      langById,
      5,
      reset ? undefined : prior?.subclusters,
    );
    entries[i] = {
      id,
      name,
      description,
      keywords: keywords ?? [],
      members: memberIds,
      named_by: named ? 'llm' : 'tags',
      ...(subclusters.length >= 2 ? { subclusters } : {}),
    };
  });
  const clusters = Object.fromEntries(deduplicateNames(entries).map(({ id, ...info }) => [String(id), info]));
  if (reset) delete state.cluster_aliases;
  else state.cluster_aliases = aliasRetired(state.clusters, clusters, state.cluster_aliases);
  state.clusters = clusters;
  state.graph_max_clusters = settings.maxClusters;
  state.graph_group_algo = GROUP_ALGO;
  log(`Grouped ${analysis.repos.length} repos into ${entries.length} clusters (${matched.filter(([, p]) => p).length} reused ids)`);
};

/**
 * Louvain and paid cluster names can stay when the edges and the group count
 * are unchanged. A first LLM naming pass, or `--recluster`, still runs.
 */
export const shouldReuseClusters = (
  edgesReused: boolean,
  state: State,
  maxClusters: number,
  reset: boolean,
  llmNames: boolean,
): boolean =>
  edgesReused &&
  state.graph_max_clusters === maxClusters &&
  state.graph_group_algo === GROUP_ALGO &&
  !reset &&
  !(llmNames && Object.values(state.clusters).some((cluster) => cluster.named_by !== 'llm'));

export interface CacheStats {
  repos: number;
  summarized: number;
  embedded: number;
  embeddingDims: number[];
  clusters: number;
  llmClusters: number;
  starLists: number;
  cachedEdges: number;
}

/** Pure summary of cache health without touching network or disk. */
export const summarizeState = (state: State): CacheStats => {
  const repos = Object.values(state.repos);
  const dims = new Set<number>();
  let summarized = 0;
  let embedded = 0;
  for (const repo of repos) {
    if (repo.ai_summary?.trim()) summarized += 1;
    if (repo.embedding?.length) {
      embedded += 1;
      dims.add(repo.embedding.length);
    }
  }
  const clusters = Object.values(state.clusters);
  return {
    repos: repos.length,
    summarized,
    embedded,
    embeddingDims: [...dims].sort((a, b) => a - b),
    clusters: clusters.length,
    llmClusters: clusters.filter((c) => c.named_by === 'llm').length,
    starLists: state.star_lists.length,
    cachedEdges: state.graph_edges?.length ?? 0,
  };
};

export interface CacheDiagnostics {
  missingSummary: number;
  missingEmbedding: number;
  unclusteredRepos: number;
  isolatedRepos: number;
  avgDegree: number;
  archivedRepos: number;
  withHomepage: number;
  withLicense: number;
}

/** Extended health diagnostics for CLI inspection without touching disk or network. */
export const cacheDiagnostics = (state: State): CacheDiagnostics => {
  const repos = Object.values(state.repos);
  const clustered = new Set<number>();
  for (const cluster of Object.values(state.clusters)) {
    for (const id of cluster.members) clustered.add(id);
  }
  const connected = new Set<number>();
  const edges = state.graph_edges ?? [];
  for (const [s, t] of edges) {
    connected.add(s);
    connected.add(t);
  }
  let missingSummary = 0;
  let missingEmbedding = 0;
  let unclusteredRepos = 0;
  let isolatedRepos = 0;
  let archivedRepos = 0;
  let withHomepage = 0;
  let withLicense = 0;
  for (const repo of repos) {
    if (!repo.ai_summary?.trim()) missingSummary += 1;
    if (!repo.embedding?.length) missingEmbedding += 1;
    if (!clustered.has(repo.id)) unclusteredRepos += 1;
    if (!connected.has(repo.id)) isolatedRepos += 1;
    if (repo.archived) archivedRepos += 1;
    if (repo.homepage) withHomepage += 1;
    if (repo.license) withLicense += 1;
  }
  const avgDegree = repos.length ? Math.round(((edges.length * 2) / repos.length) * 100) / 100 : 0;
  return { missingSummary, missingEmbedding, unclusteredRepos, isolatedRepos, avgDegree, archivedRepos, withHomepage, withLicense };
};

const formatDuration = (ms: number): string => (ms < 1000 ? `${Math.round(ms)}ms` : `${(ms / 1000).toFixed(2)}s`);

const main = async () => {
  const t0 = performance.now();
  const { values, positionals } = parseArgs({
    // Some runners forward a literal `--`; drop it so flags after it still parse.
    args: process.argv.slice(2).filter((arg) => arg !== '--'),
    allowPositionals: true,
    options: {
      full: { type: 'boolean', default: false },
      recluster: { type: 'boolean', default: false },
      'llm-names': { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      'max-clusters': { type: 'string' },
    },
  });
  const command = positionals[0];
  if ((command !== 'sync' && command !== 'export' && command !== 'stats') || positionals.length > 1) {
    console.error('usage: node pipeline/sync.ts <sync|export|stats> [--full] [--recluster] [--llm-names] [--dry-run] [--max-clusters N]');
    process.exit(2);
  }
  const settings = loadSettings();
  if (command === 'stats') {
    const exists = existsSync(settings.cachePath);
    const state = loadState(settings.cachePath);
    const info = summarizeState(state);
    const sizeKB = exists ? Math.round((statSync(settings.cachePath).size / 1024) * 10) / 10 : 0;
    console.log(JSON.stringify({ cachePath: settings.cachePath, exists, sizeKB, ...info, diagnostics: cacheDiagnostics(state) }, null, 2));
    return;
  }
  const dryRun = Boolean(values['dry-run']);
  if (!dryRun) {
    checkApiHosts(settings, { ci: process.env.GITHUB_ACTIONS === 'true', allowlist: hostAllowlist(process.env.ALLOWED_API_HOSTS) });
  }
  if (values['max-clusters'] !== undefined) {
    const parsed = Number.parseInt(values['max-clusters'], 10);
    if (!Number.isFinite(parsed) || parsed < 1 || String(parsed) !== values['max-clusters'].trim()) {
      console.error('--max-clusters must be a positive integer');
      process.exit(2);
    }
    settings.maxClusters = parsed;
  }
  const state = loadState(settings.cachePath);

  let failed = 0;
  if (command === 'sync') {
    const dirty = await fetchStars(state, settings, values.full);
    if (dryRun) {
      const needsSummary = settings.llmApiKey ? dirty.filter((k) => !state.repos[k]?.ai_summary).length : 0;
      const needsEmbed = settings.embeddingApiKey ? dirty.filter((k) => !state.repos[k]?.embedding?.length).length : 0;
      log(`Dry run: ${dirty.length} dirty repos (${needsSummary} need summary, ${needsEmbed} need embedding). No paid APIs called and no files written.`);
      return;
    }
    saveState(state, settings.cachePath);
    let flushing = false;
    const onSignal = (signal: NodeJS.Signals) => {
      if (flushing) return;
      flushing = true;
      log(`Received ${signal}; flushing cache progress before exit…`);
      try {
        saveState(state, settings.cachePath);
      } catch (err) {
        console.error('Cache flush failed:', err instanceof Error ? err.message : err);
      }
      process.exit(signal === 'SIGINT' ? 130 : 143);
    };
    process.once('SIGINT', onSignal);
    process.once('SIGTERM', onSignal);
    try {
      failed = await enrich(state, settings, dirty);
    } finally {
      process.off('SIGINT', onSignal);
      process.off('SIGTERM', onSignal);
    }
  } else if (dryRun) {
    const analysis = analyze(state);
    log(`Dry run export: ${analysis.repos.length} repos, ${analysis.edges.length} edges (reused=${analysis.reused}) in ${formatDuration(performance.now() - t0)}. No files written.`);
    return;
  }
  const tAnalyze = performance.now();
  const analysis = analyze(state);
  const analyzeMs = performance.now() - tAnalyze;
  const llmNames = Boolean(values['llm-names'] || settings.llmClusterNames);
  const reuseClusters = shouldReuseClusters(analysis.reused, state, settings.maxClusters, Boolean(values.recluster), llmNames);
  if (!reuseClusters) {
    await assignClusters(state, analysis, settings, { reset: Boolean(values.recluster), llmNames });
  }
  const layoutChanged = ensureLayout(state, analysis);
  // Persist edges, clusters, subclusters, and layout coordinates BEFORE exporting the static site.
  if (!analysis.reused || !reuseClusters || layoutChanged) saveState(state, settings.cachePath);
  const exported = writeSite(state, analysis, settings.outputDir);
  log('Exported', exported, 'to', settings.outputDir, `(analyze ${formatDuration(analyzeMs)}, total ${formatDuration(performance.now() - t0)})`);
  if (failed) log(`${failed} repos failed to embed and will be retried next run`);
};

if (import.meta.main) {
  main().catch((err) => {
    console.error(err instanceof Error ? err.message : err);
    process.exit(1);
  });
}
