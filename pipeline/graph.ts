/** Similarity scoring, CountSketch IVF + incremental top-K edges, timeline, and site JSON export. */

import { createHash } from 'node:crypto';
import { mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

import { LAYOUT_ALGO_VERSION, META_WEIGHTS, SCORING_WEIGHTS, type EdgeSignals } from '../shared/graph-contract.ts';
import { CLUSTER_COLORS, normalizeTag } from './synonyms.ts';
import { computeLayout, computeLayoutKey } from './layout.ts';
import type { Repo, State } from './sync.ts';

export { CLUSTER_COLORS, normalizeTag, type EdgeSignals };

const META_TOTAL = META_WEIGHTS.tag + META_WEIGHTS.list + META_WEIGHTS.language;
const EDGE_K = 6;
/** Every repo keeps this many neighbours even below the cutoff, so none opens to a single related repo. */
const MIN_NEIGHBOURS = 3;
/** Sets the cutoff: about this many pairs per repo clear it. */
const THRESHOLD_K = 8;
const THRESHOLD_SAMPLE = 200;
const IVF_THRESHOLD = 600;
const SKETCH_DIM = 64;
const IVF_RERANK = 40;
const GRAPH_ALGO = 2;
/** Rebuild from scratch once the library has grown or shrunk this much since tag rarity was measured. */
const TAG_DRIFT = 0.12;
const UNCATEGORIZED_LIST_ID = 'uncategorized';

export type Edge = [number, number, number];
export type AnnotatedEdge = [number, number, number, EdgeSignals];
export interface TagStats {
  total: number;
  counts: Record<string, number>;
}
export interface GraphIndex {
  version: 3;
  dim: number;
  mean_f32?: string;
  /** Tag counts at the last full build. Frozen like the mean so incremental scores stay comparable. */
  tag_stats: TagStats;
  repo_keys: Record<string, string>;
  sample_ids: number[];
  top_k: [number, [number, number][]][];
  threshold: number;
}
export interface Scores {
  n: number;
  score: Float32Array;
}
export interface Analysis {
  repos: Repo[];
  edges: Edge[];
  reused: boolean;
}

export const atomicWrite = (path: string, data: string | Buffer) => {
  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.${process.pid}.tmp`;
  writeFileSync(tmp, data);
  renameSync(tmp, path);
};

export const encodeF32 = (vec: number[] | Float32Array): string => {
  const f32 = vec instanceof Float32Array ? vec : Float32Array.from(vec);
  return Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength).toString('base64');
};

export const decodeF32 = (b64: string): Float32Array => {
  const buf = Buffer.from(b64, 'base64');
  const aligned = new Uint8Array(buf.byteLength);
  aligned.set(buf);
  return new Float32Array(aligned.buffer, 0, Math.floor(aligned.byteLength / 4));
};

export const topCounts = (values: string[], limit: number): string[] => {
  const counts = new Map<string, number>();
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
  return [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, limit).map(([v]) => v);
};

export const normalizeTags = (...sources: (string[] | null | undefined)[]): string[] => {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const src of sources) {
    for (const raw of src ?? []) {
      if (!raw) continue;
      for (const part of /[,/|;，、 ]/.test(raw) ? raw.split(/[,\s/|;，、]+/).filter(Boolean) : [raw]) {
        const tok = normalizeTag(part);
        if (tok && !seen.has(tok)) {
          seen.add(tok);
          out.push(tok);
        }
      }
    }
  }
  return out;
};

export const countTags = (repoTags: string[][]): TagStats => {
  const counts = new Map<string, number>();
  for (const tags of repoTags) for (const tag of tags) counts.set(tag, (counts.get(tag) ?? 0) + 1);
  return { total: repoTags.length, counts: Object.fromEntries(counts) };
};

/** Squared rarity of a tag: 1 when a single repo has it, near 0 when most of the library does. */
const tagRarity = ({ total, counts }: TagStats, tag: string): number => {
  const count = Object.hasOwn(counts, tag) ? counts[tag] : 1;
  const span = Math.log(Math.max(2, total));
  // A tag every repo shares still counts a little, so a tiny or uniform library is not left unlinked.
  return Math.max(0.05, Math.log(Math.max(2, total) / count) / span) ** 2;
};

/** Cosine similarity of two tag lists weighted by rarity, so sharing `ocr` says more than sharing `ai`. */
export const tagOverlap = (left: string[], right: string[], stats: TagStats): number => {
  const inLeft = new Set(left);
  let shared = 0;
  let leftSum = 0;
  let rightSum = 0;
  for (const tag of left) leftSum += tagRarity(stats, tag);
  for (const tag of right) {
    const rarity = tagRarity(stats, tag);
    rightSum += rarity;
    if (inLeft.has(tag)) shared += rarity;
  }
  return shared ? Math.min(1, shared / Math.sqrt(leftSum * rightSum)) : 0;
};

const f32Buf = new Float32Array(1);
const f32 = (v: number) => ((f32Buf[0] = v), f32Buf[0]);

class TopKTable {
  readonly n: number;
  readonly ids: number[];
  readonly idx: Int32Array;
  readonly w: Float32Array;
  readonly len: Int32Array;
  readonly worstW: Float32Array;
  readonly worstId: Int32Array;
  readonly worstSlot: Int32Array;

  constructor(ids: number[]) {
    this.n = ids.length;
    this.ids = ids;
    this.idx = new Int32Array(this.n * EDGE_K);
    this.w = new Float32Array(this.n * EDGE_K);
    this.len = new Int32Array(this.n);
    this.worstW = new Float32Array(this.n);
    this.worstId = new Int32Array(this.n);
    this.worstSlot = new Int32Array(this.n);
  }

  consider(i: number, j: number, w: number): void {
    const count = this.len[i];
    const base = i * EDGE_K;
    // Deduplicate in place so repeated insertions (IVF sample overlap or incremental updates) never occupy multiple slots.
    for (let k = 0; k < count; k += 1) {
      if (this.idx[base + k] === j) {
        if (w > this.w[base + k]) {
          this.w[base + k] = w;
          if (count === EDGE_K) this.refreshWorst(i);
        }
        return;
      }
    }
    if (count < EDGE_K) {
      this.idx[base + count] = j;
      this.w[base + count] = w;
      if (++this.len[i] === EDGE_K) this.refreshWorst(i);
      return;
    }
    const jId = this.ids[j];
    if (w < this.worstW[i] || (w === this.worstW[i] && jId > this.worstId[i])) return;
    const slot = base + this.worstSlot[i];
    this.idx[slot] = j;
    this.w[slot] = w;
    this.refreshWorst(i);
  }

  private refreshWorst(i: number): void {
    const base = i * EDGE_K;
    let ws = 0;
    let ww = this.w[base];
    let wid = this.ids[this.idx[base]];
    for (let k = 1; k < EDGE_K; k += 1) {
      const cw = this.w[base + k];
      const cid = this.ids[this.idx[base + k]];
      if (cw < ww || (cw === ww && cid > wid)) [ws, ww, wid] = [k, cw, cid];
    }
    this.worstSlot[i] = ws;
    this.worstW[i] = ww;
    this.worstId[i] = wid;
  }

  toEdges(threshold: number): Edge[] {
    const ids = this.ids;
    const pairs = new Map<string, Edge>();
    const order = new Int32Array(EDGE_K);
    for (let i = 0; i < this.n; i += 1) {
      const count = this.len[i];
      if (!count) continue;
      const base = i * EDGE_K;
      for (let k = 0; k < count; k += 1) order[k] = k;
      for (let a = 1; a < count; a += 1) {
        const ka = order[a];
        const wa = this.w[base + ka];
        const ida = ids[this.idx[base + ka]];
        let b = a - 1;
        while (b >= 0 && (this.w[base + order[b]] < wa || (this.w[base + order[b]] === wa && ids[this.idx[base + order[b]]] > ida))) {
          order[b + 1] = order[b--];
        }
        order[b + 1] = ka;
      }
      for (let rank = 0; rank < count; rank += 1) {
        const slot = base + order[rank];
        const w = this.w[slot];
        if (w <= 0 || (w < threshold && rank >= MIN_NEIGHBOURS)) break;
        const j = this.idx[slot];
        const [s, t] = ids[i] < ids[j] ? [ids[i], ids[j]] : [ids[j], ids[i]];
        pairs.set(`${s}:${t}`, [s, t, Math.round(w * 1e4) / 1e4]);
      }
    }
    return [...pairs.values()].sort((a, b) => b[2] - a[2]);
  }

  export(): [number, [number, number][]][] {
    return Array.from({ length: this.n }, (_, i) => {
      const base = i * EDGE_K;
      const row: [number, number][] = Array.from({ length: this.len[i] }, (_, k) => [this.ids[this.idx[base + k]], this.w[base + k]]);
      return [this.ids[i], row];
    });
  }
}

const prepare = (repos: Repo[], overrideMean?: Float32Array, frozenTags?: TagStats) => {
  const n = repos.length;
  const dim = repos.find((r) => r.embedding?.length)?.embedding?.length ?? 0;
  const unit = new Float32Array(n * dim);
  const mean = new Float32Array(dim);
  const embedded = new Uint8Array(n);
  let count = 0;
  let mismatched = 0;
  for (let i = 0; i < n; i += 1) {
    const vec = repos[i].embedding;
    if (!vec?.length) continue;
    let valid = vec.length === dim;
    for (let d = 0; valid && d < dim; d += 1) if (!Number.isFinite(vec[d])) valid = false;
    if (!valid) {
      mismatched += 1;
      continue;
    }
    embedded[i] = 1;
    count += 1;
  }
  if (mismatched > 0) console.warn(new Date().toISOString(), `Skipping ${mismatched} repos with mismatched/invalid embedding vectors (expected dim ${dim}); run with --full after changing EMBEDDING_MODEL`);
  const div = count || 1;
  for (let i = 0; i < n; i += 1) {
    if (!embedded[i]) continue;
    const vec = repos[i].embedding!;
    let sum = 0;
    for (let d = 0; d < dim; d += 1) {
      const v = Math.fround(vec[d]);
      sum += v * v;
    }
    const norm = Math.sqrt(sum) || 1;
    const off = i * dim;
    for (let d = 0; d < dim; d += 1) mean[d] += (unit[off + d] = Math.fround(vec[d]) / norm) / div;
  }
  const center = overrideMean?.length === dim ? overrideMean : mean;
  for (let i = 0; i < n; i += 1) {
    if (!embedded[i]) continue;
    const off = i * dim;
    let norm = 0;
    for (let d = 0; d < dim; d += 1) {
      const v = (unit[off + d] -= center[d]);
      norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    for (let d = 0; d < dim; d += 1) unit[off + d] /= norm;
  }

  const tagDict = new Map<string, number>();
  const langDict = new Map<string, number>();
  const listDict = new Map<string, number>();
  const tagStart = new Int32Array(n);
  const tagLen = new Int32Array(n);
  const tagBloom = new BigUint64Array(n);
  const langId = new Int32Array(n).fill(-1);
  const listMask = new BigUint64Array(n);
  const overflowLists: (Set<string> | null)[] = new Array(n).fill(null);
  const maxMeta = new Float32Array(n);
  const normTagsPerRepo: string[][] = new Array(n);
  const flatTags: number[] = [];

  for (let i = 0; i < n; i += 1) normTagsPerRepo[i] = normalizeTags(repos[i].ai_tags, repos[i].topics);
  const tagStats = frozenTags ?? countTags(normTagsPerRepo);
  const rarity: number[] = [];
  const raritySum = new Float64Array(n);

  for (let i = 0; i < n; i += 1) {
    const repo = repos[i];
    const tags = normTagsPerRepo[i];
    tagStart[i] = flatTags.length;
    tagLen[i] = tags.length;
    let bloom = 0n;
    if (tags.length) {
      const ids = tags.map((tag) => {
        let tid = tagDict.get(tag);
        if (tid === undefined) {
          tagDict.set(tag, (tid = tagDict.size));
          rarity.push(tagRarity(tagStats, tag));
        }
        raritySum[i] += rarity[tid];
        bloom |= 1n << BigInt(tid & 63);
        return tid;
      });
      ids.sort((a, b) => a - b);
      for (const id of ids) flatTags.push(id);
    }
    tagBloom[i] = bloom;
    if (repo.language) {
      let lid = langDict.get(repo.language);
      if (lid === undefined) langDict.set(repo.language, (lid = langDict.size));
      langId[i] = lid;
    }
    let mask = 0n;
    for (const list of repo.star_list_ids) {
      let bit = listDict.get(list);
      if (bit === undefined) listDict.set(list, (bit = listDict.size));
      if (bit < 64) mask |= 1n << BigInt(bit);
      else (overflowLists[i] ??= new Set()).add(list);
    }
    listMask[i] = mask;
    const cap = (tags.length ? SCORING_WEIGHTS.tag : 0) + (repo.star_list_ids.length ? SCORING_WEIGHTS.list : 0);
    maxMeta[i] = embedded[i] ? cap : 1;
  }
  const tagIds = Uint32Array.from(flatTags);

  const intTagOverlap = (i: number, j: number): number => {
    const li = tagLen[i];
    const lj = tagLen[j];
    if (!li || !lj || (tagBloom[i] & tagBloom[j]) === 0n) return 0;
    let a = tagStart[i];
    let b = tagStart[j];
    const aEnd = a + li;
    const bEnd = b + lj;
    let shared = 0;
    while (a < aEnd && b < bEnd) {
      const va = tagIds[a];
      const vb = tagIds[b];
      if (va === vb) {
        shared += rarity[va];
        a += 1;
        b += 1;
      } else if (va < vb) a += 1;
      else b += 1;
    }
    return shared ? Math.min(1, shared / Math.sqrt(raritySum[i] * raritySum[j])) : 0;
  };

  const combine = (i: number, j: number, dot: number) => {
    let sharedList = (listMask[i] & listMask[j]) !== 0n ? 1 : 0;
    if (!sharedList && overflowLists[i] && overflowLists[j]) {
      for (const id of overflowLists[i]!) if (overflowLists[j]!.has(id)) { sharedList = 1; break; }
    }
    const tags = intTagOverlap(i, j);
    if (embedded[i] === 1 && embedded[j] === 1) {
      return f32(Math.min(1, SCORING_WEIGHTS.semantic * Math.max(0, dot) + SCORING_WEIGHTS.tag * tags + SCORING_WEIGHTS.list * sharedList));
    }
    const sameLanguage = +(langId[i] >= 0 && langId[i] === langId[j]);
    return f32(Math.min(1, (META_WEIGHTS.tag * tags + META_WEIGHTS.list * sharedList + META_WEIGHTS.language * sameLanguage) / META_TOTAL));
  };

  return { n, dim, embCount: count, unit, mean, embedded, maxMeta, normTagsPerRepo, tagStats, combine };
};

const cosine = (unit: Float32Array, dim: number, i: number, j: number): number => {
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  let a = i * dim;
  let b = j * dim;
  const end4 = a + (dim & ~3);
  while (a < end4) {
    s0 += unit[a] * unit[b];
    s1 += unit[a + 1] * unit[b + 1];
    s2 += unit[a + 2] * unit[b + 2];
    s3 += unit[a + 3] * unit[b + 3];
    a += 4;
    b += 4;
  }
  let dot = s0 + s1 + s2 + s3;
  const end = i * dim + dim;
  while (a < end) dot += unit[a++] * unit[b++];
  return dot;
};

export const forEachPair = (unit: Float32Array, dim: number, n: number, visit: (i: number, j: number, dot: number) => void): void => {
  let i = 0;
  for (; i + 4 <= n; i += 4) {
    const a0 = i * dim, a1 = a0 + dim, a2 = a1 + dim, a3 = a2 + dim;
    for (let j = i + 4; j < n; j += 1) {
      const b = j * dim;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (let d = 0; d < dim; d += 1) {
        const v = unit[b + d];
        s0 += unit[a0 + d] * v;
        s1 += unit[a1 + d] * v;
        s2 += unit[a2 + d] * v;
        s3 += unit[a3 + d] * v;
      }
      visit(i, j, s0);
      visit(i + 1, j, s1);
      visit(i + 2, j, s2);
      visit(i + 3, j, s3);
    }
    for (let r = i; r < i + 4; r += 1) for (let j = r + 1; j < i + 4; j += 1) visit(r, j, cosine(unit, dim, r, j));
  }
  for (; i < n; i += 1) for (let j = i + 1; j < n; j += 1) visit(i, j, cosine(unit, dim, i, j));
};

export const scorePairs = (repos: Repo[]): Scores => {
  const { n, dim, unit, combine } = prepare(repos);
  const score = new Float32Array(n * n);
  for (let i = 0; i < n; i += 1) score[i * n + i] = -1;
  forEachPair(unit, dim, n, (i, j, dot) => {
    const w = combine(i, j, dot);
    score[i * n + j] = score[j * n + i] = w;
  });
  return { n, score };
};

const thresholdFromUpper = (upper: number[], m: number): number => {
  if (m < 3) return 0.5;
  const sorted = [...upper].sort((a, b) => a - b);
  const q = Math.max(0.05, Math.min(0.98, 1 - Math.max(1, Math.min(THRESHOLD_K, m - 1)) / (m - 1)));
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (pos - lo);
};

export const adaptiveThreshold = ({ n, score }: Scores, sample = THRESHOLD_SAMPLE): number => {
  const m = Math.min(n, sample);
  const upper: number[] = [];
  for (let i = 0; i < m; i += 1) for (let j = i + 1; j < m; j += 1) upper.push(score[i * n + j]);
  return thresholdFromUpper(upper, m);
};

export const buildEdges = (ids: number[], scores: Scores): Edge[] => {
  if (ids.length < 2) return [];
  const table = new TopKTable(ids);
  for (let i = 0; i < scores.n; i += 1) {
    const base = i * scores.n;
    for (let j = 0; j < scores.n; j += 1) if (j !== i) table.consider(i, j, scores.score[base + j]);
  }
  return table.toEdges(adaptiveThreshold(scores));
};

const sampleUpper = (m: number, dim: number, unit: Float32Array, embedded: Uint8Array, combine: (i: number, j: number, dot: number) => number, table?: TopKTable): number[] => {
  const upper: number[] = [];
  for (let i = 0; i < m; i += 1) {
    const embI = dim > 0 && embedded[i] === 1;
    for (let j = i + 1; j < m; j += 1) {
      const w = combine(i, j, embI && embedded[j] === 1 ? cosine(unit, dim, i, j) : 0);
      upper.push(w);
      if (table) {
        table.consider(i, j, w);
        table.consider(j, i, w);
      }
    }
  }
  return upper;
};

const buildPostings = (repos: Repo[], normTags: string[][], includeLang: boolean) => {
  const index = new Map<string, number[]>();
  const keys = repos.map((repo, i) => [
    ...normTags[i].map((tag) => 't:' + tag),
    ...new Set(repo.star_list_ids.map((list) => 'l:' + list)),
    ...(includeLang && repo.language ? ['g:' + repo.language] : []),
  ]);
  keys.forEach((row, i) => {
    for (const k of row) {
      const p = index.get(k);
      if (p) p.push(i);
      else index.set(k, [i]);
    }
  });
  return { keys, index };
};

const dot64 = (a: Float32Array, aOff: number, b: Float32Array, bOff: number): number => {
  let d = 0;
  for (let k = 0; k < SKETCH_DIM; k += 1) d += a[aOff + k] * b[bOff + k];
  return d;
};

const linkReposIvf = (
  repos: Repo[],
  n: number,
  dim: number,
  unit: Float32Array,
  embedded: Uint8Array,
  normTags: string[][],
  combine: (i: number, j: number, dot: number) => number,
  table: TopKTable,
): void => {
  const bucketOf = new Uint8Array(dim);
  const signOf = new Int8Array(dim);
  let seed = 0x9e3779b9;
  const nextInt = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
  for (let d = 0; d < dim; d += 1) {
    bucketOf[d] = nextInt() & (SKETCH_DIM - 1);
    signOf[d] = nextInt() & 1 ? 1 : -1;
  }

  const sketch = new Float32Array(n * SKETCH_DIM);
  const embIds: number[] = [];
  for (let i = 0; i < n; i += 1) {
    if (!embedded[i]) continue;
    embIds.push(i);
    const uOff = i * dim, sOff = i * SKETCH_DIM;
    for (let d = 0; d < dim; d += 1) sketch[sOff + bucketOf[d]] += unit[uOff + d] * signOf[d];
    const inv = 1 / (Math.sqrt(dot64(sketch, sOff, sketch, sOff)) || 1);
    for (let k = 0; k < SKETCH_DIM; k += 1) sketch[sOff + k] *= inv;
  }

  const K = Math.min(64, Math.max(16, Math.round(Math.sqrt(embIds.length))));
  const centroids = new Float32Array(K * SKETCH_DIM);
  const stride = Math.max(1, Math.floor(embIds.length / K));
  for (let c = 0; c < K; c += 1) {
    const src = embIds[(c * stride) % embIds.length] * SKETCH_DIM;
    centroids.set(sketch.subarray(src, src + SKETCH_DIM), c * SKETCH_DIM);
  }
  const assign = new Int32Array(n).fill(-1);
  const nextC = new Float32Array(K * SKETCH_DIM);
  for (let iter = 0; iter < 3; iter += 1) {
    nextC.fill(0);
    for (const i of embIds) {
      const sOff = i * SKETCH_DIM;
      let bestC = 0, bestDot = -2;
      for (let c = 0; c < K; c += 1) {
        const d = dot64(sketch, sOff, centroids, c * SKETCH_DIM);
        if (d > bestDot) [bestDot, bestC] = [d, c];
      }
      assign[i] = bestC;
      const cOff = bestC * SKETCH_DIM;
      for (let k = 0; k < SKETCH_DIM; k += 1) nextC[cOff + k] += sketch[sOff + k];
    }
    for (let c = 0; c < K; c += 1) {
      const cOff = c * SKETCH_DIM;
      const norm = dot64(nextC, cOff, nextC, cOff);
      if (norm > 0) {
        const inv = 1 / Math.sqrt(norm);
        for (let k = 0; k < SKETCH_DIM; k += 1) centroids[cOff + k] = nextC[cOff + k] * inv;
      }
    }
  }

  const buckets: number[][] = Array.from({ length: K }, () => []);
  for (const i of embIds) buckets[assign[i]].push(i);
  const meta = buildPostings(repos, normTags, true);

  const nprobe = Math.min(K, 5);
  const probeIdx = new Int32Array(nprobe);
  const probeDot = new Float32Array(nprobe);
  const topCand = new Int32Array(IVF_RERANK);
  const topScore = new Float32Array(IVF_RERANK);
  const stamp = new Int32Array(n);
  const evalPairs = new Set<number>();
  let curStamp = 0;

  for (let i = 0; i < n; i += 1) {
    stamp[i] = ++curStamp;
    const embI = embedded[i] === 1;
    // Unembedded nodes use exact metadata candidate evaluation (tags, lists, language) so mixed graphs never isolate them.
    if (!embI) {
      for (const key of meta.keys[i]) {
        for (const j of meta.index.get(key)!) {
          if (stamp[j] === curStamp) continue;
          stamp[j] = curStamp;
          const pk = (i < j ? i : j) * n + (i < j ? j : i);
          if (evalPairs.has(pk)) continue;
          evalPairs.add(pk);
          const w = combine(i, j, 0);
          table.consider(i, j, w);
          table.consider(j, i, w);
        }
      }
      continue;
    }
    let topLen = 0, worstSlot = 0, worstVal = Infinity;
    const pushCand = (j: number, approx: number) => {
      if (topLen < IVF_RERANK) {
        topCand[topLen] = j;
        topScore[topLen] = approx;
        if (approx < worstVal) [worstVal, worstSlot] = [approx, topLen];
        topLen += 1;
        return;
      }
      if (approx <= worstVal) return;
      topCand[worstSlot] = j;
      topScore[worstSlot] = approx;
      worstSlot = 0;
      worstVal = topScore[0];
      for (let k = 1; k < IVF_RERANK; k += 1) if (topScore[k] < worstVal) [worstVal, worstSlot] = [topScore[k], k];
    };

    const sOff = i * SKETCH_DIM;
    probeDot.fill(-2);
    for (let c = 0; c < K; c += 1) {
      const d = dot64(sketch, sOff, centroids, c * SKETCH_DIM);
      if (d > probeDot[nprobe - 1]) {
        let p = nprobe - 1;
        while (p > 0 && d > probeDot[p - 1]) {
          probeDot[p] = probeDot[p - 1];
          probeIdx[p] = probeIdx[p - 1];
          p -= 1;
        }
        probeDot[p] = d;
        probeIdx[p] = c;
      }
    }
    for (let p = 0; p < nprobe; p += 1) {
      for (const j of buckets[probeIdx[p]]) {
        if (stamp[j] === curStamp) continue;
        stamp[j] = curStamp;
        pushCand(j, dot64(sketch, sOff, sketch, j * SKETCH_DIM));
      }
    }
    for (const key of meta.keys[i]) {
      if (key.startsWith('g:')) continue;
      const posting = meta.index.get(key)!;
      if (posting.length > 160) continue;
      for (const j of posting) {
        if (stamp[j] === curStamp) continue;
        stamp[j] = curStamp;
        pushCand(j, embedded[j] === 1 ? dot64(sketch, sOff, sketch, j * SKETCH_DIM) + 0.15 : 0.25);
      }
    }
    for (let c = 0; c < topLen; c += 1) {
      const j = topCand[c];
      const pk = (i < j ? i : j) * n + (i < j ? j : i);
      if (evalPairs.has(pk)) continue;
      evalPairs.add(pk);
      const w = combine(i, j, embedded[j] === 1 ? cosine(unit, dim, i, j) : 0);
      table.consider(i, j, w);
      table.consider(j, i, w);
    }
  }
};

const FNV = 0x01000193;
const repoKey = (repo: Repo): string => {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  const mix = (s: string) => {
    for (let i = 0; i < s.length; i += 1) {
      const c = s.charCodeAt(i);
      h1 = Math.imul(h1 ^ c, FNV);
      h2 = Math.imul((h2 ^ c) + i, 0x85ebca6b);
    }
  };
  const lang = repo.language || '';
  mix(`${repo.id}\0${lang.length}:${lang}`);
  const lists = [...(repo.star_list_ids ?? [])].sort();
  mix(`\0L${lists.length}`);
  for (const l of lists) mix(`\0${l.length}:${l}`);
  const tags = normalizeTags(repo.ai_tags, repo.topics).slice().sort();
  mix(`\0T${tags.length}`);
  for (const tag of tags) mix(`\0${tag.length}:${tag}`);
  const emb = repo.embedding;
  const len = emb?.length ?? 0;
  h1 = Math.imul(h1 ^ len, FNV);
  h2 = Math.imul(h2 ^ len, 0x85ebca6b);
  if (len > 0) {
    const f32Arr = emb instanceof Float32Array ? emb : Float32Array.from(emb!, (v) => (v === 0 ? 0 : v));
    const u32 = new Uint32Array(f32Arr.buffer, f32Arr.byteOffset, len);
    for (let d = 0; d < len; d += 1) {
      const w = u32[d] === 0x80000000 ? 0 : u32[d];
      h1 = Math.imul(h1 ^ w, FNV);
      h2 = Math.imul((h2 ^ w) + d, 0x85ebca6b);
    }
  }
  return `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
};

const linkRepos = (repos: Repo[], repoKeys: Record<string, string>): { edges: Edge[]; index: GraphIndex } => {
  const { n, dim, embCount, unit, mean, embedded, maxMeta, normTagsPerRepo, tagStats, combine } = prepare(repos);
  const ids = repos.map((r) => r.id);
  const table = new TopKTable(ids);
  const m = Math.min(n, THRESHOLD_SAMPLE);
  let upper: number[];

  const meta = dim === 0 ? buildPostings(repos, normTagsPerRepo, true) : null;
  const usePostings = meta && [...meta.index.values()].reduce((s, p) => s + p.length ** 2, 0) < n ** 2 / 4;
  if (usePostings && meta) {
    upper = sampleUpper(m, 0, unit, embedded, combine);
    for (let i = 0; i < n; i += 1) {
      const cands = new Set<number>();
      for (const k of meta.keys[i]) for (const j of meta.index.get(k)!) if (j > i) cands.add(j);
      for (const j of cands) {
        const w = combine(i, j, 0);
        table.consider(i, j, w);
        table.consider(j, i, w);
      }
    }
  } else if (n > IVF_THRESHOLD && dim > 0 && embCount > IVF_THRESHOLD && embCount >= n * 0.5) {
    upper = sampleUpper(m, dim, unit, embedded, combine, table);
    linkReposIvf(repos, n, dim, unit, embedded, normTagsPerRepo, combine, table);
  } else {
    upper = [];
    forEachPair(unit, dim, n, (i, j, dot) => {
      if (j < m) {
        const w = combine(i, j, dot);
        upper.push(w);
        table.consider(i, j, w);
        table.consider(j, i, w);
        return;
      }
      // Only prune when BOTH endpoints have embeddings; otherwise combine divides metadata by META_TOTAL (up to 1.0).
      if (embedded[i] === 1 && embedded[j] === 1 && table.len[i] === EDGE_K && table.len[j] === EDGE_K) {
        const cap = f32(Math.min(1, SCORING_WEIGHTS.semantic * Math.max(0, dot) + Math.min(maxMeta[i], maxMeta[j])));
        if (cap < Math.min(table.worstW[i], table.worstW[j])) return;
      }
      const w = combine(i, j, dot);
      table.consider(i, j, w);
      table.consider(j, i, w);
    });
  }
  const threshold = thresholdFromUpper(upper, m);
  return {
    edges: table.toEdges(threshold),
    index: {
      version: 3,
      dim,
      ...(dim > 0 ? { mean_f32: encodeF32(mean) } : {}),
      tag_stats: tagStats,
      repo_keys: repoKeys,
      sample_ids: ids.slice(0, m),
      top_k: table.export(),
      threshold,
    },
  };
};

const linkReposIncremental = (repos: Repo[], repoKeys: Record<string, string>, prev: GraphIndex): { edges: Edge[]; index: GraphIndex } | null => {
  const n = repos.length;
  const firstDim = repos.find((r) => r.embedding?.length)?.embedding?.length ?? 0;
  if (prev.version !== 3 || n < 2 || firstDim !== prev.dim) return null;
  if (Math.abs(n - prev.tag_stats.total) > Math.max(8, prev.tag_stats.total * TAG_DRIFT)) return null;

  const ids = repos.map((r) => r.id);
  const idToIdx = new Map(repos.map((r, i) => [r.id, i]));
  const dirty = new Set<number>();
  const changedIds = new Set<number>();
  for (let i = 0; i < n; i += 1) {
    if (prev.repo_keys[String(repos[i].id)] !== repoKeys[String(repos[i].id)]) {
      dirty.add(i);
      changedIds.add(repos[i].id);
    }
  }
  const removedIds = new Set(Object.keys(prev.repo_keys).map(Number).filter((id) => !idToIdx.has(id)));
  const prevTop = new Map(prev.top_k);
  for (let i = 0; i < n; i += 1) {
    if (dirty.has(i)) continue;
    const row = prevTop.get(repos[i].id);
    if (!row || row.some(([nid]) => removedIds.has(nid) || changedIds.has(nid))) dirty.add(i);
  }
  if (dirty.size > Math.max(32, Math.floor(n * 0.12))) return null;

  const prevMean = firstDim > 0 && prev.mean_f32 ? decodeF32(prev.mean_f32) : undefined;
  const { dim, unit, mean, embedded, combine } = prepare(repos, prevMean, prev.tag_stats);
  if (dim > 0 && prevMean?.length === dim) {
    let driftSq = 0;
    for (let d = 0; d < dim; d += 1) driftSq += (mean[d] - prevMean[d]) ** 2;
    if (driftSq > 0.005 * 0.005) return null;
  }

  const table = new TopKTable(ids);
  for (let i = 0; i < n; i += 1) {
    if (dirty.has(i)) continue;
    for (const [nid, w] of prevTop.get(repos[i].id) ?? []) {
      const j = idToIdx.get(nid);
      if (j !== undefined && j !== i) table.consider(i, j, w);
    }
  }
  for (const d of dirty) {
    const embD = embedded[d] === 1;
    for (let j = 0; j < n; j += 1) {
      if (j === d || (dirty.has(j) && j < d)) continue;
      const w = combine(d, j, embD && embedded[j] === 1 ? cosine(unit, dim, d, j) : 0);
      table.consider(d, j, w);
      table.consider(j, d, w);
    }
  }

  const m = Math.min(n, THRESHOLD_SAMPLE);
  const sampleIds = ids.slice(0, m);
  const prevSample = prev.sample_ids ?? [];
  const sampleOrderChanged = prevSample.length !== sampleIds.length || sampleIds.some((id, idx) => prevSample[idx] !== id);
  const sampleDirty = sampleOrderChanged || removedIds.size > 0 || [...dirty].some((d) => d < m);
  const threshold = sampleDirty ? thresholdFromUpper(sampleUpper(m, dim, unit, embedded, combine), m) : prev.threshold;
  return {
    edges: table.toEdges(threshold),
    index: {
      version: 3,
      dim,
      ...(dim > 0 && prev.mean_f32 ? { mean_f32: prev.mean_f32 } : {}),
      tag_stats: prev.tag_stats,
      repo_keys: repoKeys,
      sample_ids: sampleIds,
      top_k: table.export(),
      threshold,
    },
  };
};

export const buildTimeline = (repos: Repo[]) => {
  const months = new Map<string, Repo[]>();
  for (const r of repos.filter((x) => x.starred_at).sort((a, b) => a.starred_at!.localeCompare(b.starred_at!))) {
    const key = r.starred_at!.slice(0, 7);
    const list = months.get(key);
    if (list) list.push(r);
    else months.set(key, [r]);
  }
  return [...months.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([date, items]) => ({
    date,
    count: items.length,
    repos: items.slice(0, 20).map((r) => r.full_name),
    top_languages: topCounts(items.flatMap((r) => (r.language ? [r.language] : [])), 3),
    top_topics: topCounts(items.flatMap((r) => r.topics ?? []), 5),
  }));
};

export const graphKey = (repos: Repo[], precomputed?: Record<string, string>): string => {
  const hash = createHash('sha256');
  hash.update([GRAPH_ALGO, EDGE_K, THRESHOLD_SAMPLE, MIN_NEIGHBOURS, THRESHOLD_K, ...Object.values(SCORING_WEIGHTS), ...Object.values(META_WEIGHTS)].join('\0'));
  for (const repo of repos) {
    hash.update('\n');
    hash.update(precomputed?.[String(repo.id)] ?? repoKey(repo));
  }
  return hash.digest('hex');
};

export const analyze = (state: State): Analysis => {
  const repos = Object.values(state.repos).sort((a, b) => (b.starred_at ?? '').localeCompare(a.starred_at ?? ''));
  if (repos.length < 2) {
    state.graph_key = graphKey(repos);
    state.graph_edges = [];
    delete state.graph_index;
    return { repos, edges: [], reused: false };
  }
  const repoKeys: Record<string, string> = {};
  for (const repo of repos) repoKeys[String(repo.id)] = repoKey(repo);
  const key = graphKey(repos, repoKeys);
  if (state.graph_key === key && state.graph_edges) return { repos, edges: state.graph_edges, reused: true };
  const built = (state.graph_index && linkReposIncremental(repos, repoKeys, state.graph_index)) || linkRepos(repos, repoKeys);
  state.graph_key = key;
  state.graph_edges = built.edges;
  state.graph_index = built.index;
  return { repos, edges: built.edges, reused: false };
};

const round2 = (v: number): number => Math.round(v * 100) / 100;

/**
 * Compute explainable per-signal contributions (`sem`, `tag`, `list`, `lang`, `mode`)
 * for every exported graph edge using the SAME `fixedMean` baseline as `linkReposIncremental`
 * so incremental syncs never cause semantic signal drift.
 */
export const annotateEdgeSignals = (
  repos: readonly Repo[],
  edges: readonly Edge[],
  fixedMean?: Float32Array,
  fixedTags?: TagStats,
): AnnotatedEdge[] => {
  if (!edges.length) return [];
  const { dim, unit, embedded, normTagsPerRepo, tagStats } = prepare(repos as Repo[], fixedMean, fixedTags);
  const indexById = new Map<number, number>();
  const listSets: Set<string>[] = [];
  const langs: string[] = [];

  for (let i = 0; i < repos.length; i += 1) {
    const r = repos[i];
    indexById.set(r.id, i);
    listSets.push(new Set(r.star_list_ids.filter((id) => id !== UNCATEGORIZED_LIST_ID)));
    langs.push(r.language?.trim().toLowerCase() ?? '');
  }

  return edges.map(([s, t, w]) => {
    const i = indexById.get(s);
    const j = indexById.get(t);
    if (i === undefined || j === undefined) return [s, t, w, {}];

    const hasBothEmb = dim > 0 && embedded[i] === 1 && embedded[j] === 1;
    const signals: EdgeSignals = { mode: hasBothEmb ? 'hybrid' : 'meta' };
    if (hasBothEmb) {
      const sem = round2(Math.max(0, cosine(unit, dim, i, j)));
      if (sem > 0) signals.sem = sem;
    }
    const tag = round2(tagOverlap(normTagsPerRepo[i], normTagsPerRepo[j], tagStats));
    if (tag > 0) signals.tag = tag;

    let sharedList = 0;
    for (const lid of listSets[i]) {
      if (listSets[j].has(lid)) {
        sharedList = 1;
        break;
      }
    }
    if (sharedList) signals.list = 1;

    if (langs[i] && langs[i] === langs[j]) signals.lang = 1;

    return [s, t, w, signals];
  });
};

/**
 * Staged incremental layout step: computes and caches `state.layout_coords` + `state.layout_key`
 * BEFORE `saveState()`. Returns `true` iff layout was recomputed (0 ticks & 0 drift when unchanged!).
 */
export const ensureLayout = (state: State, analysis: Analysis): boolean => {
  const { repos, edges } = analysis;
  const clusterOf = new Map<number, number>();
  for (const [cid, info] of Object.entries(state.clusters)) {
    for (const m of info.members) clusterOf.set(m, Number(cid));
  }
  const layoutInputs = repos.map((r) => ({
    id: r.id,
    cluster_id: clusterOf.get(r.id) ?? null,
    stargazers_count: r.stargazers_count,
  }));
  const key = computeLayoutKey(layoutInputs, edges);
  // Coordinates from an older layout would hold the new forces in the old arrangement.
  const existing = state.layout_algo === LAYOUT_ALGO_VERSION ? state.layout_coords : undefined;
  const allPresent = Boolean(
    existing &&
      layoutInputs.every((n) => {
        const p = existing[String(n.id)];
        return Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]);
      }),
  );
  if (state.layout_key === key && allPresent) {
    return false;
  }
  const clusterIds = Object.keys(state.clusters).map(Number);
  state.layout_coords = computeLayout(layoutInputs, edges, clusterIds, existing);
  state.layout_key = key;
  state.layout_algo = LAYOUT_ALGO_VERSION;
  return true;
};

export const writeSite = (state: State, analysis: Analysis, outputDir: string) => {
  const { repos, edges } = analysis;
  // Ensure layout coordinates exist even when writeSite() is called directly in tests
  ensureLayout(state, analysis);
  const layoutCoords = state.layout_coords ?? {};

  const clusterOf = new Map<number, number>();
  const subclusterOf = new Map<number, string>();
  for (const [cid, info] of Object.entries(state.clusters)) {
    for (const m of info.members) clusterOf.set(m, Number(cid));
    for (const sub of info.subclusters ?? []) {
      for (const m of sub.members) subclusterOf.set(m, sub.id);
    }
  }

  const clusterCounts = new Map<number, number>();
  const listCounts = new Map<string, number>();
  let uncategorized = 0;
  for (const repo of repos) {
    const cid = clusterOf.get(repo.id);
    if (cid !== undefined) clusterCounts.set(cid, (clusterCounts.get(cid) ?? 0) + 1);
    if (!repo.star_list_ids.length) uncategorized += 1;
    else for (const id of new Set(repo.star_list_ids)) listCounts.set(id, (listCounts.get(id) ?? 0) + 1);
  }

  const clusters = Object.entries(state.clusters)
    .map(([cid, info]) => {
      const subs = (info.subclusters ?? [])
        .map((sub) => ({
          id: sub.id,
          name: sub.name,
          keywords: sub.keywords,
          repo_count: sub.members.filter((m) => state.repos[String(m)]).length,
        }))
        .filter((s) => s.repo_count > 0);
      return {
        id: Number(cid),
        name: info.name,
        description: info.description,
        keywords: info.keywords,
        color: CLUSTER_COLORS[Number(cid) % CLUSTER_COLORS.length],
        repo_count: clusterCounts.get(Number(cid)) ?? 0,
        ...(subs.length >= 2 ? { subclusters: subs } : {}),
      };
    })
    .filter((c) => c.repo_count > 0)
    .sort((a, b) => a.id - b.id);

  const starLists = state.star_lists.map((l) => ({ ...l, repo_count: listCounts.get(l.id) ?? 0 }));
  if (starLists.length && uncategorized) starLists.push({ id: UNCATEGORIZED_LIST_ID, name: 'Uncategorized', description: null, repo_count: uncategorized });

  const fixedMean = state.graph_index?.mean_f32 ? decodeF32(state.graph_index.mean_f32) : undefined;
  const annotatedEdges = annotateEdgeSignals(repos, edges, fixedMean, state.graph_index?.tag_stats);

  // Aggregate cross-community highway edges for macro zoom-out LOD
  const clusterEdgeMap = new Map<string, { a: number; b: number; weight: number; count: number }>();
  for (const [s, t, w] of edges) {
    const ca = clusterOf.get(s);
    const cb = clusterOf.get(t);
    if (ca === undefined || cb === undefined || ca === cb) continue;
    const lo = Math.min(ca, cb);
    const hi = Math.max(ca, cb);
    const k = `${lo}:${hi}`;
    const entry = clusterEdgeMap.get(k);
    if (entry) {
      entry.weight += w;
      entry.count += 1;
    } else {
      clusterEdgeMap.set(k, { a: lo, b: hi, weight: w, count: 1 });
    }
  }
  const clusterEdges: [number, number, number, number][] = [...clusterEdgeMap.values()]
    .sort((x, y) => y.weight - x.weight || x.a - y.a || x.b - y.b)
    .map((e) => [e.a, e.b, round2(e.weight), e.count]);

  const nodes = repos.map((r) => {
    const pos = layoutCoords[String(r.id)];
    const subId = subclusterOf.get(r.id) ?? null;
    return {
      id: r.id,
      full_name: r.full_name,
      name: r.name,
      owner: r.owner,
      owner_avatar_url: r.owner_avatar_url ?? null,
      description: r.description ?? null,
      language: r.language ?? null,
      html_url: r.html_url,
      stargazers_count: r.stargazers_count,
      ai_summary: r.ai_summary ?? null,
      ai_tags: r.ai_tags ?? null,
      topics: r.topics ?? null,
      starred_at: r.starred_at ?? null,
      last_commit_time: r.last_commit_time ?? null,
      ...(r.archived ? { archived: true } : {}),
      ...(r.homepage ? { homepage: r.homepage } : {}),
      ...(r.license ? { license: r.license } : {}),
      ...(r.fork ? { fork: true } : {}),
      cluster_id: clusterOf.get(r.id) ?? null,
      ...(subId ? { subcluster_id: subId } : {}),
      ...(pos ? { x: pos[0], y: pos[1] } : {}),
      star_list_ids: r.star_list_ids.length ? r.star_list_ids : starLists.length ? [UNCATEGORIZED_LIST_ID] : [],
    };
  });

  const now = new Date();
  const graph = {
    version: `${now.toISOString().replace(/\D/g, '').slice(0, 14)}-n${nodes.length}-e${annotatedEdges.length}`,
    generated_at: now.toISOString(),
    total_repos: Object.keys(state.repos).length,
    nodes,
    edges: annotatedEdges,
    clusters,
    ...(clusterEdges.length ? { cluster_edges: clusterEdges } : {}),
    ...(Object.keys(state.cluster_aliases ?? {}).length ? { cluster_aliases: state.cluster_aliases } : {}),
    star_lists: starLists,
    timeline: buildTimeline(repos),
  };
  atomicWrite(join(outputDir, 'graph.json'), JSON.stringify(graph));
  return { version: graph.version, nodes: nodes.length, edges: annotatedEdges.length, clusters: clusters.length };
};
