/**
 * Clusters as communities of the similarity graph.
 *
 * Flat CSR + zero-allocation stamp-array weighted Louvain. Built once across
 * resolutions so detecting communities over thousands of repos finishes in a few ms.
 */

import type { Edge } from './graph.ts';
import { CLUSTER_COLORS } from './synonyms.ts';

const MIN_GROUP_SIZE = 3;
const RESOLUTIONS = [1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.1, 0.05];
const MATCH_JACCARD = 0.5;
/** Bump when resolution, minimum size, subclustering, or the id-match threshold changes. */
export const GROUP_ALGO = 2;

interface CsrGraph {
  n: number;
  head: Int32Array;
  to: Int32Array;
  w: Float64Array;
  strength: Float64Array;
  total: number;
}

const mulberry32 = (seed: number) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

const buildCsr = (n: number, edges: Edge[], index: Map<number, number>): CsrGraph => {
  const deg = new Int32Array(n);
  const strength = new Float64Array(n);
  let valid = 0;
  let total = 0;
  for (const [s, t, w] of edges) {
    const a = index.get(s);
    const b = index.get(t);
    if (a === undefined || b === undefined || a === b) continue;
    deg[a] += 1;
    deg[b] += 1;
    strength[a] += w;
    strength[b] += w;
    total += w;
    valid += 1;
  }
  const head = new Int32Array(n + 1);
  for (let i = 0; i < n; i += 1) head[i + 1] = head[i] + deg[i];
  const to = new Int32Array(valid * 2);
  const wArr = new Float64Array(valid * 2);
  const cur = head.slice(0, n);
  for (const [s, t, w] of edges) {
    const a = index.get(s);
    const b = index.get(t);
    if (a === undefined || b === undefined || a === b) continue;
    const pa = cur[a]++;
    to[pa] = b;
    wArr[pa] = w;
    const pb = cur[b]++;
    to[pb] = a;
    wArr[pb] = w;
  }
  return { n, head, to, w: wArr, strength, total };
};

const louvainCsr = (ids: number[], initial: CsrGraph, resolution: number, seed: number): number[][] => {
  let members: number[][] = ids.map((_, i) => [i]);
  if (initial.total === 0) return members.map((m) => m.map((i) => ids[i]));
  const random = mulberry32(seed);
  const twoM = 2 * initial.total;
  let graph = initial;

  const accW = new Float64Array(initial.n);
  const stamp = new Int32Array(initial.n);
  const touched = new Int32Array(initial.n);
  let curStamp = 0;

  for (;;) {
    const { n, head, to, w, strength } = graph;
    const comm = new Int32Array(n);
    const order = new Int32Array(n);
    for (let i = 0; i < n; i += 1) comm[i] = order[i] = i;
    const tot = Float64Array.from(strength);
    for (let i = n - 1; i > 0; i -= 1) {
      const j = Math.floor(random() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    let improved = false;
    for (let moved = true; moved; ) {
      moved = false;
      for (let oi = 0; oi < n; oi += 1) {
        const i = order[oi];
        const own = comm[i];
        const ki = strength[i];
        curStamp += 1;
        let touchedCount = 0;
        for (let e = head[i], end = head[i + 1]; e < end; e += 1) {
          const c = comm[to[e]];
          if (stamp[c] !== curStamp) {
            stamp[c] = curStamp;
            accW[c] = w[e];
            touched[touchedCount++] = c;
          } else {
            accW[c] += w[e];
          }
        }
        tot[own] -= ki;
        const ownW = stamp[own] === curStamp ? accW[own] : 0;
        let best = own;
        let bestGain = ownW - (resolution * tot[own] * ki) / twoM;
        for (let t = 0; t < touchedCount; t += 1) {
          const c = touched[t];
          const gain = accW[c] - (resolution * tot[c] * ki) / twoM;
          if (gain > bestGain + 1e-12) {
            best = c;
            bestGain = gain;
          }
        }
        tot[best] += ki;
        if (best !== own) {
          comm[i] = best;
          moved = improved = true;
        }
      }
    }
    if (!improved) break;

    // Renumber communities compactly into 0..size-1.
    const remap = new Int32Array(n).fill(-1);
    let size = 0;
    for (let i = 0; i < n; i += 1) {
      const c = comm[i];
      if (remap[c] < 0) remap[c] = size++;
      comm[i] = remap[c];
    }

    const nextStrength = new Float64Array(size);
    const nextMembers: number[][] = Array.from({ length: size }, () => []);
    const byComm: number[][] = Array.from({ length: size }, () => []);
    for (let i = 0; i < n; i += 1) {
      const ci = comm[i];
      nextStrength[ci] += strength[i];
      for (const m of members[i]) nextMembers[ci].push(m);
      byComm[ci].push(i);
    }

    // Aggregate inter-community edges directly into next CSR.
    const nextHead = new Int32Array(size + 1);
    const edgeTo: number[] = [];
    const edgeW: number[] = [];
    for (let ci = 0; ci < size; ci += 1) {
      curStamp += 1;
      let count = 0;
      for (const node of byComm[ci]) {
        for (let e = head[node], end = head[node + 1]; e < end; e += 1) {
          const cj = comm[to[e]];
          if (cj === ci) continue;
          if (stamp[cj] !== curStamp) {
            stamp[cj] = curStamp;
            accW[cj] = w[e];
            touched[count++] = cj;
          } else {
            accW[cj] += w[e];
          }
        }
      }
      for (let t = 0; t < count; t += 1) {
        const cj = touched[t];
        edgeTo.push(cj);
        edgeW.push(accW[cj]);
      }
      nextHead[ci + 1] = edgeTo.length;
    }
    graph = { n: size, head: nextHead, to: Int32Array.from(edgeTo), w: Float64Array.from(edgeW), strength: nextStrength, total: initial.total };
    members = nextMembers;
  }
  return members.map((m) => m.map((i) => ids[i]));
};

/** Weighted Louvain: local moves, then aggregate communities into nodes, repeat. */
export const louvain = (ids: number[], edges: Edge[], resolution = 1, seed = 42): number[][] => {
  const index = new Map(ids.map((id, i) => [id, i]));
  return louvainCsr(ids, buildCsr(ids.length, edges, index), resolution, seed);
};

/** Louvain groups, largest first; stragglers from tiny communities join their strongest neighbour group. */
export const detectCommunities = (ids: number[], edges: Edge[], maxClusters: number): Set<number>[] => {
  if (!edges.length) return [];
  const index = new Map(ids.map((id, i) => [id, i]));
  const csr = buildCsr(ids.length, edges, index);
  let groups: Set<number>[] = [];
  for (const resolution of RESOLUTIONS) {
    groups = louvainCsr(ids, csr, resolution, 42)
      .filter((c) => c.length >= MIN_GROUP_SIZE)
      .map((c) => new Set(c));
    if (groups.length <= maxClusters) break;
  }
  groups.sort((a, b) => b.size - a.size || Math.min(...a) - Math.min(...b));

  const label = new Int32Array(ids.length).fill(-1);
  groups.forEach((g, gi) => g.forEach((id) => (label[index.get(id)!] = gi)));
  let pending: number[] = [];
  for (let i = 0; i < ids.length; i += 1) {
    if (label[i] < 0 && csr.head[i + 1] > csr.head[i]) pending.push(i);
  }
  const pullW = new Float64Array(groups.length);
  const pullStamp = new Int32Array(groups.length);
  let curStamp = 0;
  while (pending.length) {
    const still: number[] = [];
    for (const i of pending) {
      curStamp += 1;
      let bestG = -1;
      let bestW = -1;
      for (let e = csr.head[i], end = csr.head[i + 1]; e < end; e += 1) {
        const g = label[csr.to[e]];
        if (g < 0) continue;
        const nextW = pullStamp[g] === curStamp ? pullW[g] + csr.w[e] : csr.w[e];
        pullStamp[g] = curStamp;
        pullW[g] = nextW;
        if (nextW > bestW || (nextW === bestW && (bestG < 0 || g < bestG))) {
          bestW = nextW;
          bestG = g;
        }
      }
      if (bestG < 0) {
        still.push(i);
      } else {
        label[i] = bestG;
        groups[bestG].add(ids[i]);
      }
    }
    if (still.length === pending.length) break;
    pending = still;
  }
  return groups;
};

export interface SubClusterInfo {
  id: string;
  name: string;
  keywords: string[];
  members: number[];
}

export interface ClusterInfo {
  name: string;
  description: string | null;
  keywords: string[];
  members: number[];
  named_by: 'llm' | 'tags';
  subclusters?: SubClusterInfo[];
}

/**
 * Recursively subdivide a large macro cluster into coherent sub-communities using
 * higher-resolution Louvain on its induced subgraph. Preserves subcluster IDs across
 * syncs via Jaccard member overlap matching (`>= MATCH_JACCARD`) when `previousSubclusters` is given.
 */
export const detectSubclusters = (
  clusterId: number,
  memberIds: readonly number[],
  edges: readonly Edge[],
  tagsById: ReadonlyMap<number, string[]>,
  langById: ReadonlyMap<number, string>,
  maxSubclusters = 5,
  previousSubclusters?: readonly SubClusterInfo[],
): SubClusterInfo[] => {
  if (memberIds.length < 10) return [];
  const memberSet = new Set(memberIds);
  const internalEdges: Edge[] = [];
  for (const e of edges) {
    if (memberSet.has(e[0]) && memberSet.has(e[1])) internalEdges.push(e);
  }
  if (!internalEdges.length) return [];

  const sortedIds = [...memberIds].sort((a, b) => a - b);
  const index = new Map(sortedIds.map((id, i) => [id, i]));
  const csr = buildCsr(sortedIds.length, internalEdges, index);

  let rawGroups: Set<number>[] = [];
  for (const res of [1.35, 1.15, 0.95, 0.75]) {
    rawGroups = louvainCsr(sortedIds, csr, res, 42 + clusterId)
      .filter((c) => c.length >= MIN_GROUP_SIZE)
      .map((c) => new Set(c));
    if (rawGroups.length >= 2 && rawGroups.length <= maxSubclusters) break;
  }
  if (rawGroups.length < 2) return [];
  rawGroups.sort((a, b) => b.size - a.size || Math.min(...a) - Math.min(...b));
  if (rawGroups.length > maxSubclusters) rawGroups = rawGroups.slice(0, maxSubclusters);

  // Pull remaining internal stragglers into their strongest connected subcluster
  const label = new Int32Array(sortedIds.length).fill(-1);
  rawGroups.forEach((g, gi) => g.forEach((id) => (label[index.get(id)!] = gi)));
  for (let i = 0; i < sortedIds.length; i += 1) {
    if (label[i] >= 0) continue;
    let bestG = -1;
    let bestW = -1;
    const weights = new Float64Array(rawGroups.length);
    for (let e = csr.head[i], end = csr.head[i + 1]; e < end; e += 1) {
      const g = label[csr.to[e]];
      if (g < 0) continue;
      weights[g] += csr.w[e];
      if (weights[g] > bestW) {
        bestW = weights[g];
        bestG = g;
      }
    }
    if (bestG >= 0) {
      label[i] = bestG;
      rawGroups[bestG].add(sortedIds[i]);
    }
  }

  // Match against previous subclusters by Jaccard overlap to keep subcluster IDs stable across syncs
  const prevSubs = previousSubclusters ?? [];
  const usedIds = new Set<string>();
  const assignedIds: (string | null)[] = rawGroups.map(() => null);
  const candidates: { gi: number; prevId: string; score: number }[] = [];
  for (let gi = 0; gi < rawGroups.length; gi += 1) {
    const g = rawGroups[gi];
    for (const prev of prevSubs) {
      let inter = 0;
      for (const m of prev.members) if (g.has(m)) inter += 1;
      const union = g.size + prev.members.length - inter;
      const score = union ? inter / union : 0;
      if (score >= MATCH_JACCARD) candidates.push({ gi, prevId: prev.id, score });
    }
  }
  candidates.sort((a, b) => b.score - a.score || a.prevId.localeCompare(b.prevId));
  for (const cand of candidates) {
    if (assignedIds[cand.gi] !== null || usedIds.has(cand.prevId)) continue;
    assignedIds[cand.gi] = cand.prevId;
    usedIds.add(cand.prevId);
  }
  let nextSlot = 0;
  for (let gi = 0; gi < assignedIds.length; gi += 1) {
    if (assignedIds[gi] !== null) continue;
    while (usedIds.has(`${clusterId}.${nextSlot}`)) nextSlot += 1;
    const freshId = `${clusterId}.${nextSlot++}`;
    assignedIds[gi] = freshId;
    usedIds.add(freshId);
  }

  const groupArrays = rawGroups.map((g) => [...g].sort((a, b) => a - b));
  const named = tagNames(
    groupArrays.map((ids) => ids.map((id) => tagsById.get(id) ?? [])),
    groupArrays.map((ids) => ids.map((id) => langById.get(id) ?? '')),
  );
  const deduped = deduplicateNames(
    groupArrays.map((members, i) => ({
      id: assignedIds[i]!,
      name: named[i][0],
      keywords: named[i][2] ?? [],
      members,
    })),
  );
  return deduped;
};

/** Reuse last run's cluster id (and colour, name) for groups that mostly persist. */
export const matchPrevious = (
  groups: Set<number>[],
  previous: Record<string, ClusterInfo>,
  reservedIds: readonly number[] = [],
): [number, ClusterInfo | null][] => {
  const prevKeys = Object.keys(previous);
  const memberToPrev = new Map<number, string>();
  for (const key of prevKeys) {
    for (const id of previous[key].members) memberToPrev.set(id, key);
  }
  const taken = new Set<string>();
  const matched = groups.map((group): [number, ClusterInfo] | null => {
    const overlap = new Map<string, number>();
    for (const id of group) {
      const key = memberToPrev.get(id);
      if (key !== undefined && !taken.has(key)) overlap.set(key, (overlap.get(key) ?? 0) + 1);
    }
    let bestKey: string | null = null;
    let bestScore = 0;
    for (const [key, inter] of overlap) {
      const score = inter / Math.max(1, group.size + previous[key].members.length - inter);
      if (score > bestScore) [bestKey, bestScore] = [key, score];
    }
    if (bestKey === null || bestScore < MATCH_JACCARD) return null;
    taken.add(bestKey);
    return [Number(bestKey), previous[bestKey]];
  });
  // A group's colour is its id modulo the palette, so a new id skips colours already on the map.
  const colours = CLUSTER_COLORS.length;
  const used = new Set(matched.flatMap((m) => (m ? [m[0] % colours] : [])));
  let nextId = Math.max(-1, ...prevKeys.map(Number), ...reservedIds) + 1;
  return matched.map((m) => {
    if (m) return m;
    while (used.size < colours && used.has(nextId % colours)) nextId += 1;
    used.add(nextId % colours);
    return [nextId++, null];
  });
};

/** Enough of a retired group's repos to open its old link on. */
const ALIAS_COVERAGE = 0.5;
/** …and any other group that took at least this share of them. */
const ALIAS_SHARE = 0.2;

/**
 * Where the repos of retired groups went, so a shared `?cluster=` link still opens them.
 * Older aliases follow along when the groups they point at retire in turn.
 */
export const aliasRetired = (
  previous: Record<string, Pick<ClusterInfo, 'members'>>,
  current: Record<string, Pick<ClusterInfo, 'members'>>,
  aliases: Record<string, number[]> = {},
): Record<string, number[]> => {
  const groupOf = new Map(Object.entries(current).flatMap(([id, c]) => c.members.map((m) => [m, Number(id)] as const)));
  const moved = new Map<number, number[]>();
  for (const [id, { members }] of Object.entries(previous)) {
    if (current[id]) continue;
    const counts = new Map<number, number>();
    for (const m of members) {
      const group = groupOf.get(m);
      if (group !== undefined) counts.set(group, (counts.get(group) ?? 0) + 1);
    }
    const targets: number[] = [];
    let covered = 0;
    for (const [group, count] of [...counts].sort((a, b) => b[1] - a[1] || a[0] - b[0])) {
      if (covered >= members.length * ALIAS_COVERAGE && count < members.length * ALIAS_SHARE) break;
      targets.push(group);
      covered += count;
    }
    moved.set(Number(id), targets);
  }
  const out: Record<string, number[]> = {};
  for (const [id, targets] of [...Object.entries(aliases), ...[...moved].map(([id, t]) => [String(id), t] as const)]) {
    const live = [...new Set(targets.flatMap((t) => (current[t] ? [t] : (moved.get(t) ?? []))))].filter((t) => current[t]);
    if (live.length && !current[id]) out[id] = live;
  }
  return out;
};

const ACRONYMS = new Set('ai api asr aws cad cdn ci cli cms cpu crm css db gpu gui html http ide io ios iot json jwt k8s llm mcp ml moe nlp ocr orm pdf rag rl rlhf rpa rpc sdk seo sql sre ssh ssr tts ui ux vlm vpn yaml'.split(' '));
const SMALL_WORDS = new Set(['to', 'of', 'and', 'for', 'in', 'with']);

/** A tag as a heading: "speech-to-text" -> "Speech to Text", "ocr识别" -> "OCR识别". */
const display = (tag: string) =>
  tag
    .replace(/-/g, ' ')
    .replace(/[a-z][a-z0-9]*/gi, (word, at: number) => {
      const lower = word.toLowerCase();
      if (ACRONYMS.has(lower)) return lower.toUpperCase();
      return at > 0 && SMALL_WORDS.has(lower) ? lower : word.charAt(0).toUpperCase() + word.slice(1);
    });

/** Tags that say nothing about what a group is for. */
const GENERIC_TAGS = new Set(['ai', 'ai工具', 'ai-tools', 'awesome', 'awesome-list', 'framework', 'hacktoberfest', 'library', 'open-source', 'tool', 'tools', '开源', '开源工具']);

/**
 * Name each group by its most distinctive tag (frequency x inverse group frequency), then by the
 * one that best describes the repositories the first leaves out. Languages and generic tags are no topic.
 */
export const tagNames = (groupsTags: string[][][], languages: string[][]): [string, string, string[]][] => {
  const counts = groupsTags.map((group) => {
    const c = new Map<string, number>();
    group.forEach((tags) => new Set(tags).forEach((t) => c.set(t, (c.get(t) ?? 0) + 1)));
    return c;
  });
  const spread = new Map<string, number>();
  counts.forEach((c) => c.forEach((_, t) => spread.set(t, (spread.get(t) ?? 0) + 1)));
  const languageTags = new Set(languages.flat().filter(Boolean).map((l) => l.toLowerCase()));
  const isTopic = (t: string) => !languageTags.has(t) && !GENERIC_TAGS.has(t);
  return groupsTags.map((group, g) => {
    const size = Math.max(1, group.length);
    const rank = (c: Map<string, number>) => {
      const score = (t: string) => c.get(t)! * Math.log(1 + groupsTags.length / spread.get(t)!);
      return [...c.keys()].sort((a, b) => score(b) - score(a) || a.localeCompare(b));
    };
    const ranked = rank(counts[g]);
    const keywords = [...ranked.filter(isTopic), ...ranked.filter((t) => !isTopic(t))].slice(0, 5);
    const rest = new Map<string, number>();
    group.filter((tags) => !tags.includes(keywords[0])).forEach((tags) => new Set(tags).forEach((t) => rest.set(t, (rest.get(t) ?? 0) + 1)));
    const second = rank(rest).find((t) => isTopic(t) && rest.get(t)! >= Math.max(2, size * 0.1));
    const name = [keywords[0], second].flatMap((t) => (t ? [display(t)] : [])).join(' / ') || `${size} repos`;
    const langCounts = new Map<string, number>();
    languages[g].filter(Boolean).forEach((l) => langCounts.set(l, (langCounts.get(l) ?? 0) + 1));
    const topLangs = [...langCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 2).map(([l]) => l);
    return [sanitizeClusterName(name), `${size} repositories${topLangs.length ? ` · ${topLangs.join(', ')}` : ''}`, keywords];
  });
};

export const sanitizeClusterName = (name: string | null | undefined): string => {
  if (!name) return '未分类';
  const cleaned = name
    .trim()
    .split(/\s+/)
    .join(' ')
    .replaceAll('工具集', '工具')
    .replaceAll('集合', '集')
    .replace(/\s+[&+/,，、]\s+/g, ' / ')
    .replace(/^[-_/ ]+|[-_/ ]+$/g, '');
  return cleaned || '未分类';
};

/** Duplicate names get a keyword suffix; the largest cluster keeps the plain name. */
export const deduplicateNames = <T extends { name: string; keywords: string[]; members: number[] }>(entries: T[]): T[] => {
  const used = new Set<string>();
  for (const entry of [...entries].sort((a, b) => b.members.length - a.members.length)) {
    if (!used.has(entry.name)) {
      used.add(entry.name);
      continue;
    }
    const keywords = entry.keywords.filter(Boolean);
    const suffix = (keywords.at(-1) ?? String(entry.members.length)).replaceAll(' ', '').slice(0, 12);
    let candidate = `${entry.name} · ${suffix}`;
    for (let seq = 2; used.has(candidate); seq += 1) candidate = `${entry.name} · ${suffix}${seq}`;
    entry.name = candidate;
    used.add(candidate);
  }
  return entries;
};
