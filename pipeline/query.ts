/**
 * Zero-dependency CLI for querying the local MyNebula semantic graph (`graph.json`).
 * Designed for both terminal lookups and AI agents (Claude Code / Cursor):
 *
 *   pnpm query "mcp" --limit 5
 *   pnpm query --recent 30 --json
 *   pnpm query "rag" --lang Python --cluster AI
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export interface GraphNodeRow {
  id: number;
  full_name: string;
  name?: string;
  html_url?: string;
  description?: string | null;
  ai_summary?: string | null;
  ai_tags?: string[];
  topics?: string[];
  language?: string | null;
  stargazers_count: number;
  starred_at?: string | null;
  cluster_id?: number | null;
}

export type GraphEdgeRow = [number, number, number] | {
  source: number;
  target: number;
  weight: number;
};

export interface GraphClusterRow {
  id: number;
  name: string;
}

export interface GraphPayload {
  nodes: GraphNodeRow[];
  edges: GraphEdgeRow[];
  clusters: GraphClusterRow[];
}

export interface QueryOptions {
  query?: string;
  language?: string;
  cluster?: string;
  recentDays?: number;
  limit?: number;
  neighbors?: number;
  nowMs?: number;
}

export interface QueryNeighbor {
  full_name: string;
  html_url: string;
  weight: number;
}

export interface QueryHit {
  full_name: string;
  html_url: string;
  stars: number;
  language: string | null;
  cluster: string | null;
  starred_at: string | null;
  summary: string;
  tags: string[];
  score: number;
  neighbors: QueryNeighbor[];
}

export const queryGraph = (data: GraphPayload, opts: QueryOptions = {}): QueryHit[] => {
  const clusterName = new Map((data.clusters ?? []).map((c) => [c.id, c.name]));
  const nodeById = new Map((data.nodes ?? []).map((n) => [n.id, n]));
  const adj = new Map<number, Array<{ id: number; weight: number }>>();

  for (const e of data.edges ?? []) {
    const source = Array.isArray(e) ? e[0] : e.source;
    const target = Array.isArray(e) ? e[1] : e.target;
    const weight = Array.isArray(e) ? e[2] : e.weight;
    if (source === target) continue;
    const a = adj.get(source) ?? [];
    a.push({ id: target, weight });
    adj.set(source, a);
    const b = adj.get(target) ?? [];
    b.push({ id: source, weight });
    adj.set(target, b);
  }

  const terms = String(opts.query ?? '')
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  const langFilter = String(opts.language ?? '').trim().toLowerCase();
  const clusterFilter = String(opts.cluster ?? '').trim().toLowerCase();
  const recentDays = opts.recentDays && opts.recentDays > 0 ? opts.recentDays : 0;
  const nowMs = opts.nowMs ?? Date.now();
  const cutoffMs = recentDays ? nowMs - recentDays * 86_400_000 : 0;
  const limit = Math.max(1, Math.min(100, opts.limit ?? 10));
  const neighborLimit = Math.max(0, Math.min(10, opts.neighbors ?? 3));

  const scored: QueryHit[] = [];
  for (const n of data.nodes ?? []) {
    const cName = n.cluster_id != null ? (clusterName.get(n.cluster_id) ?? null) : null;
    if (langFilter && (n.language ?? '').toLowerCase() !== langFilter) continue;
    if (clusterFilter && !(cName ?? '').toLowerCase().includes(clusterFilter)) continue;
    if (cutoffMs) {
      const starredMs = n.starred_at ? Date.parse(n.starred_at) : Number.NaN;
      if (!Number.isFinite(starredMs) || starredMs < cutoffMs) continue;
    }

    const tags = Array.from(new Set([...(n.ai_tags ?? []), ...(n.topics ?? [])]));
    const summary = (n.ai_summary || n.description || '').trim();
    const hayName = n.full_name.toLowerCase();
    const hayTags = tags.join(' ').toLowerCase();
    const haySummary = summary.toLowerCase();
    const hayCluster = (cName ?? '').toLowerCase();

    let score = 0;
    if (terms.length > 0) {
      let matchedAll = true;
      for (const term of terms) {
        let termScore = 0;
        if (hayName.includes(term)) termScore += hayName.endsWith(`/${term}`) || hayName === term ? 10 : 6;
        if (hayTags.includes(term)) termScore += 4;
        if (haySummary.includes(term)) termScore += 2;
        if (hayCluster.includes(term)) termScore += 1.5;
        if (termScore === 0) {
          matchedAll = false;
          break;
        }
        score += termScore;
      }
      if (!matchedAll) continue;
    } else {
      score = 1;
    }

    const neighbors = (adj.get(n.id) ?? [])
      .sort((a, b) => b.weight - a.weight)
      .slice(0, neighborLimit)
      .map((edge) => {
        const peer = nodeById.get(edge.id);
        return peer
          ? { full_name: peer.full_name, html_url: peer.html_url ?? '', weight: Number(edge.weight.toFixed(3)) }
          : null;
      })
      .filter((x): x is QueryNeighbor => x !== null);

    scored.push({
      full_name: n.full_name,
      html_url: n.html_url ?? '',
      stars: n.stargazers_count,
      language: n.language ?? null,
      cluster: cName,
      starred_at: n.starred_at ?? null,
      summary,
      tags: tags.slice(0, 8),
      score,
      neighbors,
    });
  }

  scored.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    if (recentDays && a.starred_at && b.starred_at && a.starred_at !== b.starred_at) {
      return b.starred_at.localeCompare(a.starred_at);
    }
    return b.stars - a.stars || a.full_name.localeCompare(b.full_name);
  });

  return scored.slice(0, limit);
};

const runCli = (): void => {
  const args = process.argv.slice(2);
  let queryParts: string[] = [];
  let language = '';
  let cluster = '';
  let recentDays = 0;
  let limit = 10;
  let asJson = false;
  let graphPath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../frontend/public/data/graph.json');

  for (let i = 0; i < args.length; i += 1) {
    const a = args[i];
    if (a === '--json') asJson = true;
    else if (a === '--lang' && args[i + 1]) language = args[++i];
    else if (a === '--cluster' && args[i + 1]) cluster = args[++i];
    else if (a === '--recent' && args[i + 1]) {
      const parsed = Number(args[++i]);
      recentDays = Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
    } else if (a === '--limit' && args[i + 1]) {
      const parsed = Number(args[++i]);
      limit = Number.isFinite(parsed) && parsed > 0 ? Math.trunc(parsed) : 10;
    }
    else if (a === '--file' && args[i + 1]) graphPath = path.resolve(args[++i]);
    else if (a === '-h' || a === '--help') {
      process.stdout.write('Usage: pnpm query [terms] [--lang <lang>] [--cluster <name>] [--recent <days>] [--limit <n>] [--json] [--file <graph.json>]\n');
      return;
    } else if (!a.startsWith('--')) {
      queryParts.push(a);
    }
  }

  if (!fs.existsSync(graphPath)) {
    process.stderr.write(`Graph file not found: ${graphPath} (run \`pnpm sync\` first)\n`);
    process.exit(1);
  }

  const data = JSON.parse(fs.readFileSync(graphPath, 'utf8')) as GraphPayload;
  const hits = queryGraph(data, { query: queryParts.join(' '), language, cluster, recentDays, limit });

  if (asJson) {
    process.stdout.write(`${JSON.stringify(hits, null, 2)}\n`);
    return;
  }

  if (hits.length === 0) {
    process.stdout.write('No matching starred repositories found.\n');
    return;
  }

  for (const hit of hits) {
    const meta = [`★${hit.stars}`, hit.language, hit.cluster].filter(Boolean).join(' · ');
    process.stdout.write(`• ${hit.full_name} (${meta})\n`);
    if (hit.summary) process.stdout.write(`  ${hit.summary}\n`);
    if (hit.neighbors.length > 0) {
      const related = hit.neighbors.map((n) => `${n.full_name} (${Math.round(n.weight * 100)}%)`).join(', ');
      process.stdout.write(`  Related: ${related}\n`);
    }
  }
};

const isMain = (() => {
  if (!process.argv[1]) return false;
  try {
    return fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
  }
})();
if (isMain) runCli();
