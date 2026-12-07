import { normalizeTag } from '../../pipeline/synonyms.ts';
import type { ClusterInfo, GraphNode } from './types';

export { normalizeTag };

const STARS_ONLY = /^stars:\s*>\s*(\d+)$/i;
const STARS_TOKEN = /(?:^|\s)stars:\s*>\s*(\d+)(?=\s|$)/i;

export const normalizeSearchQuery = (q: string | null | undefined): string => (q ?? '').trim().toLowerCase();

export const parseStarsThreshold = (q: string | null | undefined): number | null => {
  const m = normalizeSearchQuery(q).match(STARS_ONLY);
  return m ? Number.parseInt(m[1], 10) : null;
};

const parseParts = (normalized: string) => {
  const m = normalized.match(STARS_TOKEN);
  const stars = m ? Number.parseInt(m[1], 10) : null;
  const rest = m ? normalized.replace(m[0], ' ').trim() : normalized;
  return { stars, terms: rest ? rest.split(/\s+/).filter(Boolean) : [] };
};

export const buildRepoSearchText = (repo: GraphNode): string => {
  const tags = [...(repo.ai_tags ?? []), ...(repo.topics ?? [])];
  return [repo.name, repo.full_name, repo.description, repo.ai_summary, repo.language, ...tags, ...tags.map(normalizeTag)]
    .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
    .join('\n')
    .toLowerCase();
};

export const repoSearchMatcher = (query: string | null | undefined) => {
  const norm = normalizeSearchQuery(query);
  if (!norm) return (_repo: GraphNode, _text?: string) => true;
  const { stars, terms } = parseParts(norm);
  return (repo: GraphNode, text?: string) => {
    if (stars !== null && repo.stargazers_count <= stars) return false;
    if (!terms.length) return true;
    const hay = text ?? buildRepoSearchText(repo);
    return terms.every((t) => hay.includes(t));
  };
};

export const rankRepoMatch = (repo: GraphNode, query: string): number => {
  const norm = normalizeSearchQuery(query);
  if (!norm) return 0;
  const { terms } = parseParts(norm);
  if (!terms.length) return 1;
  const name = repo.name.toLowerCase();
  const full = repo.full_name.toLowerCase();
  const lang = (repo.language ?? '').toLowerCase();
  const tags = [...(repo.topics ?? []), ...(repo.ai_tags ?? [])].map((v) => v.trim().toLowerCase());
  let score = name === norm ? 120 : name.startsWith(norm) ? 90 : name.includes(norm) ? 70 : full.includes(norm) ? 55 : 0;
  for (const t of terms) {
    score += name === t ? 60 : name.startsWith(t) ? 40 : name.includes(t) ? 28 : full.includes(t) ? 20 : tags.includes(t) ? 24 : lang === t ? 18 : 5;
  }
  return score;
};

export const matchesRepoSearch = (repo: GraphNode, query: string | null | undefined, text?: string): boolean =>
  repoSearchMatcher(query)(repo, text);

export const matchesClusterSearch = (cluster: Pick<ClusterInfo, 'name' | 'description' | 'keywords'>, query: string): boolean => {
  const norm = normalizeSearchQuery(query);
  return !norm || [cluster.name, cluster.description, ...(cluster.keywords ?? [])].some((v) => v?.toLowerCase().includes(norm));
};

export const matchesFacetSearch = (value: string | null | undefined, query: string): boolean => {
  const norm = normalizeSearchQuery(query);
  return !norm || (value ?? '').toLowerCase().includes(norm);
};

const countFacets = (values: Iterable<string>, limit: number): [string, number][] => {
  const counts = new Map<string, number>();
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
  return [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, limit);
};

export const buildLanguageFacets = (nodes: GraphNode[], limit = 10): [string, number][] =>
  countFacets(nodes.map((n) => n.language).filter((l): l is string => Boolean(l)), limit);

export const buildTagFacets = (nodes: GraphNode[], limit = 20): [string, number][] =>
  countFacets(nodes.flatMap((n) => [...(n.ai_tags ?? []), ...(n.topics ?? [])]), limit);

export const detailTopicLabels = (topics: string[] = [], tags: string[] = []): { label: string; filterable: boolean }[] => {
  const topicKeys = new Set(topics.map((v) => v.trim().toLowerCase()).filter(Boolean));
  const seen = new Set<string>();
  const out: { label: string; filterable: boolean }[] = [];
  for (const raw of [...topics, ...tags]) {
    const label = raw.trim();
    const key = label.toLowerCase();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push({ label, filterable: topicKeys.has(key) });
    if (out.length === 4) break;
  }
  return out;
};

export const paletteTarget = (path: string): '/' | '/data' => (path === '/data' ? '/data' : '/');
