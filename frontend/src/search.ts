import { normalizeTag } from '../../pipeline/synonyms.ts';
import type { ClusterInfo, GraphNode } from './types';

export { normalizeTag };

const STARS_ONLY = /^stars:\s*>\s*(\d+)$/i;
const STARS_SPACED = /(?:^|\s)stars:\s*(>=|<=|>|<)\s*(\d+)(?=\s|$)/gi;

export const normalizeSearchQuery = (q: string | null | undefined): string => (q ?? '').trim().toLowerCase();

export const parseStarsThreshold = (q: string | null | undefined): number | null => {
  const m = normalizeSearchQuery(q).match(STARS_ONLY);
  return m ? Number.parseInt(m[1], 10) : null;
};

interface ParsedQuery {
  minStars: number | null;
  minInclusive: boolean;
  maxStars: number | null;
  maxInclusive: boolean;
  langs: string[];
  excludeLangs: string[];
  owners: string[];
  excludeOwners: string[];
  tags: string[];
  excludeTags: string[];
  licenses: string[];
  flags: {
    archived?: boolean;
    fork?: boolean;
    hasSummary?: boolean;
    hasHomepage?: boolean;
    hasLicense?: boolean;
  };
  terms: string[];
  excludes: string[];
  hasOperators: boolean;
}

const LANG_ALIASES: Record<string, string> = {
  ts: 'typescript',
  js: 'javascript',
  py: 'python',
  rb: 'ruby',
  rs: 'rust',
  cpp: 'c++',
  cs: 'c#',
};

const parseParts = (normalized: string): ParsedQuery => {
  const out: ParsedQuery = {
    minStars: null,
    minInclusive: false,
    maxStars: null,
    maxInclusive: false,
    langs: [],
    excludeLangs: [],
    owners: [],
    excludeOwners: [],
    tags: [],
    excludeTags: [],
    licenses: [],
    flags: {},
    terms: [],
    excludes: [],
    hasOperators: false,
  };
  // Normalize spaced stars operators like `stars: > 1000` into `stars:>1000` before tokenizing.
  const compact = normalized.replace(STARS_SPACED, (_, op: string, n: string) => ` stars:${op}${n}`);
  for (const raw of compact.split(/\s+/).filter(Boolean)) {
    const neg = raw.startsWith('-') && raw.length > 1;
    const tok = neg ? raw.slice(1) : raw;
    const colon = tok.indexOf(':');
    if (colon > 0 && colon < tok.length - 1) {
      const key = tok.slice(0, colon);
      const val = tok.slice(colon + 1);
      if (key === 'stars' && !neg) {
        const range = val.match(/^(\d+)\.\.(\d+)$/);
        const cmp = val.match(/^(>=|<=|>|<)(\d+)$/);
        if (range) {
          out.minStars = Number.parseInt(range[1], 10);
          out.minInclusive = true;
          out.maxStars = Number.parseInt(range[2], 10);
          out.maxInclusive = true;
          out.hasOperators = true;
          continue;
        }
        if (cmp) {
          const n = Number.parseInt(cmp[2], 10);
          if (cmp[1] === '>' || cmp[1] === '>=') {
            out.minStars = n;
            out.minInclusive = cmp[1] === '>=';
          } else {
            out.maxStars = n;
            out.maxInclusive = cmp[1] === '<=';
          }
          out.hasOperators = true;
          continue;
        }
      }
      if (key === 'lang' || key === 'language') {
        const resolved = LANG_ALIASES[val] ?? val;
        (neg ? out.excludeLangs : out.langs).push(resolved);
        out.hasOperators = true;
        continue;
      }
      if (key === 'owner' || key === 'user') {
        (neg ? out.excludeOwners : out.owners).push(val);
        out.hasOperators = true;
        continue;
      }
      if (key === 'tag' || key === 'topic') {
        (neg ? out.excludeTags : out.tags).push(val);
        out.hasOperators = true;
        continue;
      }
      if (key === 'license' && !neg) {
        out.licenses.push(val);
        out.hasOperators = true;
        continue;
      }
      if (key === 'is') {
        if (val === 'archived') {
          out.flags.archived = !neg;
          out.hasOperators = true;
          continue;
        }
        if (val === 'active') {
          out.flags.archived = neg;
          out.hasOperators = true;
          continue;
        }
        if (val === 'fork') {
          out.flags.fork = !neg;
          out.hasOperators = true;
          continue;
        }
      }
      if (key === 'has') {
        if (val === 'summary') {
          out.flags.hasSummary = !neg;
          out.hasOperators = true;
          continue;
        }
        if (val === 'homepage' || val === 'docs') {
          out.flags.hasHomepage = !neg;
          out.hasOperators = true;
          continue;
        }
        if (val === 'license') {
          out.flags.hasLicense = !neg;
          out.hasOperators = true;
          continue;
        }
      }
    }
    if (neg) {
      out.excludes.push(tok);
      out.hasOperators = true;
    } else {
      out.terms.push(tok);
    }
  }
  return out;
};

/** Plain positive text terms for UI match highlighting (excludes operators and negations). */
export const extractHighlightTerms = (query: string | null | undefined): string[] => {
  const norm = normalizeSearchQuery(query);
  return norm ? parseParts(norm).terms : [];
};

/** True when the query contains only structured operators / negations and no plain text terms. */
export const isOperatorOnlyQuery = (query: string | null | undefined): boolean => {
  const norm = normalizeSearchQuery(query);
  if (!norm) return false;
  const parsed = parseParts(norm);
  return parsed.hasOperators && parsed.terms.length === 0;
};

export const buildRepoSearchText = (repo: GraphNode): string => {
  const tags = [...(repo.ai_tags ?? []), ...(repo.topics ?? [])];
  return [repo.name, repo.full_name, repo.description, repo.ai_summary, repo.language, repo.license, ...tags, ...tags.map(normalizeTag)]
    .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
    .join('\n')
    .toLowerCase();
};

const repoMatchesTag = (repo: GraphNode, needle: string): boolean => {
  const normNeedle = normalizeTag(needle);
  for (const raw of [...(repo.ai_tags ?? []), ...(repo.topics ?? [])]) {
    const low = raw.trim().toLowerCase();
    if (low === needle || (normNeedle && normalizeTag(raw) === normNeedle)) return true;
  }
  return false;
};

export const repoSearchMatcher = (query: string | null | undefined) => {
  const norm = normalizeSearchQuery(query);
  if (!norm) return (_repo: GraphNode, _text?: string) => true;
  const p = parseParts(norm);
  return (repo: GraphNode, text?: string) => {
    if (p.minStars !== null && (p.minInclusive ? repo.stargazers_count < p.minStars : repo.stargazers_count <= p.minStars)) return false;
    if (p.maxStars !== null && (p.maxInclusive ? repo.stargazers_count > p.maxStars : repo.stargazers_count >= p.maxStars)) return false;
    if (p.langs.length) {
      const lang = (repo.language ?? '').toLowerCase();
      if (!lang || !p.langs.some((l) => lang === l)) return false;
    }
    if (p.excludeLangs.length) {
      const lang = (repo.language ?? '').toLowerCase();
      if (lang && p.excludeLangs.some((l) => lang === l)) return false;
    }
    if (p.owners.length && !p.owners.some((o) => repo.owner.toLowerCase().includes(o))) return false;
    if (p.excludeOwners.length && p.excludeOwners.some((o) => repo.owner.toLowerCase().includes(o))) return false;
    if (p.tags.length && !p.tags.every((tag) => repoMatchesTag(repo, tag))) return false;
    if (p.excludeTags.length && p.excludeTags.some((tag) => repoMatchesTag(repo, tag))) return false;
    if (p.licenses.length) {
      const lic = (repo.license ?? '').toLowerCase();
      if (!lic || !p.licenses.some((l) => lic.includes(l))) return false;
    }
    if (p.flags.archived !== undefined && Boolean(repo.archived) !== p.flags.archived) return false;
    if (p.flags.fork !== undefined && Boolean(repo.fork) !== p.flags.fork) return false;
    if (p.flags.hasSummary !== undefined && Boolean(repo.ai_summary?.trim()) !== p.flags.hasSummary) return false;
    if (p.flags.hasHomepage !== undefined && Boolean(repo.homepage?.trim()) !== p.flags.hasHomepage) return false;
    if (p.flags.hasLicense !== undefined && Boolean(repo.license?.trim()) !== p.flags.hasLicense) return false;
    if (!p.terms.length && !p.excludes.length) return true;
    const hay = text ?? buildRepoSearchText(repo);
    if (p.terms.length && !p.terms.every((t) => hay.includes(t))) return false;
    if (p.excludes.length && p.excludes.some((t) => hay.includes(t))) return false;
    return true;
  };
};

/** Pre-parses a search query once so ranking many candidate repos avoids repeated regex/token parsing. */
export const createRepoRanker = (query: string): ((repo: GraphNode) => number) => {
  const norm = normalizeSearchQuery(query);
  if (!norm) return () => 0;
  const { terms } = parseParts(norm);
  if (!terms.length) return () => 1;
  return (repo: GraphNode): number => {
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
};

export const rankRepoMatch = (repo: GraphNode, query: string): number => createRepoRanker(query)(repo);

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
  const sorted = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  return Number.isFinite(limit) ? sorted.slice(0, limit) : sorted;
};

export const buildLanguageFacets = (nodes: GraphNode[], limit = 10): [string, number][] =>
  countFacets(nodes.map((n) => n.language).filter((l): l is string => Boolean(l)), limit);

/** Count distinct repositories per normalized tag so overlap between `ai_tags` and `topics` is never double-counted. */
export const buildTagFacets = (nodes: GraphNode[], limit = 20): [string, number][] => {
  const counts = new Map<string, number>();
  const display = new Map<string, string>();
  for (const n of nodes) {
    const seen = new Set<string>();
    for (const raw of [...(n.ai_tags ?? []), ...(n.topics ?? [])]) {
      const trimmed = raw.trim();
      const key = normalizeTag(trimmed);
      if (!key || seen.has(key)) continue;
      seen.add(key);
      if (!display.has(key)) display.set(key, trimmed);
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
  }
  const sorted = [...counts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([key, count]): [string, number] => [display.get(key) ?? key, count]);
  return Number.isFinite(limit) ? sorted.slice(0, limit) : sorted;
};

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
