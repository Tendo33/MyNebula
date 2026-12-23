import { normalizeTag } from '../../pipeline/synonyms.ts';
import { inTimes, readTime, readTimeValue, type TimeWindow } from './searchTime';
import type { GraphNode } from './types';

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
  /** When it was starred or last updated, from an operator or in plain words. */
  times: TimeWindow[];
  terms: string[];
  excludes: string[];
  hasOperators: boolean;
}

const TIME_OPERATOR = /(?:^|\s)-?(?:starred|updated):\S/;

const LANG_ALIASES: Record<string, string> = {
  ts: 'typescript',
  js: 'javascript',
  py: 'python',
  rb: 'ruby',
  rs: 'rust',
  cpp: 'c++',
  cs: 'c#',
};

/** Split operators (`lang:`, `stars:`, `tag:`, `-word`…) from the free text of a query. */
export const parseQuery = (query: string | null | undefined): ParsedQuery => {
  const normalized = normalizeSearchQuery(query);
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
    times: [],
    terms: [],
    excludes: [],
    hasOperators: false,
  };
  // Normalize spaced stars operators like `stars: > 1000` into `stars:>1000` before tokenizing.
  let compact = normalized.replace(STARS_SPACED, (_, op: string, n: string) => ` stars:${op}${n}`);
  if (!TIME_OPERATOR.test(compact)) {
    // Only in the plain words: `-stale` excludes a word, and the value of `tag:stale` is a tag.
    const tokens = compact.split(/\s+/);
    const isPlain = (tok: string) => !/^-./.test(tok) && !tok.includes(':');
    const time = readTime(tokens.filter(isPlain).join(' '));
    if (time) {
      out.times.push(time.window);
      out.hasOperators = true;
      compact = [time.rest, ...tokens.filter((tok) => !isPlain(tok))].join(' ');
    }
  }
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
      if (key === 'starred' || key === 'updated') {
        const range = readTimeValue(val);
        if (range) {
          out.times.push({ field: key, ...range, ...(neg ? { not: true } : {}) });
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

/** True when the query contains only structured operators / negations and no plain text terms. */
export const isOperatorOnlyQuery = (query: string | null | undefined): boolean => {
  const parsed = parseQuery(query);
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

/** The structured half of a query: time, stars, language, owner, tag, license, and flags. */
export const matchesOperators = (p: ParsedQuery, repo: GraphNode): boolean => {
  const stars = repo.stargazers_count;
  if (p.minStars !== null && (p.minInclusive ? stars < p.minStars : stars <= p.minStars)) return false;
  if (p.maxStars !== null && (p.maxInclusive ? stars > p.maxStars : stars >= p.maxStars)) return false;
  if (!inTimes(p.times, repo)) return false;
  const lang = (repo.language ?? '').toLowerCase();
  if (p.langs.length && !p.langs.includes(lang)) return false;
  if (lang && p.excludeLangs.includes(lang)) return false;
  const owner = repo.owner.toLowerCase();
  if (p.owners.length && !p.owners.some((o) => owner.includes(o))) return false;
  if (p.excludeOwners.some((o) => owner.includes(o))) return false;
  if (!p.tags.every((tag) => repoMatchesTag(repo, tag))) return false;
  if (p.excludeTags.some((tag) => repoMatchesTag(repo, tag))) return false;
  const license = (repo.license ?? '').toLowerCase();
  if (p.licenses.length && !(license && p.licenses.some((l) => license.includes(l)))) return false;
  const { archived, fork, hasSummary, hasHomepage, hasLicense } = p.flags;
  if (archived !== undefined && Boolean(repo.archived) !== archived) return false;
  if (fork !== undefined && Boolean(repo.fork) !== fork) return false;
  if (hasSummary !== undefined && Boolean(repo.ai_summary?.trim()) !== hasSummary) return false;
  if (hasHomepage !== undefined && Boolean(repo.homepage?.trim()) !== hasHomepage) return false;
  if (hasLicense !== undefined && Boolean(license.trim()) !== hasLicense) return false;
  return true;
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
    if (out.length === 8) break;
  }
  return out;
};

export const paletteTarget = (path: string): '/' | '/data' => (path === '/data' ? '/data' : '/');
