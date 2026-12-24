/** One ranked search for the graph, the Data page, and the palette. */
import { buildRepoSearchText, matchesOperators, parseQuery } from './search';
import type { TimeWindow } from './searchTime';
import { LEXICON, STOP_WORDS, WEAK_WORDS } from './searchLexicon';
import type { GraphNode } from './types';

type Field = 'name' | 'tag' | 'language' | 'summary';
export interface SearchReason {
  field: Field;
  /** The repository's own words: its tag, its name, or the matching word from the summary. */
  text: string;
}
export interface SearchHit {
  score: number;
  reasons: SearchReason[];
  /** Words to highlight, including the synonyms that matched. */
  marks: string[];
}
export interface Correction {
  from: string;
  to: string;
}
export type SearchHits = ReadonlyMap<number, SearchHit> & {
  /** Misspelled words that were read as the closest word in the library. */
  readonly corrections?: readonly Correction[];
  /** How the time in the query was read. */
  readonly times?: readonly TimeWindow[];
};

interface Term {
  text: string;
  variants: readonly string[];
  weight: number;
}
interface FieldText {
  text: string;
  /** ` word word ` so whole words and word starts are plain substring checks. */
  words: string;
  stems: string;
}
interface Doc {
  repo: GraphNode;
  fields: Record<Field | 'lead', FieldText>;
  tags: { raw: string; field: FieldText }[];
}

const CJK = /[\u3400-\u9fff]/;
const RUNS = /[\u3400-\u9fff]+|[a-z0-9][a-z0-9+#.]*/g;
const WORDS = /[a-z0-9][a-z0-9+#]*/g;
const FIELD_WEIGHTS: Record<keyof Doc['fields'], number> = { name: 3, tag: 2.2, language: 1.5, lead: 1.6, summary: 0.8 };
const SYNONYM = 0.7;
/** The opening of a summary says what a repository is; later sentences list what else it touches. */
const LEAD_CHARS = 90;
/** Share of the query's meaning a repository must cover to be listed at all. */
const MIN_COVERAGE = 0.5;
/** Used only when nothing clears the bar above: a partial answer beats an empty page. */
const FALLBACK_COVERAGE = 0.3;
/** With this many full matches, near misses are noise and the bar goes up. */
const ENOUGH_FULL = 5;
const STRICT_COVERAGE = 0.8;
const UNKNOWN_SHARE = 0.1;
const TAG_PAIR_BONUS = 0.8;
/** Shorter words are one letter from too many others to guess at. */
const MIN_TYPO_LENGTH = 4;
const LONG_WORD = 8;
/** Typing a repository's name should put it first. */
const NAME_BONUS = { exact: 8, prefix: 2 };

const fold = (value: string) => value.toLowerCase().replace(/[-_/·]+/g, ' ');
const splitCamel = (value: string) => value.replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2');
const stem = (word: string) => (word.length > 5 ? word.replace(/(ing|ed|es|er|s)$/, '') : word.length > 3 ? word.replace(/s$/, '') : word);

const segmenter = typeof Intl !== 'undefined' && 'Segmenter' in Intl ? new Intl.Segmenter('zh', { granularity: 'word' }) : null;
const LONGEST_ZH = Math.max(...[...LEXICON.keys()].filter((w) => CJK.test(w)).map((w) => w.length));

const bigrams = (run: string): string[] =>
  run.length < 3 ? [run] : Array.from({ length: run.length - 1 }, (_, i) => run.slice(i, i + 2));

/** Known vocabulary first, longest match wins; the browser's word breaker handles the rest. */
const splitChinese = (run: string): string[] => {
  const out: string[] = [];
  let rest = '';
  const flush = () => {
    if (!rest) return;
    if (segmenter) {
      // Names the breaker does not know fall apart into single characters; put them back together.
      let loose = '';
      for (const { segment } of segmenter.segment(rest)) {
        if (segment.length === 1 && !STOP_WORDS.has(segment)) {
          loose += segment;
          continue;
        }
        if (loose) out.push(...bigrams(loose));
        loose = '';
        out.push(segment);
      }
      if (loose) out.push(...bigrams(loose));
    }
    else out.push(...bigrams(rest));
    rest = '';
  };
  for (let i = 0; i < run.length; ) {
    let size = Math.min(LONGEST_ZH, run.length - i);
    while (size > 1 && !LEXICON.has(run.slice(i, i + size))) size -= 1;
    if (size > 1) {
      flush();
      out.push(run.slice(i, i + size));
      i += size;
    } else rest += run[i++];
  }
  flush();
  return out;
};

/** Meaningful words of a query, with filler dropped and synonyms attached. */
export const queryTerms = (query: string | null | undefined): Term[] => {
  const runs = fold(parseQuery(query).terms.join(' ')).match(RUNS) ?? [];
  const words: string[] = [];
  for (let i = 0; i < runs.length; i += 1) {
    if (CJK.test(runs[i])) {
      words.push(...splitChinese(runs[i]));
      continue;
    }
    const size = [3, 2].find((n) => i + n <= runs.length && LEXICON.has(runs.slice(i, i + n).join(' '))) ?? 1;
    words.push(size > 1 ? runs.slice(i, i + size).join(' ') : runs[i].replace(/\.+$/, ''));
    i += size - 1;
  }
  const kept = words.filter((w) => !STOP_WORDS.has(w) && !(CJK.test(w) && w.length === 1));
  const terms: Term[] = [];
  for (const text of new Set(kept.length ? kept : words)) {
    if (terms.some((t) => t.variants.includes(text))) continue;
    terms.push({ text, variants: (LEXICON.get(text) ?? []).filter((v) => v !== text), weight: WEAK_WORDS.has(text) ? 0.25 : 1 });
  }
  return terms;
};

/** Edits between two words, counting swapped neighbours as one. Stops at `max` and returns `max + 1`. */
const editDistance = (a: string, b: string, max: number): number => {
  if (Math.abs(a.length - b.length) > max) return max + 1;
  let before: number[] = [];
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i += 1) {
    const row = [i];
    for (let j = 1; j <= b.length; j += 1) {
      row[j] = Math.min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) row[j] = Math.min(row[j], before[j - 2] + 1);
    }
    if (Math.min(...row) > max) return max + 1;
    [before, prev] = [prev, row];
  }
  return prev[b.length];
};

/** The closest word the library uses, or null. The first letter must agree: people rarely miss it. */
export const closestWord = (word: string, vocabulary: ReadonlyMap<string, number>): string | null => {
  if (word.length < MIN_TYPO_LENGTH || !/^[a-z][a-z0-9]*$/.test(word)) return null;
  const max = word.length >= LONG_WORD ? 2 : 1;
  let best: { word: string; distance: number; count: number } | null = null;
  for (const [candidate, count] of vocabulary) {
    if (candidate[0] !== word[0] || candidate.length < MIN_TYPO_LENGTH) continue;
    const distance = editDistance(word, candidate, max);
    if (distance > max) continue;
    if (!best || distance < best.distance || (distance === best.distance && count > best.count)) best = { word: candidate, distance, count };
  }
  return best?.word ?? null;
};

const fieldText = (value: string): FieldText => {
  const text = fold(value);
  const words = text.match(WORDS) ?? [];
  return { text, words: ` ${words.join(' ')} `, stems: ` ${words.map(stem).join(' ')} ` };
};

const buildDoc = (repo: GraphNode): Doc => {
  const summary = [repo.ai_summary, repo.description].filter(Boolean).join('\n');
  const tags = [...new Set([...(repo.ai_tags ?? []), ...(repo.topics ?? [])])].map((raw) => ({ raw, field: fieldText(raw) }));
  return {
    repo,
    tags,
    fields: {
      name: fieldText(`${splitCamel(repo.name)} ${repo.full_name}`),
      tag: fieldText(tags.map((t) => t.raw).join('\n')),
      language: fieldText(repo.language ?? ''),
      lead: fieldText(summary.slice(0, LEAD_CHARS)),
      summary: fieldText(summary),
    },
  };
};

/** 0..1. `typed` is what the user wrote, so it may also match part of a word; synonyms may not. */
const wordMatch = (field: FieldText, word: string, typed: boolean): number => {
  if (CJK.test(word) || word.includes(' ')) return field.text.includes(word) ? 1 : 0;
  if (field.words.includes(` ${word} `)) return 1;
  if (word.length > 3 && field.stems.includes(` ${stem(word)} `)) return 0.9;
  if (!typed || word.length < 2) return 0;
  if (field.words.includes(` ${word}`)) return 0.7;
  return word.length > 2 && field.text.includes(word) ? 0.45 : 0;
};

const termMatch = (field: FieldText, term: Term): { strength: number; by: string } => {
  let best = { strength: wordMatch(field, term.text, true), by: term.text };
  if (best.strength >= SYNONYM) return best;
  for (const variant of term.variants) {
    const strength = SYNONYM * wordMatch(field, variant, false);
    if (strength > best.strength) best = { strength, by: variant };
  }
  return best;
};

const FIELDS = Object.keys(FIELD_WEIGHTS) as (keyof Doc['fields'])[];

interface TermHit {
  evidence: number;
  field: Field;
  by: string;
}
const scoreTerm = (doc: Doc, term: Term): TermHit | null => {
  let evidence = 0;
  let top = 0;
  let best: Omit<TermHit, 'evidence'> | null = null;
  for (const key of FIELDS) {
    const { strength, by } = termMatch(doc.fields[key], term);
    const value = strength * FIELD_WEIGHTS[key];
    evidence += value;
    if (value > top) [top, best] = [value, { field: key === 'lead' ? 'summary' : key, by }];
  }
  return best && { evidence, ...best };
};

const reasonFor = (doc: Doc, hit: TermHit): SearchReason => {
  if (hit.field === 'name') return { field: 'name', text: doc.repo.name };
  if (hit.field === 'language') return { field: 'language', text: doc.repo.language ?? '' };
  if (hit.field === 'tag') {
    const tag = doc.tags.find((t) => wordMatch(t.field, hit.by, true) > 0);
    if (tag) return { field: 'tag', text: tag.raw };
  }
  return { field: 'summary', text: hit.by };
};

/** How much of a query a short text such as a group name covers, 0..1. */
export const textCoverage = (query: string, values: (string | null | undefined)[]): number => {
  const terms = queryTerms(query);
  const field = fieldText(values.filter(Boolean).join('\n'));
  const total = terms.reduce((sum, t) => sum + t.weight, 0);
  return total ? terms.reduce((sum, t) => sum + (termMatch(field, t).strength > 0 ? t.weight : 0), 0) / total : 0;
};

/**
 * Rank repositories for a query. Rare words count for more, every matching field adds evidence,
 * and a repository that covers only part of the query falls behind those that cover all of it.
 */
export const createRepoSearch = (nodes: readonly GraphNode[]): ((query: string) => SearchHits) => {
  let docs: Doc[] | null = null;
  let last: { query: string; hits: SearchHits } | null = null;
  let vocabulary: Map<string, number> | null = null;

  /** Words from names, tags, and languages. Summaries hold too many ordinary words to guess from. */
  const libraryWords = (all: Doc[]): Map<string, number> => {
    const counts = new Map<string, number>();
    for (const { fields } of all) {
      for (const word of new Set(`${fields.name.words}${fields.tag.words}${fields.language.words}`.split(' '))) counts.set(word, (counts.get(word) ?? 0) + 1);
    }
    return counts;
  };

  const run = (query: string): SearchHits => {
    const parsed = parseQuery(query);
    const candidates = (docs ??= nodes.map(buildDoc)).filter(
      ({ repo }) => matchesOperators(parsed, repo) && !(parsed.excludes.length && parsed.excludes.some((x) => buildRepoSearchText(repo).includes(x))),
    );
    const annotate = (hits: Map<number, SearchHit>, corrections: Correction[] = []): SearchHits =>
      Object.assign(hits, corrections.length && hits.size ? { corrections } : {}, parsed.times.length ? { times: parsed.times } : {});
    let terms = queryTerms(query);
    if (!terms.length) return annotate(new Map(candidates.map(({ repo }) => [repo.id, { score: 0, reasons: [], marks: [] }])));

    const corrections: Correction[] = [];
    let table = docs.map((doc) => terms.map((term) => scoreTerm(doc, term)));
    const fixed = terms.map((term, i) => {
      if (table.some((row) => row[i])) return term;
      const to = closestWord(term.text, (vocabulary ??= libraryWords(docs!)));
      if (!to) return term;
      corrections.push({ from: term.text, to });
      return { ...term, text: to, variants: (LEXICON.get(to) ?? []).filter((v) => v !== to) };
    });
    if (corrections.length) {
      terms = fixed;
      table = docs.map((doc) => terms.map((term) => scoreTerm(doc, term)));
    }
    const weights = terms.map((term, i) => {
      const found = table.reduce((n, row) => n + (row[i] ? 1 : 0), 0);
      // A word nobody uses says little about what is here, so it weighs as much as a fairly common one.
      const count = found || docs!.length * UNKNOWN_SHARE;
      return term.weight * Math.log(1 + (docs!.length - count + 0.5) / (count + 0.5));
    });
    const total = weights.reduce((a, b) => a + b, 0);
    const allowed = new Set(candidates);
    const typed = corrections.reduce((text, { from, to }) => text.replace(from, to), fold(parsed.terms.join(' ')));
    const scored = docs.flatMap((doc, row) => {
      if (!allowed.has(doc)) return [];
      let evidence = 0;
      let covered = 0;
      table[row].forEach((hit, i) => {
        if (!hit) return;
        evidence += weights[i] * (hit.evidence / (hit.evidence + 2));
        covered += weights[i];
      });
      const coverage = covered / total;
      if (coverage < FALLBACK_COVERAGE) return [];
      // One tag that joins two of the query's ideas ("speech recognition") is the strongest sign.
      const joined = Math.max(0, ...doc.tags.map((tag) => terms.filter((t) => t.weight === 1 && termMatch(tag.field, t).strength >= SYNONYM).length - 1));
      const name = fold(doc.repo.name);
      return [{ doc, row, coverage, score: (evidence + joined * TAG_PAIR_BONUS) * coverage + (name === typed ? NAME_BONUS.exact : name.startsWith(typed) ? NAME_BONUS.prefix : 0) }];
    });
    const full = scored.filter((s) => s.coverage > 0.99).length;
    const bar = full >= ENOUGH_FULL ? STRICT_COVERAGE : scored.some((s) => s.coverage >= MIN_COVERAGE) ? MIN_COVERAGE : 0;
    const hits = new Map(
      scored
        .filter((s) => s.coverage >= bar)
        .sort((a, b) => b.score - a.score || b.doc.repo.stargazers_count - a.doc.repo.stargazers_count)
        .map(({ doc, row, score }) => {
          const reasons = new Map<string, SearchReason>();
          const marks = new Set<string>();
          table[row].forEach((hit, i) => {
            marks.add(terms[i].text);
            if (!hit) return;
            marks.add(hit.by);
            const reason = reasonFor(doc, hit);
            reasons.set(`${reason.field}:${reason.text}`, reason);
          });
          return [doc.repo.id, { score, reasons: [...reasons.values()], marks: [...marks] }];
        }),
    );
    return annotate(hits, corrections);
  };

  return (query) => {
    if (last?.query !== query) last = { query, hits: run(query) };
    return last.hits;
  };
};
