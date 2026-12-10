import { html, type Raw } from './html';
import { extractHighlightTerms } from './search';
import type { ClusterInfo, GraphNode } from './types';

/** Strip single-line Markdown code backticks for plain-text previews and tooltips. */
export const stripInlineCode = (text: string): string => text.replace(/`([^`\n]+)`/g, '$1');

/** Render balanced single-line `` `code` `` spans as `<code>` while HTML-escaping all text. */
export const formatInlineCode = (text: string): Raw => {
  if (!text.includes('`')) return html`${text}`;
  const parts = text.split(/`([^`\n]+)`/g);
  if (parts.length === 1) return html`${text}`;
  return html`${parts.map((part, i) => (i % 2 === 1 ? html`<code class="inline-code">${part}</code>` : part))}`;
};

/** Highlight query terms inside plain text safely (all text is HTML-escaped). */
export const highlightMatch = (text: string, query: string): Raw => {
  const terms = extractHighlightTerms(query);
  if (!terms.length || !text) return html`${text}`;
  const escaped = terms.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const re = new RegExp(`(${escaped.join('|')})`, 'gi');
  const parts = text.split(re);
  if (parts.length === 1) return html`${text}`;
  return html`${parts.map((part, i) => (i % 2 === 1 ? html`<mark class="hl">${part}</mark>` : part))}`;
};

/** Split `owner/name` with a quieter owner prefix for faster scanning; highlights matches when `query` is set. */
export const repoNameMarkup = (owner: string, name: string, query = ''): Raw =>
  query.trim()
    ? html`<span class="repo-owner">${highlightMatch(owner, query)}/</span><span class="repo-name">${highlightMatch(name, query)}</span>`
    : html`<span class="repo-owner">${owner}/</span><span class="repo-name">${name}</span>`;

const FORMULA_PREFIX = /^[\s]*[=+\-@\t\r]/;

const csvCell = (value: string | number | null | undefined): string => {
  let text = String(value ?? '');
  if (typeof value === 'string' && FORMULA_PREFIX.test(text)) text = `'${text}`;
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
};

/** RFC-4180 CSV with UTF-8 BOM so Excel and Numbers open CJK summaries cleanly. */
export const reposToCsv = (nodes: GraphNode[], clusters: ClusterInfo[]): string => {
  const clusterName = new Map(clusters.map((c) => [c.id, c.name]));
  const header = ['full_name', 'url', 'stars', 'language', 'cluster', 'starred_at', 'last_commit', 'summary', 'description', 'topics'];
  const rows = nodes.map((n) => [
    n.full_name,
    n.html_url,
    n.stargazers_count,
    n.language ?? '',
    n.cluster_id != null ? (clusterName.get(n.cluster_id) ?? '') : '',
    n.starred_at ?? '',
    n.last_commit_time ?? '',
    n.ai_summary ?? '',
    n.description ?? '',
    [...(n.topics ?? []), ...(n.ai_tags ?? [])].join('; '),
  ]);
  return `\uFEFF${[header, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n')}\r\n`;
};

const mdEscape = (text: string): string => text.replace(/[[\]]/g, '\\$&').replace(/\r?\n+/g, ' ').trim();
const mdUrl = (url: string): string => url.replace(/\)/g, '%29').replace(/\s+/g, '');
const compactStars = (n: number): string => (n >= 1000 ? `${(n / 1000).toFixed(1).replace(/\.0$/, '')}k` : String(n));

/** Export repositories as a GitHub-flavored Awesome-list Markdown document grouped by cluster. */
export const reposToMarkdown = (nodes: GraphNode[], clusters: ClusterInfo[], title = 'MyNebula Stars'): string => {
  const clusterById = new Map(clusters.map((c) => [c.id, c]));
  const grouped = new Map<number | null, GraphNode[]>();
  for (const n of nodes) {
    const key = n.cluster_id != null && clusterById.has(n.cluster_id) ? n.cluster_id : null;
    let bucket = grouped.get(key);
    if (!bucket) grouped.set(key, (bucket = []));
    bucket.push(n);
  }
  const sections = [...grouped.entries()].sort(([idA, a], [idB, b]) => {
    if (idA === null) return 1;
    if (idB === null) return -1;
    return b.length - a.length || (clusterById.get(idA)?.name ?? '').localeCompare(clusterById.get(idB)?.name ?? '');
  });

  const lines: string[] = [`# ${mdEscape(title)}`, '', `> ${nodes.length} repositories`, ''];
  for (const [cid, items] of sections) {
    const cluster = cid != null ? clusterById.get(cid) : undefined;
    lines.push(`## ${cluster ? mdEscape(cluster.name) : 'Other'} (${items.length})`);
    if (cluster?.description) lines.push('', cluster.description.replace(/\r?\n+/g, ' ').trim());
    lines.push('');
    const ordered = [...items].sort((a, b) => b.stargazers_count - a.stargazers_count || a.full_name.localeCompare(b.full_name));
    for (const r of ordered) {
      const meta = [`★ ${compactStars(r.stargazers_count)}`, r.language, r.archived ? 'Archived' : null].filter(Boolean).join(' · ');
      const desc = (r.ai_summary || r.description || '').replace(/\r?\n+/g, ' ').trim();
      const link = r.html_url ? `[${mdEscape(r.full_name)}](${mdUrl(r.html_url)})` : mdEscape(r.full_name);
      lines.push(`- **${link}** (${meta})${desc ? ` — ${desc}` : ''}`);
    }
    lines.push('');
  }
  return `${lines.join('\n').trimEnd()}\n`;
};
