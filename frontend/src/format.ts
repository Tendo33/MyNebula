import { html, type Raw } from './html';
import type { ClusterInfo, GraphNode } from './types';

/** Split `owner/name` with a quieter owner prefix for faster scanning. */
export const repoNameMarkup = (owner: string, name: string): Raw =>
  html`<span class="repo-owner">${owner}/</span><span class="repo-name">${name}</span>`;

/** Highlight query terms inside plain text safely (all text is HTML-escaped). */
export const highlightMatch = (text: string, query: string): Raw => {
  const terms = query
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter((term) => term.length > 0 && !term.startsWith('stars:>'));
  if (!terms.length || !text) return html`${text}`;
  const escaped = terms.map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const re = new RegExp(`(${escaped.join('|')})`, 'gi');
  const parts = text.split(re);
  if (parts.length === 1) return html`${text}`;
  return html`${parts.map((part, i) => (i % 2 === 1 ? html`<mark class="hl">${part}</mark>` : part))}`;
};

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
