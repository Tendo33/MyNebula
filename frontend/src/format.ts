import { html, type Raw } from './html';
import { queryTerms } from './searchIndex';
import type { ClusterInfo, GraphEdge, GraphNode } from './types';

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
export const highlightMatch = (text: string, query: string | readonly string[]): Raw => {
  const terms = typeof query === 'string' ? queryTerms(query).map((term) => term.text) : query;
  if (!terms.length || !text) return html`${text}`;
  const patterns = [...terms]
    .sort((a, b) => b.length - a.length)
    .map((term) => {
      const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/ /g, '[-_ /]+');
      // "run" should light up in "running", not in "prune".
      return /^[a-z0-9]{1,3}$/.test(term) ? `(?<![a-z0-9])${escaped}` : escaped;
    });
  const parts = text.split(new RegExp(`(${patterns.join('|')})`, 'gi'));
  if (parts.length === 1) return html`${text}`;
  return html`${parts.map((part, i) => (i % 2 === 1 ? html`<mark class="hl">${part}</mark>` : part))}`;
};

/** Split `owner/name` with a quieter owner prefix for faster scanning; highlights matches when `query` is set. */
export const repoNameMarkup = (owner: string, name: string, query: string | readonly string[] = ''): Raw =>
  query.length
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

export interface ObsidianCanvasNode {
  id: string;
  type: 'group' | 'text';
  x: number;
  y: number;
  width: number;
  height: number;
  color?: string;
  label?: string;
  text?: string;
}

export interface ObsidianCanvasEdge {
  id: string;
  fromNode: string;
  toNode: string;
  label?: string;
}

export interface ObsidianCanvasDocument {
  nodes: ObsidianCanvasNode[];
  edges: ObsidianCanvasEdge[];
}

/**
 * Export repositories and their strongest semantic edges as an Obsidian JSON Canvas 1.0 document.
 * Drop the `.canvas` file straight into any Obsidian Vault to browse clusters visually.
 */
export const reposToObsidianCanvas = (
  nodes: GraphNode[],
  edges: GraphEdge[],
  clusters: ClusterInfo[],
): string => {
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

  const CARD_W = 300;
  const CARD_H = 148;
  const GAP_X = 28;
  const GAP_Y = 24;
  const PAD = 36;
  const GROUP_GAP_X = 96;
  const GROUP_GAP_Y = 96;
  const GROUPS_PER_ROW = 3;

  const canvasNodes: ObsidianCanvasNode[] = [];
  const exportedIdSet = new Set<number>();

  let colIdx = 0;
  let cursorX = 0;
  let cursorY = 0;
  let rowMaxH = 0;

  for (const [cid, items] of sections) {
    const cluster = cid != null ? clusterById.get(cid) : undefined;
    const ordered = [...items].sort((a, b) => b.stargazers_count - a.stargazers_count || a.full_name.localeCompare(b.full_name));
    const cols = Math.min(3, Math.max(1, Math.ceil(Math.sqrt(ordered.length))));
    const rows = Math.ceil(ordered.length / cols);
    const groupW = PAD * 2 + cols * CARD_W + (cols - 1) * GAP_X;
    const groupH = PAD * 2 + rows * CARD_H + (rows - 1) * GAP_Y;

    if (colIdx >= GROUPS_PER_ROW) {
      colIdx = 0;
      cursorX = 0;
      cursorY += rowMaxH + GROUP_GAP_Y;
      rowMaxH = 0;
    }

    canvasNodes.push({
      id: `group-${cid ?? 'other'}`,
      type: 'group',
      x: cursorX,
      y: cursorY,
      width: groupW,
      height: groupH,
      label: cluster ? `${cluster.name} (${ordered.length})` : `Other (${ordered.length})`,
      ...(cluster?.color ? { color: cluster.color } : {}),
    });

    for (let i = 0; i < ordered.length; i += 1) {
      const r = ordered[i];
      exportedIdSet.add(r.id);
      const gx = i % cols;
      const gy = Math.floor(i / cols);
      const meta = [`★ ${compactStars(r.stargazers_count)}`, r.language].filter(Boolean).join(' · ');
      const desc = (r.ai_summary || r.description || '').replace(/\r?\n+/g, ' ').trim();
      const tags = (r.ai_tags?.length ? r.ai_tags : r.topics ?? []).slice(0, 4).map((tag) => `#${tag.replace(/\s+/g, '-')}`).join(' ');
      const header = r.html_url ? `### [${mdEscape(r.full_name)}](${mdUrl(r.html_url)})` : `### ${mdEscape(r.full_name)}`;
      const body = [header, meta ? `*${meta}*` : '', desc, tags].filter(Boolean).join('\n\n');

      canvasNodes.push({
        id: `repo-${r.id}`,
        type: 'text',
        x: cursorX + PAD + gx * (CARD_W + GAP_X),
        y: cursorY + PAD + gy * (CARD_H + GAP_Y),
        width: CARD_W,
        height: CARD_H,
        text: body,
      });
    }

    cursorX += groupW + GROUP_GAP_X;
    rowMaxH = Math.max(rowMaxH, groupH);
    colIdx += 1;
  }

  // Keep strongest unique undirected edges (up to 3 per node, max 400 edges) so Obsidian Canvas stays snappy
  const deg = new Map<number, number>();
  const seenPairs = new Set<string>();
  const sortedEdges = [...edges]
    .filter(([source, target]) => exportedIdSet.has(source) && exportedIdSet.has(target) && source !== target)
    .sort((a, b) => b[2] - a[2]);

  const canvasEdges: ObsidianCanvasEdge[] = [];
  for (const [source, target, weight] of sortedEdges) {
    if (canvasEdges.length >= 400) break;
    const pairKey = source < target ? `${source}:${target}` : `${target}:${source}`;
    if (seenPairs.has(pairKey)) continue;
    const da = deg.get(source) ?? 0;
    const db = deg.get(target) ?? 0;
    if (da >= 3 || db >= 3) continue;
    seenPairs.add(pairKey);
    deg.set(source, da + 1);
    deg.set(target, db + 1);
    canvasEdges.push({
      id: `edge-${source}-${target}`,
      fromNode: `repo-${source}`,
      toNode: `repo-${target}`,
      label: `${Math.round(weight * 100)}%`,
    });
  }

  const doc: ObsidianCanvasDocument = { nodes: canvasNodes, edges: canvasEdges };
  return `${JSON.stringify(doc, null, 2)}\n`;
};
