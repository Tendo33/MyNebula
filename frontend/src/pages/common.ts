import { html, type Raw } from '../html';
import { getLang, t } from '../i18n';
import { icon } from '../icons';
import { reposToCsv, reposToMarkdown, reposToObsidianCanvas } from '../format';
import { renderSelect, setSelectValue } from '../select';
import { site } from '../site';
import { store } from '../store';
import type { GraphNode } from '../types';
import { loadErrorDetail } from '../loadError';
import type { SearchHit, SearchHits } from '../searchIndex';
export { formatInlineCode, highlightMatch, repoNameMarkup, stripInlineCode } from '../format';

export const loadingState = (): Raw =>
  html`<div class="center-state loading-delay" role="status"><span class="spinner"></span><span class="muted">${t('common.loading')}</span></div>`;

export const errorState = (message?: string | null): Raw => {
  const detail = loadErrorDetail(message);
  return html`<div class="center-state" role="alert">
    <span class="empty-icon">${icon('alert')}</span>
    <h2 class="empty-title">${t('common.load_failed_title')}</h2>
    <p class="muted">${t('common.load_failed')}</p>
    ${detail ? html`<p class="dim small tabular">${detail}</p>` : ''}
    <button class="btn btn-primary" data-act="retry">${t('common.retry')}</button>
  </div>`;
};

export const emptyState = (iconName: string, title: string, hint: string): Raw =>
  html`<div class="center-state">
    <span class="empty-icon">${icon(iconName)}</span>
    <h2 class="empty-title">${title}</h2>
    <p class="muted">${hint}</p>
    <a class="btn btn-primary" href="#/settings">${t('common.sync_now')}</a>
  </div>`;

/** Why a repository is in the results: the tags, name, or summary words that matched. */
export const searchReasons = (hit: SearchHit | undefined, limit = 3): Raw => {
  if (!hit?.reasons.length) return html``;
  const byField = new Map<string, string[]>();
  for (const { field, text } of hit.reasons.slice(0, limit)) byField.set(field, [...(byField.get(field) ?? []), text]);
  const comma = getLang() === 'zh' ? '、' : ', ';
  return html`<span class="search-reasons">${t('search.matched')} ${[...byField].map(([field, texts], i) => html`${i ? ' · ' : ''}<span class="dim">${t(`search.in_${field}`)}</span> ${texts.join(comma)}`)}</span>`;
};

/** Says out loud how the query was read: which time it means, and which misspelled word was read as another one. */
export const searchNote = (hits: SearchHits): string => {
  const times = (hits.times ?? []).map(({ field, from, to, not }) => {
    const day = (iso: string) => formatDate(`${iso}T12:00:00`);
    const range = from && to ? (from === to ? day(from) : `${day(from)} — ${day(to)}`) : t(from ? 'search.time_since' : 'search.time_before', { date: day((from ?? to)!) });
    return t(`search.time_${field}`, { range: not ? t('search.time_not', { range }) : range });
  });
  const corrected = hits.corrections?.length
    ? [t('search.corrected', { from: hits.corrections.map((c) => c.from).join(' '), to: hits.corrections.map((c) => c.to).join(' ') })]
    : [];
  return [...times, ...corrected].join(' ');
};

export const formatDate = (value: string | null | undefined): string => {
  if (!value) return '—';
  const zh = getLang() === 'zh';
  return new Date(value).toLocaleDateString(getLang(), { year: 'numeric', month: zh ? '2-digit' : 'short', day: zh ? '2-digit' : 'numeric' });
};

/** Compact relative age for timestamps (e.g. "3d ago", "2mo ago", "2y ago" / "3天前", "2个月前"). */
export const formatRelativeAge = (value: string | null | undefined, nowMs = Date.now()): string => {
  if (!value) return '';
  const ts = Date.parse(value);
  if (!Number.isFinite(ts)) return '';
  const diffDays = Math.floor((nowMs - ts) / 86_400_000);
  if (diffDays < 0) return '';
  const zh = getLang() === 'zh';
  if (diffDays === 0) return zh ? '今天' : 'today';
  if (diffDays < 30) return zh ? `${diffDays}天前` : `${diffDays}d ago`;
  if (diffDays < 365) {
    const months = Math.min(11, Math.floor(diffDays / 30));
    return zh ? `${months}个月前` : `${months}mo ago`;
  }
  const years = Math.floor(diffDays / 365);
  return zh ? `${years}年前` : `${years}y ago`;
};

export const compactCount = (n: number): string => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

export const avatarMarkup = (owner: string, url?: string | null, cls = 'avatar'): Raw =>
  url
    ? html`<img class="${cls}" src="${url}" alt="" loading="lazy" />`
    : html`<span class="${cls} ${cls}-fallback" aria-hidden="true">${(owner[0] ?? '?').toUpperCase()}</span>`;

export const downloadFile = (filename: string, content: string | Blob, mime: string): void => {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
};

export type ExportFormat = 'csv' | 'md' | 'canvas' | 'json';
const EXPORT_LABELS: Record<ExportFormat, string> = { csv: 'common.export_csv', md: 'common.export_md', canvas: 'common.export_canvas', json: 'common.export_json' };

export const exportRepos = (format: ExportFormat, repos: GraphNode[]): void => {
  const { data } = store;
  if (!data || !repos.length) return;
  const name = `mynebula-stars-${new Date().toISOString().slice(0, 10)}`;
  if (format === 'csv') downloadFile(`${name}.csv`, reposToCsv(repos, data.clusters), 'text/csv;charset=utf-8');
  else if (format === 'md') downloadFile(`${name}.md`, reposToMarkdown(repos, data.clusters, site.name), 'text/markdown;charset=utf-8');
  else if (format === 'canvas') downloadFile(`${name}.canvas`, reposToObsidianCanvas(repos, data.edges, data.clusters), 'application/json;charset=utf-8');
  else downloadFile(name.replace('stars', 'graph') + '.json', JSON.stringify(data, null, 2), 'application/json;charset=utf-8');
};

/** The single export control: picking a format downloads it. Handle its `change` event with `readExportMenu`. */
export const exportMenu = (formats: ExportFormat[]): Raw =>
  renderSelect({
    attrs: html`data-export`,
    className: 'select-action',
    ariaLabel: t('common.export'),
    value: '',
    displayLabel: t('common.export'),
    options: formats.map((f) => ({ value: f, label: t(EXPORT_LABELS[f]) })),
  });

/** The chosen format when `target` is the export menu, which then goes back to its resting label. */
export const readExportMenu = (target: HTMLElement): ExportFormat | null => {
  if (!(target instanceof HTMLButtonElement) || !target.matches('[data-export]')) return null;
  const format = target.value as ExportFormat;
  setSelectValue(target, '', t('common.export'));
  return format;
};

/** Copy text to clipboard and swap the button's icon for a check. */
export const copyWithFeedback = async (text: string, button: HTMLElement): Promise<void> => {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    return;
  }
  if (button.dataset.copied === 'true') return;
  const priorHtml = button.innerHTML;
  const priorLabel = button.getAttribute('aria-label');
  button.dataset.copied = 'true';
  button.innerHTML = icon('check').value;
  button.setAttribute('aria-label', t('common.copied'));
  window.setTimeout(() => {
    if (!button.isConnected) return;
    delete button.dataset.copied;
    button.innerHTML = priorHtml;
    if (priorLabel != null) button.setAttribute('aria-label', priorLabel);
  }, 1500);
};

/** Shared Up/Down/Home/End roving keyboard navigation for button/row lists. */
export const arrowListNav = (e: KeyboardEvent, selector: string, root: HTMLElement): boolean => {
  if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return false;
  const items = [...root.querySelectorAll<HTMLElement>(selector)].filter((el) => !el.hidden && el.offsetParent !== null);
  const idx = items.indexOf(e.target as HTMLElement);
  if (idx < 0 || !items.length) return false;
  e.preventDefault();
  const next = e.key === 'Home' ? 0 : e.key === 'End' ? items.length - 1 : (idx + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
  items[next]?.focus();
  return true;
};

/** Snapshot active focus (and input selection) inside `root` across an innerHTML re-render. */
export const preserveFocus = (root: HTMLElement, render: () => void, focusKey?: (el: HTMLElement) => string | null): void => {
  const active = document.activeElement instanceof HTMLElement && root.contains(document.activeElement) ? document.activeElement : null;
  const key = active ? (focusKey?.(active) ?? (active.id ? `#${CSS.escape(active.id)}` : active.dataset.act ? `[data-act="${CSS.escape(active.dataset.act)}"]` : null)) : null;
  const sel = active instanceof HTMLInputElement ? [active.selectionStart, active.selectionEnd] : null;
  render();
  if (!key) return;
  const next = root.querySelector<HTMLElement>(key);
  if (!next) return;
  next.focus({ preventScroll: true });
  if (sel && next instanceof HTMLInputElement && sel[0] != null) next.setSelectionRange(sel[0], sel[1] ?? sel[0]);
};

export const reducedMotion = (): boolean => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Play an exit class transition before removing an element, respecting prefers-reduced-motion. */
export const exitThenRemove = (el: HTMLElement | null, exitClass = 'is-exiting', fallbackMs = 180): void => {
  if (!el || !el.isConnected) return;
  if (reducedMotion()) {
    el.remove();
    return;
  }
  el.classList.add(exitClass);
  let done = false;
  const finish = () => {
    if (done) return;
    done = true;
    el.remove();
  };
  el.addEventListener('transitionend', finish, { once: true });
  window.setTimeout(finish, fallbackMs);
};
