import { html, type Raw } from '../html';
import { getLang, t } from '../i18n';
import { icon } from '../icons';
import { loadErrorDetail } from '../loadError';
export { highlightMatch, repoNameMarkup, reposToCsv } from '../format';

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

export const formatDate = (value: string | null | undefined): string => {
  if (!value) return '—';
  const zh = getLang() === 'zh';
  return new Date(value).toLocaleDateString(getLang(), { year: 'numeric', month: zh ? '2-digit' : 'short', day: zh ? '2-digit' : 'numeric' });
};

export const compactCount = (n: number): string => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

export const avatarMarkup = (owner: string, url?: string | null, cls = 'avatar'): Raw =>
  url
    ? html`<img class="${cls}" src="${url}" alt="" loading="lazy" />`
    : html`<span class="${cls} ${cls}-fallback" aria-hidden="true">${(owner[0] ?? '?').toUpperCase()}</span>`;

export const downloadFile = (filename: string, content: string, mime: string): void => {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
};

/** Copy text to clipboard and animate a spring check icon on the button. */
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
