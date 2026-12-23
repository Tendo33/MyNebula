import { closestToAll, leader, MAX_COMPARE, readCompareIds, splitTags } from '../compare';
import { avatarUrl, html, onAction, qs, type Raw } from '../html';
import { t } from '../i18n';
import { icon } from '../icons';
import { currentRoute, href, mirror, onRoute } from '../router';
import { normalizeTag } from '../search';
import { store } from '../store';
import type { GraphNode } from '../types';
import { avatarMarkup, copyWithFeedback, errorState, formatDate, formatInlineCode, formatRelativeAge, loadingState } from './common';

const SUGGESTIONS = 5;
const TAGS = 8;

export const compareHref = (ids: readonly number[]): string => href('/compare', { ids: ids.slice(0, MAX_COMPARE).join(',') });

export const mountCompare = (root: HTMLElement): (() => void) => {
  let ids: number[] = [];
  let query = '';

  const setIds = (next: number[]) => {
    mirror('/compare', next.length ? { ids: next.join(',') } : {}, true);
    query = '';
    render();
  };

  const suggestions = (): GraphNode[] => {
    const found = query.trim() ? [...store.search(query).keys()].filter((id) => !ids.includes(id)).slice(0, SUGGESTIONS) : closestToAll(ids, store.weightedAdjacency, SUGGESTIONS);
    return found.flatMap((id) => store.nodeById.get(id) ?? []);
  };

  const renderSuggestions = () => {
    const region = root.querySelector<HTMLElement>('[data-region="suggest"]');
    if (!region) return;
    const found = suggestions();
    region.innerHTML = html`${found.length
      ? found.map((n) => html`<button type="button" class="chip" data-act="add" data-id="${n.id}" title="${n.full_name}">${avatarMarkup(n.owner, avatarUrl(n.owner_avatar_url, 40), 'avatar avatar-xs')}<span class="truncate">${n.name}</span>${icon('plus')}</button>`)
      : query.trim() ? html`<span class="muted small">${t('search.noResults', { query: query.trim() })}</span>` : ''}`.value;
  };

  /** One line of the table. On a phone its label is a row of its own, so the columns keep the full width. */
  const line = (label: string, cells: (Raw | string)[]): Raw => html`
    <tr class="compare-label" aria-hidden="true"><td colspan="${cells.length}"><span>${label}</span></td></tr>
    <tr><th scope="row">${label}</th>${cells.map((cell) => html`<td>${cell}</td>`)}</tr>`;
  const best = (on: boolean, value: Raw | string, note: string): Raw =>
    on ? html`<strong>${value}</strong> <span class="dim small nowrap">${note}</span>` : html`${value}`;
  const tags = (list: string[]): Raw =>
    list.length ? html`<div class="badges">${list.slice(0, TAGS).map((tag) => html`<span class="badge">${tag}</span>`)}</div>` : html`<span class="dim">—</span>`;

  const table = (repos: GraphNode[]): Raw => {
    const clusters = new Map((store.data?.clusters ?? []).map((c) => [c.id, c]));
    const { shared, own } = splitTags(repos, normalizeTag);
    const mostStars = leader(repos.map((r) => r.stargazers_count));
    const newest = leader(repos.map((r) => r.last_commit_time?.slice(0, 10)));
    return html`<div class="compare-scroll"><table class="compare">
      <thead><tr>
        <td></td>
        ${repos.map((r) => html`<th scope="col">
          <div class="compare-repo">
            ${avatarMarkup(r.owner, avatarUrl(r.owner_avatar_url, 48), 'avatar avatar-sm')}
            <span class="compare-name"><span class="dim small truncate">${r.owner}</span><a class="truncate" href="${href('/', { node: String(r.id) })}" title="${r.full_name}">${r.name}</a></span>
            <button type="button" class="btn btn-ghost btn-icon btn-sm" data-act="remove" data-id="${r.id}" title="${t('compare.remove', { repo: r.name })}" aria-label="${t('compare.remove', { repo: r.name })}">${icon('x')}</button>
          </div>
        </th>`)}
      </tr></thead>
      <tbody>
        ${line(t('compare.what'), repos.map((r) => html`<p class="compare-summary">${formatInlineCode(r.ai_summary || r.description || t('common.no_description'))}</p>`))}
        ${repos.length > 1 ? line(t('compare.only'), own.map(tags)) : ''}
        ${line(t('repoDetails.stars'), repos.map((r, i) => best(i === mostStars, html`<span class="tabular">${r.stargazers_count.toLocaleString()}</span>`, t('compare.most'))))}
        ${line(t('repoDetails.updated'), repos.map((r, i) => best(i === newest, html`<span class="tabular">${r.last_commit_time ? `${formatDate(r.last_commit_time)} (${formatRelativeAge(r.last_commit_time)})` : '—'}</span>`, t('compare.newest'))))}
        ${line(t('data.language'), repos.map((r) => r.language || '—'))}
        ${repos.some((r) => r.license) ? line(t('repoDetails.license'), repos.map((r) => r.license || '—')) : ''}
        ${line(t('data.cluster'), repos.map((r) => {
          const c = r.cluster_id == null ? undefined : clusters.get(r.cluster_id);
          return c ? html`<span class="compare-topic"><span class="dot" style="--dot:${c.color}"></span>${c.name}</span>` : '—';
        }))}
        ${line(t('repoDetails.starred'), repos.map((r) => html`<span class="tabular">${formatDate(r.starred_at)}</span>`))}
        ${line(t('compare.open'), repos.map((r) => html`<div class="compare-open">
          <a class="btn btn-outline btn-sm" href="${r.html_url}" target="_blank" rel="noopener noreferrer">GitHub</a>
          <a class="btn btn-outline btn-sm" href="https://deepwiki.com/${r.full_name}" target="_blank" rel="noopener noreferrer">DeepWiki</a>
        </div>`))}
      </tbody>
    </table></div>
    ${shared.length ? html`<div class="compare-shared"><span class="dim">${t('compare.shared')}</span>${tags(shared)}</div>` : ''}`;
  };

  const render = () => {
    if (store.loading) return void (root.innerHTML = loadingState().value);
    if (store.error) return void (root.innerHTML = errorState(store.error).value);
    ids = readCompareIds(currentRoute().params, store.nodeById);
    const repos = ids.flatMap((id) => store.nodeById.get(id) ?? []);
    root.innerHTML = html`<div class="compare-page"><div class="compare-inner" style="--repos:${repos.length}">
      <div class="compare-head">
        <h1 class="page-title">${t('compare.title')}</h1>
        ${repos.length ? html`<button type="button" class="btn btn-outline" data-act="copy-link">${icon('link')}${t('common.copy_link')}</button>` : ''}
      </div>
      ${repos.length ? table(repos) : html`<p class="muted">${t('compare.empty')}</p>`}
      ${repos.length < MAX_COMPARE
        ? html`<div class="compare-add">
            <label class="search-input">${icon('search')}<input type="search" data-add placeholder="${t(repos.length ? 'compare.add' : 'data.search_placeholder')}" aria-label="${t('compare.add')}" /></label>
            <div class="chips" data-region="suggest"></div>
          </div>`
        : ''}
    </div></div>`.value;
    renderSuggestions();
  };

  render();
  const onInput = (e: Event) => {
    const input = e.target as HTMLInputElement;
    if (!input.matches('[data-add]')) return;
    query = input.value;
    renderSuggestions();
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key !== 'Enter' || e.isComposing || !(e.target as HTMLElement).matches('[data-add]') || !query.trim()) return;
    const [first] = suggestions();
    if (!first) return;
    setIds([...ids, first.id]);
    root.querySelector<HTMLInputElement>('[data-add]')?.focus();
  };
  root.addEventListener('input', onInput);
  root.addEventListener('keydown', onKey);
  const cleanups = [
    store.subscribe(['data'], render),
    onRoute((route) => {
      if (route.path !== '/compare') return;
      query = '';
      render();
    }),
    onAction(root, 'click', {
      retry: () => void store.load(),
      add: (btn) => setIds([...ids, Number(btn.dataset.id)]),
      remove: (btn) => {
        setIds(ids.filter((id) => id !== Number(btn.dataset.id)));
        qs<HTMLElement>(root, '[data-act="remove"], [data-add]')?.focus();
      },
      'copy-link': (btn) => void copyWithFeedback(location.href, btn),
    }),
  ];
  return () => {
    cleanups.forEach((fn) => fn());
    root.removeEventListener('input', onInput);
    root.removeEventListener('keydown', onKey);
  };
};
