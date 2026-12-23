import { focusRelatedItem, focusRelatedTab, moveRelatedItem, moveRelatedTab, openFromKey, renderDetails, type DetailsState } from '../graph/details';
import { currentClusters, readCsvParam } from '../graph/route';
import { avatarUrl, html, onAction, qs, type Raw } from '../html';
import { t } from '../i18n';
import { icon } from '../icons';
import { currentRoute, href, mirror, onRoute, openedFrom } from '../router';
import { renderSelect, setSelectValue } from '../select';
import { site } from '../site';
import { store } from '../store';
import { UNCATEGORIZED_LIST_ID, type ClusterInfo, type GraphNode } from '../types';
import { arrowListNav, avatarMarkup, compactCount, copyWithFeedback, correctionNote, errorState, exportMenu, exportRepos, formatDate, highlightMatch, loadingState, preserveFocus, readExportMenu, reducedMotion, repoNameMarkup, searchReasons, stripInlineCode } from './common';
import {
  DATA_PAGE_SIZES,
  filterRepos,
  firstSort,
  nextSort,
  pageContaining,
  readLanguages,
  readLists,
  readMonth,
  readPage,
  readPageSize,
  readSort,
  sortForQuery,
  sortRepos,
  starMonth,
  writeLanguages,
  writeLists,
  writeSort,
  type DataQuery,
  type SortField,
} from './dataQuery';

const SORT_OPTIONS: [SortField, string][] = [
  ['relevance', 'data.relevance'],
  ['starred_at', 'data.starred_date'],
  ['name', 'data.repository'],
  ['stargazers_count', 'data.stars'],
  ['language', 'data.language'],
  ['cluster', 'data.cluster'],
  ['summary', 'data.summary'],
  ['last_commit_time', 'data.last_commit'],
];

const parseClusters = (p: URLSearchParams) => new Set(readCsvParam(p, 'clusters', 'cluster').map((v) => Number.parseInt(v, 10)).filter(Number.isFinite));
const parseNode = (p: URLSearchParams) => {
  const id = Number.parseInt(p.get('node') ?? '', 10);
  return Number.isFinite(id) ? id : null;
};

const clusterTag = (c: ClusterInfo | undefined, on = false): Raw =>
  c ? html`<button type="button" class="cluster-tag" data-act="cluster" data-id="${c.id}" aria-pressed="${on}" title="${t('search.filter_by_cluster', { cluster: c.name })}"><span class="dot" style="--dot:${c.color}"></span><span class="truncate">${c.name}</span></button>` : html`<span class="dim">—</span>`;

const languageButton = (lang: string | null | undefined, on: boolean): Raw =>
  lang ? html`<button type="button" class="cluster-tag" data-act="language" data-id="${lang}" aria-pressed="${on}" title="${t('search.filter_by_language', { language: lang })}">${lang}</button>` : html`<span class="dim">—</span>`;

const monthButton = (starredAt: string | null | undefined, selected: string | null): Raw => {
  const m = starMonth(starredAt);
  return m ? html`<button type="button" class="cluster-tag tabular" data-act="month" data-id="${m}" aria-pressed="${selected === m}" title="${t('search.filter_by_month', { month: m })}">${formatDate(starredAt)}</button>` : html`<span class="dim">—</span>`;
};

export const mountData = (root: HTMLElement): (() => void) => {
  const route = currentRoute();
  let sort = readSort(route.params);
  let page = readPage(route.params);
  let pageSize = readPageSize(route.params);
  const q: DataQuery & { lists: Set<string> } = {
    query: route.params.get('q') ?? '',
    clusters: parseClusters(route.params),
    languages: new Set(readLanguages(route.params)),
    lists: new Set(readLists(route.params)),
    month: readMonth(route.params),
    topic: route.params.get('topic'),
  };
  let selectedId = parseNode(route.params);
  let renderedDetailsId: number | null = null;
  let detailsClearTimer = 0;
  const details: DetailsState = { relatedTab: 'similar', graphLink: true };
  const el = (selector: string) => qs<HTMLElement>(root, selector);

  const syncTitle = () => {
    const node = selectedId != null ? store.nodeById.get(selectedId) : undefined;
    document.title = node ? `${node.name} · ${t('nav.data')} · ${site.name}` : `${t('nav.data')} · ${site.name}`;
  };

  let cache: { nodes: GraphNode[]; key: string; rows: GraphNode[]; ids: number[]; counts: Map<number, number> } | undefined;
  const queryResults = () => {
    const nodes = store.nodes;
    if (store.data) q.clusters = new Set(currentClusters(q.clusters, store.data));
    const key = JSON.stringify([q.query, [...q.clusters], [...q.languages], [...q.lists], q.month, q.topic, sort.field, sort.direction]);
    if (cache?.nodes === nodes && cache.key === key) return cache;
    const hits = store.search(q.query);
    const matches = filterRepos(nodes, { ...q, clusters: new Set() }, hits);
    const counts = new Map<number, number>();
    for (const { cluster_id: id } of matches) if (id != null) counts.set(id, (counts.get(id) ?? 0) + 1);
    const rows = sortRepos(q.clusters.size ? matches.filter((n) => n.cluster_id != null && q.clusters.has(n.cluster_id)) : matches, sort, hits);
    return (cache = { nodes, key, rows, ids: rows.map((n) => n.id), counts });
  };

  const setQuery = (next: string) => {
    sort = sortForQuery(sort, q.query, next);
    q.query = next;
  };

  const urlParams = (nodeId = selectedId) => {
    const p = new URLSearchParams();
    if (q.query.trim()) p.set('q', q.query.trim());
    const clusters = [...q.clusters].sort((a, b) => a - b);
    if (clusters.length === 1) p.set('cluster', String(clusters[0]));
    else if (clusters.length > 1) p.set('clusters', clusters.join(','));
    if (q.month) p.set('month', q.month);
    if (q.topic) p.set('topic', q.topic);
    writeLanguages(p, q.languages);
    writeLists(p, q.lists);
    if (nodeId != null) p.set('node', String(nodeId));
    writeSort(p, sort);
    if (page > 1) p.set('page', String(page));
    if (pageSize !== DATA_PAGE_SIZES[0]) p.set('size', String(pageSize));
    return p;
  };
  const syncUrl = (push = false) => mirror('/data', urlParams(), push);
  /** Address of the list on its own, with no repository open. */
  const listHref = () => href('/data', urlParams(null));

  const hitOf = (r: GraphNode) => (q.query.trim() ? store.search(q.query).get(r.id) : undefined);
  const marksOf = (r: GraphNode) => hitOf(r)?.marks ?? [];

  const activeFilters = () => Boolean(q.clusters.size || q.languages.size || q.lists.size || q.query.trim() || q.month || q.topic);

  const sortHeader = (label: string, field: SortField, cls = '') => {
    const active = sort.field === field;
    const dir = active ? (sort.direction === 'asc' ? 'ascending' : 'descending') : 'none';
    return html`<th scope="col" class="${cls}" aria-sort="${dir}">
      <button type="button" class="sort-btn ${active ? 'on' : ''}" data-act="sort" data-field="${field}">
        ${label}<span class="sort-chev">${icon('chevronDown', 'icon sort-icon')}</span>
      </button>
    </th>`;
  };

  const renderFrame = () => {
    if (store.loading) return void (root.innerHTML = loadingState().value);
    if (store.error) return void (root.innerHTML = errorState(store.error).value);
    root.innerHTML = html`<div class="data-page">
      <div class="data-main">
        <div class="data-head">
          <h1 class="page-title">${t('data.title')}</h1>
          <span class="data-count muted tabular" data-region="count" aria-live="polite"></span>
          <div class="data-toolbar">
            <label class="search-input data-search">
              ${icon('search')}
              <input type="search" data-search placeholder="${t('data.search_placeholder')}" aria-label="${t('data.search_placeholder')}" />
              <button type="button" class="search-clear" data-act="clear-search" aria-label="${t('common.clear_search')}" hidden>${icon('x')}</button>
            </label>
            <div class="data-selects" data-region="selects"></div>
            <div class="mobile-sort">
              ${renderSelect({
                attrs: html`data-sort-field`,
                ariaLabel: t('data.sort'),
                value: sort.field,
                options: SORT_OPTIONS.map(([v, l]) => ({ value: v, label: t(l) })),
              })}
              <button class="btn btn-outline btn-icon" data-act="sort-dir" aria-label="${t('data.sort_direction')}" data-region="sort-dir"></button>
            </div>
            <span data-region="clear"></span>
          </div>
          <span class="data-export" data-region="export">${exportMenu(['csv', 'md', 'canvas'])}</span>
        </div>
        <div class="data-chips" data-region="chips"></div>
        <div class="data-body" data-region="table"></div>
        <div class="data-pager" data-region="pager"></div>
      </div>
      <section class="data-details" id="data-details" data-region="details" aria-label="${t('common.overview')}"></section>
    </div>`.value;
    (el('[data-search]') as HTMLInputElement).value = q.query;
    const clearBtn = root.querySelector<HTMLElement>('[data-act="clear-search"]');
    if (clearBtn) clearBtn.hidden = !q.query;
    renderResults();
    renderDetailsRegion();
  };

  const renderDetailsRegion = () => {
    const region = root.querySelector<HTMLElement>('[data-region="details"]');
    if (!region) return;
    const node = selectedId != null ? store.nodeById.get(selectedId) : undefined;
    window.clearTimeout(detailsClearTimer);
    const focusInside = document.activeElement instanceof HTMLElement && region.contains(document.activeElement);
    root.querySelector('.data-page')?.classList.toggle('has-details', Boolean(node));
    syncTitle();
    if (!node) {
      renderedDetailsId = null;
      region.inert = true;
      if (focusInside) {
        (root.querySelector<HTMLElement>('[data-row].is-selected .repo-link') ?? root.querySelector<HTMLElement>('[data-search]'))?.focus({ preventScroll: true });
      }
      if (reducedMotion()) region.innerHTML = '';
      else detailsClearTimer = window.setTimeout(() => {
        if (selectedId == null || !store.nodeById.has(selectedId)) region.innerHTML = '';
      }, 240);
      return;
    }
    const sameRepo = renderedDetailsId === node.id;
    const prevScroll = sameRepo ? (region.querySelector<HTMLElement>('.details-body')?.scrollTop ?? 0) : 0;
    renderedDetailsId = node.id;
    region.inert = false;
    const { ids } = queryResults();
    const idx = ids.indexOf(node.id);
    const nav = idx >= 0 && ids.length > 1 ? { hasPrev: idx > 0, hasNext: idx < ids.length - 1 } : undefined;
    region.innerHTML = renderDetails(node, { ...details, topic: q.topic, month: q.month, nav, languages: q.languages, lists: q.lists, clusters: q.clusters }).value;
    if (sameRepo && prevScroll > 0) {
      const body = region.querySelector<HTMLElement>('.details-body');
      if (body) body.scrollTop = prevScroll;
    }
  };

  const stepSelectedRepo = (delta: -1 | 1) => {
    const { ids } = queryResults();
    if (!ids.length) return;
    const idx = selectedId == null ? -1 : ids.indexOf(selectedId);
    const next = idx < 0 ? (delta > 0 ? 0 : ids.length - 1) : idx + delta;
    if (next >= 0 && next < ids.length) select(ids[next]);
  };

  const markSelectedRow = () =>
    root.querySelectorAll<HTMLElement>('[data-row]').forEach((row) => row.classList.toggle('is-selected', Number(row.dataset.row) === selectedId));

  /** Opening a repository, or following a related one, is a step Back can undo. Moving along the list is not. */
  const select = (id: number | null, follow = false) => {
    const push = id != null && id !== selectedId && (selectedId == null || follow);
    const fromRelated = document.activeElement instanceof HTMLElement && document.activeElement.classList.contains('related-item') && root.contains(document.activeElement);
    if (id !== selectedId) details.relatedTab = 'similar';
    selectedId = id;
    const nextPage = id == null ? null : pageContaining(queryResults().ids, id, pageSize);
    if (nextPage != null && nextPage !== page) {
      page = nextPage;
      syncUrl(push);
      renderResults(false);
    } else {
      markSelectedRow();
      // Closing onto the list it was opened from steps back, so no duplicate entry is left behind.
      if (id == null && openedFrom() === listHref()) history.back();
      else syncUrl(push);
    }
    if (id != null) [...root.querySelectorAll<HTMLElement>(`[data-row="${id}"]`)].find((r) => r.offsetParent !== null)?.scrollIntoView({ block: 'nearest' });
    renderDetailsRegion();
    if (fromRelated && id != null) focusRelatedItem(root);
  };

  const focusKey = (active: HTMLElement): string | null => {
    if (active.matches('[data-search]') || active.closest('[data-region="details"]')) return null;
    if (active.matches('[data-page-size]')) return '[data-page-size]';
    if (active.matches('[data-filter-lang]')) return '[data-filter-lang]';
    if (active.matches('[data-filter-list]')) return '[data-filter-list]';
    const act = active.dataset.act;
    if (!act) return null;
    const f = active.dataset.field ? `[data-field="${CSS.escape(active.dataset.field)}"]` : '';
    const id = active.dataset.id ? `[data-id="${CSS.escape(active.dataset.id)}"]` : '';
    return `[data-act="${CSS.escape(act)}"]${f}${id}`;
  };

  const renderResults = (rebuildChips = true) => {
    if (!root.querySelector('[data-region="table"]')) return;
    preserveFocus(root, () => {
      const all = store.nodes;
      const clusters = store.data?.clusters ?? [];
      const clusterMap = new Map(clusters.map((c) => [c.id, c]));
      const { rows: filtered, counts: clusterCounts } = queryResults();
      const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
      if (page > totalPages) {
        page = totalPages;
        syncUrl();
      }
      const offset = (page - 1) * pageSize;
      const rows = filtered.slice(offset, offset + pageSize);

      setSelectValue(el('[data-sort-field]'), sort.field);
      el('[data-region="sort-dir"]').innerHTML = icon(sort.direction === 'asc' ? 'arrowUp' : 'arrowDown').value;
      const clearBtn = root.querySelector<HTMLElement>('[data-act="clear-search"]');
      if (clearBtn) clearBtn.hidden = !q.query;

      const corrected = correctionNote(store.search(q.query));
      const totalStars = filtered.reduce((s, r) => s + r.stargazers_count, 0);
      const starsStr = totalStars >= 1_000_000 ? `${(totalStars / 1_000_000).toFixed(1).replace(/\.0$/, '')}M` : compactCount(totalStars);
      el('[data-region="count"]').innerHTML = html`${all.length ? html`<span>${t('data.shown_of_total', { shown: filtered.length, total: all.length })}</span>` : ''}
        ${filtered.length ? html`<span class="stars dim hide-sm">${icon('star')}${starsStr}</span>` : ''}`.value;
      el('[data-region="clear"]').innerHTML = activeFilters() ? html`<button class="link-btn" data-act="clear">${t('common.clear_filters')}</button>`.value : '';
      el('[data-region="export"]').hidden = !filtered.length;

      const starLists = store.data?.star_lists ?? [];
      const listMap = new Map(starLists.map((l) => [l.id, l]));
      if (rebuildChips) {
        const langCounts = new Map<string, number>();
        for (const n of all) if (n.language) langCounts.set(n.language, (langCounts.get(n.language) ?? 0) + 1);
        const topLangs = [...langCounts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
        const activeLang = q.languages.size === 1 ? [...q.languages][0] : '';
        const activeList = q.lists.size === 1 ? [...q.lists][0] : '';
        el('[data-region="selects"]').innerHTML = html`
          ${topLangs.length
            ? renderSelect({
                attrs: html`data-filter-lang`,
                className: `data-select${q.languages.size ? ' is-active' : ''}`,
                ariaLabel: t('data.language'),
                value: activeLang,
                displayLabel: q.languages.size > 1 ? t('data.selected_languages', { count: q.languages.size }) : undefined,
                selectedValues: q.languages.size > 1 ? q.languages : undefined,
                options: [
                  { value: '', label: t('data.all_languages') },
                  ...topLangs.map(([l, c]) => ({ value: l, label: l, count: c })),
                ],
              })
            : ''}
          ${starLists.length
            ? renderSelect({
                attrs: html`data-filter-list`,
                className: `data-select${q.lists.size ? ' is-active' : ''}`,
                ariaLabel: t('graph.my_lists'),
                value: activeList,
                displayLabel: q.lists.size > 1 ? t('data.selected_lists', { count: q.lists.size }) : undefined,
                selectedValues: q.lists.size > 1 ? q.lists : undefined,
                options: [
                  { value: '', label: t('data.all_lists') },
                  ...starLists.map((l) => ({
                    value: l.id,
                    label: l.id === UNCATEGORIZED_LIST_ID ? t('graph.uncategorized') : l.name,
                    count: l.repo_count,
                  })),
                ],
              })
            : ''}`.value;

        const sortedClusters = clusters.map((c) => ({ c, count: clusterCounts.get(c.id) ?? 0 })).filter((x) => x.count > 0 || q.clusters.has(x.c.id)).sort((a, b) => b.count - a.count || a.c.name.localeCompare(b.c.name));
        el('[data-region="chips"]').innerHTML = html`
          ${corrected ? html`<p class="data-corrected small muted" role="status">${corrected}</p>` : ''}
          ${q.month ? html`<span class="chip chip-on">${icon('calendar')}${q.month}<button class="chip-x" data-act="clear-month" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>` : ''}
          ${q.topic ? html`<span class="chip chip-on" title="${q.topic}">${icon('tag')}${q.topic}<button class="chip-x" data-act="clear-topic" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>` : ''}
          ${[...q.lists].sort().map((id) => {
            const label = id === UNCATEGORIZED_LIST_ID ? t('graph.uncategorized') : (listMap.get(id)?.name ?? id);
            return html`<span class="chip chip-on" title="${label}">${icon('folder')}<span class="truncate">${label}</span><button class="chip-x" data-act="clear-list" data-id="${id}" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>`;
          })}
          ${[...q.languages].sort().map((l) => html`<span class="chip chip-on">${icon('code')}${l}<button class="chip-x" data-act="clear-language" data-id="${l}" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>`)}
          ${sortedClusters.map(({ c, count }) => html`<button class="chip" data-act="cluster" data-id="${c.id}" aria-pressed="${q.clusters.has(c.id)}" title="${c.name}"><span class="dot" style="--dot:${c.color}"></span><span class="truncate">${c.name}</span><span class="chip-count tabular">${count}</span></button>`)}`.value;
      }

      const empty = html`<div class="center-state">
        <h2 class="empty-title">${activeFilters() ? t('data.no_results') : t('data.no_data')}</h2>
        ${activeFilters() ? html`<button class="btn btn-outline" data-act="clear">${t('common.clear_filters')}</button>` : html`<p class="muted">${t('data.empty_hint')}</p><a class="btn btn-primary" href="#/settings">${t('common.sync_now')}</a>`}
      </div>`;
      const repoBtn = (r: GraphNode) =>
        html`<button class="repo-link" data-act="select" data-id="${r.id}" title="${r.full_name}" aria-controls="data-details">${avatarMarkup(r.owner, avatarUrl(r.owner_avatar_url, 40), 'avatar avatar-xs')}<span class="truncate">${repoNameMarkup(r.owner, r.name, marksOf(r))}</span>${r.archived ? html`<span class="badge">${t('repoDetails.archived')}</span>` : ''}</button>`;

      el('[data-region="table"]').innerHTML = html`
        <div class="table-scroll desktop-only">
          <table class="table">
            <thead><tr>
              ${sortHeader(t('data.repository'), 'name', 'col-name')}
              ${sortHeader(t('data.summary'), 'summary')}
              ${sortHeader(t('data.language'), 'language', 'col-language col-opt')}
              ${sortHeader(t('data.stars'), 'stargazers_count', 'num col-stars')}
              ${sortHeader(t('data.cluster'), 'cluster', 'col-cluster')}
              ${sortHeader(t('data.starred_date'), 'starred_at', 'num col-date')}
              ${sortHeader(t('data.last_commit'), 'last_commit_time', 'num col-date col-opt')}
            </tr></thead>
            <tbody>${rows.map((r) => {
              const summaryText = stripInlineCode(r.ai_summary || r.description || '');
              return html`<tr data-row="${r.id}" class="${r.id === selectedId ? 'is-selected' : ''}">
                <td><div class="repo-cell">${repoBtn(r)}<a class="repo-ext-link" href="${r.html_url}" target="_blank" rel="noopener noreferrer" title="${t('graph.open_github')}" aria-label="${t('graph.open_github')}: ${r.full_name}">${icon('external')}</a></div></td>
                <td><p class="clamp-2 muted" title="${summaryText}">${summaryText ? highlightMatch(summaryText, marksOf(r)) : '—'}</p>${searchReasons(hitOf(r))}</td>
                <td class="muted truncate col-opt">${languageButton(r.language, q.languages.has(r.language ?? ''))}</td>
                <td class="num tabular">${r.stargazers_count.toLocaleString()}</td>
                <td>${clusterTag(r.cluster_id != null ? clusterMap.get(r.cluster_id) : undefined, r.cluster_id != null && q.clusters.has(r.cluster_id))}</td>
                <td class="num muted tabular">${monthButton(r.starred_at, q.month)}</td>
                <td class="num muted tabular col-opt">${formatDate(r.last_commit_time)}</td>
              </tr>`;
            })}</tbody>
          </table>
          ${rows.length ? '' : empty}
        </div>
        <ul class="repo-list mobile-only">
          ${rows.map((r) => {
            const summaryText = stripInlineCode(r.ai_summary || r.description || '');
            return html`<li data-row="${r.id}" class="${r.id === selectedId ? 'is-selected' : ''}">
              ${repoBtn(r)}
              <p class="clamp-2 muted small">${summaryText ? highlightMatch(summaryText, marksOf(r)) : t('data.no_summary')}</p>
              ${searchReasons(hitOf(r))}
              <div class="repo-meta small muted">
                <span class="stars tabular">${icon('star')}${r.stargazers_count.toLocaleString()}</span>
                ${languageButton(r.language, q.languages.has(r.language ?? ''))}
                ${clusterTag(r.cluster_id != null ? clusterMap.get(r.cluster_id) : undefined, r.cluster_id != null && q.clusters.has(r.cluster_id))}
                ${monthButton(r.starred_at, q.month)}
              </div>
            </li>`;
          })}
          ${rows.length ? '' : html`<li>${empty}</li>`}
        </ul>`.value;

      el('[data-region="pager"]').innerHTML = filtered.length
        ? html`<label class="muted small pager-size"><span class="hide-xs">${t('data.rows_per_page')}</span>
            ${renderSelect({
              attrs: html`data-page-size`,
              className: 'select-sm tabular',
              ariaLabel: t('data.rows_per_page'),
              value: String(pageSize),
              options: DATA_PAGE_SIZES.map((sz) => ({ value: String(sz), label: String(sz) })),
            })}
          </label>
          <span class="muted small tabular">${t('data.showing', { start: offset + 1, end: offset + rows.length, total: filtered.length })}</span>
          <span class="pager-buttons">
            <button class="btn btn-ghost btn-icon btn-sm" data-act="prev" ${page === 1 ? 'disabled' : ''} aria-label="${t('data.previous_page')}">${icon('chevronLeft')}</button>
            <span class="pager-page muted small tabular">${t('data.page_of', { page, total: totalPages })}</span>
            <button class="btn btn-ghost btn-icon btn-sm" data-act="next" ${page === totalPages ? 'disabled' : ''} aria-label="${t('data.next_page')}">${icon('chevronRight')}</button>
          </span>`.value
        : '';
    }, focusKey);
  };

  const refreshDetails = (focus?: { act: string; id: string }) => {
    if (!root.querySelector('.data-page.has-details')) return;
    renderDetailsRegion();
    if (focus) root.querySelector<HTMLElement>(`[data-region="details"] [data-act="${CSS.escape(focus.act)}"][data-id="${CSS.escape(focus.id)}"]`)?.focus({ preventScroll: true });
  };

  const update = (resetPage = true, rebuildChips = true) => {
    if (resetPage) page = 1;
    syncUrl();
    renderResults(rebuildChips);
  };

  const toggleSet = <T,>(set: Set<T>, value: T): Set<T> => {
    const next = new Set(set);
    if (next.has(value)) next.delete(value);
    else next.add(value);
    return next;
  };

  renderFrame();
  syncUrl();

  const cleanups = [
    store.subscribe(['data'], renderFrame),
    onRoute((next) => {
      if (next.path !== '/data') return;
      const before = listHref();
      Object.assign(q, {
        query: next.params.get('q') ?? '',
        clusters: parseClusters(next.params),
        month: readMonth(next.params),
        topic: next.params.get('topic'),
        languages: new Set(readLanguages(next.params)),
        lists: new Set(readLists(next.params)),
      });
      const search = root.querySelector<HTMLInputElement>('[data-search]');
      if (search) search.value = q.query;
      selectedId = parseNode(next.params);
      sort = readSort(next.params);
      page = readPage(next.params);
      pageSize = readPageSize(next.params);
      // Only the open repository changed: leave the table, and its scroll position, alone.
      if (listHref() === before) markSelectedRow();
      else renderResults();
      renderDetailsRegion();
      syncUrl();
    }),
    onAction(root, 'click', {
      retry: () => void store.load(),
      select: (btn) => select(Number(btn.dataset.id), Boolean(btn.closest('[data-region="details"]'))),
      'prev-repo': () => stepSelectedRepo(-1),
      'next-repo': () => stepSelectedRepo(1),
      'close-details': () => select(null),
      'related-tab': (btn) => {
        details.relatedTab = btn.dataset.tab as DetailsState['relatedTab'];
        renderDetailsRegion();
        focusRelatedTab(root, details.relatedTab);
      },
      sort: (btn) => {
        sort = nextSort(sort, btn.dataset.field as SortField);
        update(true, false);
      },
      'sort-dir': () => {
        sort = { ...sort, direction: sort.direction === 'asc' ? 'desc' : 'asc' };
        update(true, false);
      },
      cluster: (btn) => {
        const id = Number(btn.dataset.id);
        if (!Number.isFinite(id)) return;
        const fromDetails = Boolean(btn.closest('[data-region="details"]'));
        q.clusters = toggleSet(q.clusters, id);
        update();
        refreshDetails(fromDetails ? { act: 'cluster', id: String(id) } : undefined);
      },
      month: (btn) => {
        const m = btn.dataset.id ?? '';
        if (!m) return;
        const fromDetails = Boolean(btn.closest('[data-region="details"]'));
        q.month = q.month === m ? null : m;
        update();
        refreshDetails(fromDetails ? { act: 'month', id: m } : undefined);
      },
      topic: (btn) => {
        const topic = btn.dataset.id ?? '';
        if (!topic) return;
        q.topic = q.topic?.trim().toLowerCase() === topic.toLowerCase() ? null : topic;
        update();
        refreshDetails({ act: 'topic', id: topic });
      },
      'clear-month': () => {
        q.month = null;
        update();
        refreshDetails();
      },
      'clear-topic': () => {
        q.topic = null;
        update();
        refreshDetails();
      },
      language: (btn) => {
        const lang = btn.dataset.id ?? '';
        if (!lang) return;
        const fromDetails = Boolean(btn.closest('[data-region="details"]'));
        q.languages = toggleSet(q.languages, lang);
        update();
        refreshDetails(fromDetails ? { act: 'language', id: lang } : undefined);
      },
      'clear-language': (btn) => {
        q.languages = toggleSet(q.languages, btn.dataset.id ?? '');
        update();
        refreshDetails();
      },
      list: (btn) => {
        const id = btn.dataset.id ?? '';
        if (!id) return;
        const fromDetails = Boolean(btn.closest('[data-region="details"]'));
        q.lists = toggleSet(q.lists, id);
        update();
        refreshDetails(fromDetails ? { act: 'list', id } : undefined);
      },
      'clear-list': (btn) => {
        q.lists = toggleSet(q.lists, btn.dataset.id ?? '');
        update();
        refreshDetails();
      },
      'clear-search': () => {
        setQuery('');
        const input = root.querySelector<HTMLInputElement>('[data-search]');
        if (input) {
          input.value = '';
          input.focus();
        }
        update();
      },
      'copy-link': (btn) => void copyWithFeedback(location.href, btn),
      'copy-repo': (btn) => btn.dataset.value && void copyWithFeedback(btn.dataset.value, btn),
      'tag-query': (btn) => {
        const tag = btn.dataset.id ?? '';
        if (!tag) return;
        setQuery(tag);
        const input = root.querySelector<HTMLInputElement>('[data-search]');
        if (input) input.value = tag;
        update();
      },
      clear: () => {
        Object.assign(q, { query: '', clusters: new Set(), languages: new Set(), lists: new Set(), month: null, topic: null });
        (el('[data-search]') as HTMLInputElement).value = '';
        update();
        refreshDetails();
      },
      prev: () => {
        page = Math.max(1, page - 1);
        syncUrl();
        renderResults(false);
      },
      next: () => {
        page += 1;
        syncUrl();
        renderResults(false);
      },
    }),
  ];

  let searchTimer = 0;
  const onInput = (e: Event) => {
    const target = e.target as HTMLInputElement;
    if (!target.matches('[data-search]')) return;
    const clearBtn = root.querySelector<HTMLElement>('[data-act="clear-search"]');
    if (clearBtn) clearBtn.hidden = !target.value;
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(() => {
      setQuery(target.value);
      update();
    }, 150);
  };
  const onChange = (e: Event) => {
    const target = e.target as HTMLButtonElement | HTMLSelectElement;
    const format = readExportMenu(target);
    if (format) exportRepos(format, queryResults().rows);
    else if (target.matches('[data-page-size]')) {
      pageSize = Number(target.value);
      update(true, false);
    } else if (target.matches('[data-sort-field]')) {
      sort = firstSort(target.value as SortField);
      update(true, false);
    } else if (target.matches('[data-filter-lang]')) {
      q.languages = target.value ? new Set([target.value]) : new Set();
      update();
      refreshDetails();
    } else if (target.matches('[data-filter-list]')) {
      q.lists = target.value ? new Set([target.value]) : new Set();
      update();
      refreshDetails();
    }
  };
  const onKey = (e: KeyboardEvent) => {
    const tab = moveRelatedTab(e);
    if (tab && selectedId != null) {
      details.relatedTab = tab;
      renderDetailsRegion();
      focusRelatedTab(root, tab);
      return;
    }
    if (moveRelatedItem(e, root)) return;
    if ((document.activeElement as HTMLElement)?.classList.contains('repo-link') && arrowListNav(e, '.repo-link', root)) return;
    const inField = Boolean((e.target as HTMLElement).closest('input, select, textarea'));
    const noMod = !e.metaKey && !e.ctrlKey && !e.altKey;
    if (noMod && !inField && !document.querySelector('.palette')) {
      if (e.key === '/') {
        e.preventDefault();
        const search = root.querySelector<HTMLInputElement>('[data-search]');
        search?.focus();
        search?.select();
        return;
      }
      if (e.key.toLowerCase() === 'j' && selectedId != null) return e.preventDefault(), stepSelectedRepo(1);
      if (e.key.toLowerCase() === 'k' && selectedId != null) return e.preventDefault(), stepSelectedRepo(-1);
      if (selectedId != null && openFromKey(e, root)) return;
    }
    if (e.key === 'Escape' && selectedId != null && !document.querySelector('.palette')) select(null);
  };

  const onRowClick = (e: MouseEvent) => {
    const target = e.target as HTMLElement;
    if (target.closest('a, button, input, select, [data-act]')) return;
    if (window.getSelection()?.toString()) return;
    const row = target.closest<HTMLElement>('tr[data-row], .repo-list li[data-row]');
    if (!row || !root.contains(row)) return;
    const id = Number(row.dataset.row);
    if (Number.isFinite(id)) select(id);
  };

  root.addEventListener('click', onRowClick);
  root.addEventListener('input', onInput);
  root.addEventListener('change', onChange);
  document.addEventListener('keydown', onKey);
  return () => {
    window.clearTimeout(searchTimer);
    window.clearTimeout(detailsClearTimer);
    cleanups.forEach((fn) => fn());
    root.removeEventListener('click', onRowClick);
    root.removeEventListener('input', onInput);
    root.removeEventListener('change', onChange);
    document.removeEventListener('keydown', onKey);
  };
};
