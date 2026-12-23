import { facetNodes, hasActiveFilters, timelineFacets } from '../filters';
import { GraphCanvas } from '../graph/canvas';
import { focusRelatedItem, focusRelatedTab, moveRelatedItem, moveRelatedTab, openFromKey, renderDetails, renderHoverCard, type DetailsState } from '../graph/details';
import { findStrongestPath, pathEdgeSet, type SemanticPath } from '../graph/path';
import { currentClusters, monthsFromTimeRange, readGraphLink, sharedViewParams, timeRangeFromMonths, writeGraphLink } from '../graph/route';
import { attachTimelineBrush, renderTimeline } from '../graph/timeline';
import { timelineYears } from '../graph/timelineMath';
import { avatarUrl, html, onAction, qs } from '../html';
import { t } from '../i18n';
import { icon } from '../icons';
import { openPalette, shortcutLabel } from '../palette';
import { currentRoute, href, mirror, navigate, onRoute, openedFrom, type Route } from '../router';
import { renderSelect } from '../select';
import { site } from '../site';
import { store } from '../store';
import type { Filters } from '../filters';
import { UNCATEGORIZED_LIST_ID } from '../types';
import {
  arrowListNav,
  avatarMarkup,
  compactCount,
  copyWithFeedback,
  searchNote,
  downloadFile,
  emptyState,
  errorState,
  exitThenRemove,
  loadingState,
  preserveFocus,
  reducedMotion,
  repoNameMarkup,
  searchReasons,
  stripInlineCode,
} from './common';
import { defaultSort, sortRepos } from './dataQuery';

/** `force` applies the filters even when the address asks for the ones already set. */
const applyRoute = (route: Route, force = false): [number, number] | null => {
  const data = store.data;
  if (!data) return null;
  const link = readGraphLink(route.params);
  const knownLists = new Set(data.star_lists.map((l) => l.id));
  const knownLangs = new Set(data.nodes.flatMap((n) => (n.language ? [n.language] : [])));
  const validClusters = currentClusters(link.clusters, data);
  const validSub =
    link.subcluster &&
    validClusters.length === 1 &&
    data.clusters.some((c) => c.id === validClusters[0] && c.subclusters?.some((s) => s.id === link.subcluster))
      ? link.subcluster
      : null;
  const next: Filters = {
    clusters: new Set(validClusters),
    subcluster: validSub,
    bridgesOnly: Boolean(link.bridgesOnly),
    lists: new Set(link.lists.filter((id) => knownLists.has(id))),
    languages: new Set(link.languages.filter((l) => knownLangs.has(l))),
    query: link.query,
    timeRange: timeRangeFromMonths(data.timeline, link.from, link.to),
  };
  // Setting filters fits the map to them, so going Back between repositories must leave them alone.
  const nodeId = link.nodeId != null && store.nodeById.has(link.nodeId) ? link.nodeId : null;
  // Closed first: with a repository still open, the map would not move to what the filters show.
  if (nodeId == null) store.select(null);
  if (force || graphHref(null, next) !== graphHref(null)) store.setFilters(next);
  if (nodeId != null) store.select(nodeId);
  return link.path && store.nodeById.has(link.path[0]) && store.nodeById.has(link.path[1]) ? link.path : null;
};

const graphParams = (nodeId: number | null, filters: Filters = store.filters, path: [number, number] | null = null) => {
  const months = monthsFromTimeRange(store.data?.timeline ?? [], filters.timeRange);
  return writeGraphLink({
    nodeId,
    clusters: [...filters.clusters],
    subcluster: filters.subcluster ?? null,
    bridgesOnly: Boolean(filters.bridgesOnly),
    lists: [...filters.lists],
    languages: [...filters.languages],
    query: filters.query,
    from: months.from,
    to: months.to,
    path,
  });
};
const graphHref = (nodeId: number | null, filters?: Filters): string => href('/', graphParams(nodeId, filters));

/** `push` makes the change a step the Back button can undo. */
const writeRoute = (pathPair: [number, number] | null = null, push = false) =>
  mirror('/', graphParams(store.selectedId, store.filters, pathPair), push);

const SECTION_CAP: Record<string, number> = { clusters: 12, lists: 6, languages: 6 };

export const mountGraph = (root: HTMLElement): (() => void) => {
  let canvas: GraphCanvas | null = null;
  let hoverId: number | null = null;
  let hoverTimer = 0;
  let detailsClearTimer = 0;
  let previewRange: [number, number] | null = null;
  const roomForList = window.innerWidth >= 900;
  let showList = (window.innerWidth < 1024 && roomForList) || (reducedMotion() && roomForList);
  let filtersOpen = roomForList;
  let showShortcuts = false;
  let shortcutsPrevFocus: HTMLElement | null = null;
  let listSort: 'starred' | 'stars' | 'name' = 'starred';
  let listKey = '';
  let renderedDetailsId: number | null = null;
  let applyingRoute = false;
  /** Moving along the list or the timeline replaces the current step instead of adding one. */
  let stepping = false;
  let pathPickFrom: number | null = null;
  let pathPair: [number, number] | null = null;
  let activePath: SemanticPath | null = null;
  /** Topics lead; the secondary filters open on demand. */
  const collapsedSections = new Set(['lists', 'languages']);
  const expandedLists = new Set<string>();
  const details: DetailsState = { relatedTab: 'similar', pathAction: true };
  const cleanups: (() => void)[] = [];
  const el = (selector: string) => qs<HTMLElement>(root, selector);

  const activeFilterCount = () => {
    const f = store.filters;
    return (
      f.clusters.size +
      (f.subcluster ? 1 : 0) +
      (f.bridgesOnly ? 1 : 0) +
      f.lists.size +
      f.languages.size +
      (f.query.trim() ? 1 : 0) +
      (f.timeRange ? 1 : 0)
    );
  };

  const syncTitle = () => {
    document.title = store.selected ? `${store.selected.name} · ${site.name}` : site.name;
  };

  const syncChromeBadges = () => {
    const count = activeFilterCount();
    const badge = root.querySelector<HTMLElement>('[data-region="filter-badge"]');
    if (badge) {
      badge.textContent = count ? String(count) : '';
      badge.hidden = count === 0;
    }
  };

  const setFiltersOpen = (open: boolean) => {
    filtersOpen = open;
    root.querySelector('.graph-page')?.classList.toggle('filters-open', open);
    root.querySelector<HTMLElement>('[data-act="toggle-filters"]')?.setAttribute('aria-expanded', String(open));
  };

  const orderedVisibleNodes = () => {
    const raw = store.visibleNodes;
    if (listSort === 'stars') return [...raw].sort((a, b) => b.stargazers_count - a.stargazers_count);
    if (listSort === 'name') return [...raw].sort((a, b) => a.name.localeCompare(b.name));
    // The default order follows the query while there is one.
    const { query } = store.filters;
    return query.trim() ? sortRepos(raw, defaultSort(query), store.search(query)) : raw;
  };

  const stepSelectedRepo = (delta: -1 | 1) => {
    const nodes = orderedVisibleNodes();
    if (!nodes.length) return;
    const idx = store.selectedId == null ? -1 : nodes.findIndex((n) => n.id === store.selectedId);
    const next = idx < 0 ? (delta > 0 ? 0 : nodes.length - 1) : idx + delta;
    if (next < 0 || next >= nodes.length) return;
    stepping = true;
    store.select(nodes[next].id);
    stepping = false;
  };

  /** Closing onto the view a repository was opened from steps back, so no duplicate entry is left behind. */
  const leaveRepo = () => {
    const at = location.hash;
    // Wait for the rest of the action: a search that also closes the repository writes its own step.
    queueMicrotask(() => {
      if (location.hash !== at || store.selectedId != null) return;
      if (!pathPair && openedFrom() === graphHref(null)) history.back();
      else writeRoute(pathPair);
    });
  };

  const pickRandomRepo = () => {
    const pool = store.visibleNodes.length ? store.visibleNodes : store.nodes;
    const candidates = pool.length > 1 && store.selectedId != null ? pool.filter((n) => n.id !== store.selectedId) : pool;
    const chosen = candidates[Math.floor(Math.random() * candidates.length)];
    if (chosen) store.select(chosen.id);
  };

  const applyPathPair = (pair: [number, number] | null, focus = false) => {
    pathPickFrom = null;
    pathPair = pair;
    activePath = pair ? findStrongestPath(store.weightedAdjacency, pair[0], pair[1]) : null;
    renderPathBar();
    updateCanvas();
    renderDetailsRegion();
    if (focus && activePath && activePath.nodes.length > 1) canvas?.fitNodes(activePath.nodes);
  };

  const clearPath = (sync = true) => {
    if (pathPickFrom == null && pathPair == null && !activePath) return;
    pathPickFrom = null;
    pathPair = null;
    activePath = null;
    renderPathBar();
    updateCanvas();
    renderDetailsRegion();
    if (sync) writeRoute(null);
  };

  const handleNodePick = (id: number | null) => {
    if (pathPickFrom != null) {
      if (id == null || id === pathPickFrom) return;
      const from = pathPickFrom;
      applyPathPair([from, id], true);
      store.select(id);
      writeRoute(pathPair);
      return;
    }
    store.select(id);
  };

  const renderFrame = () => {
    canvas?.destroy();
    canvas = null;
    if (store.loading) return void (root.innerHTML = loadingState().value);
    if (store.error) return void (root.innerHTML = errorState(store.error).value);
    if (!store.data || !store.data.nodes.length) return void (root.innerHTML = emptyState('network', t('graph.empty_title'), t('graph.empty_hint')).value);

    root.innerHTML = html`<div class="graph-page ${filtersOpen ? 'filters-open' : ''}">
      <aside class="graph-filters" id="graph-filters" aria-label="${t('common.filter')}">
        <div class="rail-body" data-region="panels"></div>
        <div class="rail-foot" data-region="timeline"></div>
      </aside>
      <div class="graph-stage ${showList ? 'has-list' : ''}">
        <button type="button" class="stage-backdrop" data-act="close-filters" aria-label="${t('common.close')}"></button>
        <div class="stage-top-bar">
          <button class="btn btn-outline btn-icon stage-filters-toggle" data-act="toggle-filters"
            title="${t('graph.toggle_filters')}" aria-controls="graph-filters" aria-expanded="${filtersOpen}" aria-label="${t('graph.toggle_filters')}">${icon('panel')}<span class="filter-badge tabular" data-region="filter-badge" hidden></span></button>
          <div class="stage-top-stack">
            <div class="stage-active-filters" data-region="active-filters"></div>
            <div data-region="path-bar"></div>
          </div>
        </div>
        <div class="graph-host" data-region="canvas"></div>
        <div data-region="empty-stage"></div>
        <div class="stage-zoom-controls" role="group" aria-label="${t('graph.zoom_controls')}">
          <button class="btn btn-outline btn-icon btn-sm" data-act="zoom-in" title="${t('graph.zoom_in')}" aria-label="${t('graph.zoom_in')}">${icon('plus')}</button>
          <button class="btn btn-outline btn-sm stage-zoom-pct tabular" data-act="zoom-fit" data-region="zoom-pct" title="${t('graph.zoom_fit')}" aria-label="${t('graph.zoom_fit')}">100%</button>
          <button class="btn btn-outline btn-icon btn-sm" data-act="zoom-out" title="${t('graph.zoom_out')}" aria-label="${t('graph.zoom_out')}">${icon('minus')}</button>
          <button class="btn btn-outline btn-icon btn-sm" data-act="zoom-fit" data-zoom-icon title="${t('graph.zoom_fit')}" aria-label="${t('graph.zoom_fit')}">${icon('maximize')}</button>
          <span class="zoom-divider" aria-hidden="true"></span>
          <button class="btn btn-outline btn-icon btn-sm" data-act="random-repo" title="${t('graph.random_repo')}" aria-label="${t('graph.random_repo')}">${icon('shuffle')}</button>
          <button class="btn btn-outline btn-icon btn-sm" data-act="export-png" title="${t('graph.export_png')}" aria-label="${t('graph.export_png')}">${icon('image')}</button>
          <button class="btn btn-outline btn-icon btn-sm" data-act="toggle-shortcuts" title="${t('graph.shortcuts_hint')}" aria-label="${t('graph.shortcuts_title')}">${icon('keyboard')}</button>
        </div>
        <div data-region="hover"></div>
        <div data-region="list"></div>
        <div data-region="shortcuts"></div>
        <div class="sr-only" data-region="sr-status" aria-live="polite" aria-atomic="true"></div>
      </div>
      <section class="graph-details" data-region="details" aria-label="${t('common.overview')}"></section>
    </div>`.value;

    canvas = new GraphCanvas(el('[data-region="canvas"]'), {
      onSelect: handleNodePick,
      onHover: (id) => {
        hoverId = id;
        scheduleHoverRender();
      },
      onClusterClick: (clusterId) => store.toggleIn('clusters', clusterId),
      onNodeDoubleClick: (id) => {
        const node = store.nodeById.get(id);
        if (node?.html_url) window.open(node.html_url, '_blank', 'noopener,noreferrer');
      },
      onZoomChange: (pct) => {
        const readout = root.querySelector<HTMLElement>('[data-region="zoom-pct"]');
        if (readout) readout.textContent = `${pct}%`;
      },
    });
    canvas.canvas.setAttribute('role', 'img');
    canvas.canvas.setAttribute('aria-label', t('graph.canvas_label'));
    canvas.setData(store.data.nodes, store.data.edges, store.data.clusters, store.data.cluster_edges);
    applyingRoute = true;
    const routePath = applyRoute(currentRoute(), true);
    pathPickFrom = null;
    pathPair = routePath;
    activePath = routePath ? findStrongestPath(store.weightedAdjacency, routePath[0], routePath[1]) : null;
    applyingRoute = false;
    renderedDetailsId = null;
    renderSummary();
    renderPanels();
    renderList();
    renderPathBar();
    renderEmptyStage();
    renderDetailsRegion();
    updateCanvas();
    syncChromeBadges();
    syncTitle();
    if (activePath && activePath.nodes.length > 1) canvas.fitNodes(activePath.nodes, 0);
  };

  const renderSummary = () => {
    renderActiveFilterBar();
    renderEmptyStage();
  };

  const renderEmptyStage = () => {
    const region = root.querySelector<HTMLElement>('[data-region="empty-stage"]');
    if (!region) return;
    if (!store.data || !hasActiveFilters(store.filters) || store.visibleNodes.length > 0) {
      region.innerHTML = '';
      return;
    }
    region.innerHTML = html`<div class="stage-empty" role="status">
      <p class="strong">${t('data.no_results')}</p>
      <p class="muted small">${t('search.tryDifferent')}</p>
      <button type="button" class="btn btn-outline btn-sm" data-act="clear-all">${t('common.clear_all_filters')}</button>
    </div>`.value;
  };

  const renderPathBar = () => {
    const region = root.querySelector<HTMLElement>('[data-region="path-bar"]');
    if (!region) return;
    if (pathPickFrom != null) {
      const from = store.nodeById.get(pathPickFrom);
      region.innerHTML = html`<div class="stage-path-bar" role="status">
        <div class="path-bar-head">
          <span class="path-bar-label">${icon('route')}<span>${t('graph.path_picking', { repo: from?.name ?? '' })}</span></span>
          <button type="button" class="btn btn-ghost btn-sm" data-act="clear-path">${t('common.close')}</button>
        </div>
      </div>`.value;
      return;
    }
    if (!pathPair) {
      region.innerHTML = '';
      return;
    }
    const startRepo = store.nodeById.get(pathPair[0]);
    const endRepo = store.nodeById.get(pathPair[1]);
    if (!activePath) {
      region.innerHTML = html`<div class="stage-path-bar" role="status">
        <div class="path-bar-head">
          <span class="path-bar-label">${icon('route')}<span>${t('graph.path_not_found', { from: startRepo?.name ?? '', to: endRepo?.name ?? '' })}</span></span>
          <button type="button" class="btn btn-ghost btn-icon btn-sm" data-act="clear-path" aria-label="${t('common.close')}">${icon('x')}</button>
        </div>
      </div>`.value;
      return;
    }
    const hops = Math.max(0, activePath.nodes.length - 1);
    region.innerHTML = html`<div class="stage-path-bar" role="region" aria-label="${t('graph.path_title')}">
      <div class="path-bar-head">
        <span class="path-bar-label">${icon('route')}<strong class="small tabular">${t('graph.path_hops', { count: hops })}</strong></span>
        <span class="path-bar-actions">
          <button type="button" class="btn btn-ghost btn-icon btn-sm" data-act="copy-link" title="${t('common.copy_link')}" aria-label="${t('common.copy_link')}">${icon('link')}</button>
          <button type="button" class="btn btn-ghost btn-icon btn-sm" data-act="clear-path" title="${t('common.close')}" aria-label="${t('common.close')}">${icon('x')}</button>
        </span>
      </div>
      <div class="path-steps">${activePath.nodes.map((id, i) => {
        const node = store.nodeById.get(id);
        const w = activePath!.weights[i];
        const pct = w != null ? Math.max(1, Math.min(99, Math.round(w * 100))) : null;
        return html`<button type="button" class="badge path-step ${store.selectedId === id ? 'is-current' : ''}" data-act="select-hop" data-id="${id}" title="${node?.full_name ?? ''}">${node?.name ?? id}</button>${pct != null ? html`<span class="path-edge dim small tabular">${pct}% →</span>` : ''}`;
      })}</div>
    </div>`.value;
  };

  const renderActiveFilterBar = () => {
    const region = root.querySelector<HTMLElement>('[data-region="active-filters"]');
    if (!region || !store.data) return;
    const { filters } = store;
    if (!hasActiveFilters(filters)) {
      region.innerHTML = '';
      return;
    }
    const clusterMap = new Map(store.data.clusters.map((c) => [c.id, c]));
    const listMap = new Map(store.data.star_lists.map((l) => [l.id, l]));
    const months = monthsFromTimeRange(store.data.timeline, filters.timeRange);
    const corrected = searchNote(store.search(filters.query));
    const activeSubcluster = filters.subcluster
      ? store.data.clusters.flatMap((c) => c.subclusters ?? []).find((s) => s.id === filters.subcluster)
      : null;
    region.innerHTML = html`
      ${[...filters.clusters].sort((a, b) => a - b).map((id) => {
        const c = clusterMap.get(id);
        return c ? html`<span class="chip chip-on stage-chip" title="${c.name}"><span class="dot" style="--dot:${c.color}"></span><span class="truncate">${c.name}</span><button type="button" class="chip-x" data-act="toggle-cluster" data-id="${id}" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>` : '';
      })}
      ${activeSubcluster ? html`<span class="chip chip-on stage-chip" title="${activeSubcluster.name}"><span class="truncate">${activeSubcluster.name}</span><button type="button" class="chip-x" data-act="toggle-subcluster" data-id="${activeSubcluster.id}" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>` : ''}
      ${filters.bridgesOnly ? html`<span class="chip chip-on stage-chip">${icon('route')}<span class="truncate">${t('graph.bridges')}</span><button type="button" class="chip-x" data-act="toggle-bridges" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>` : ''}
      ${[...filters.lists].sort().map((id) => {
        const label = id === UNCATEGORIZED_LIST_ID ? t('graph.uncategorized') : (listMap.get(id)?.name ?? id);
        return html`<span class="chip chip-on stage-chip" title="${label}">${icon('folder')}<span class="truncate">${label}</span><button type="button" class="chip-x" data-act="toggle-list" data-id="${id}" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>`;
      })}
      ${[...filters.languages].sort().map((lang) => html`<span class="chip chip-on stage-chip">${icon('code')}${lang}<button type="button" class="chip-x" data-act="toggle-language" data-id="${lang}" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>`)}
      ${months.from ? html`<span class="chip chip-on stage-chip">${icon('calendar')}${months.from === months.to ? months.from : `${months.from} — ${months.to}`}<button type="button" class="chip-x" data-act="timeline-clear" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>` : ''}
      ${filters.query.trim() ? html`<span class="chip chip-on stage-chip"><button type="button" class="chip-label" data-act="edit-search" title="${t('graph.edit_search')}">${icon('search')}<span class="truncate">${filters.query.trim()}</span></button><button type="button" class="chip-x" data-act="clear-search" aria-label="${t('common.clear_filter')}">${icon('x')}</button></span>` : ''}
      <button type="button" class="chip stage-chip-clear" data-act="clear-all">${t('common.clear')}</button>
      ${corrected ? html`<span class="stage-corrected small muted" role="status">${corrected}</span>` : ''}`.value;
  };

  const renderShortcuts = () => {
    const region = root.querySelector<HTMLElement>('[data-region="shortcuts"]');
    if (!region) return;
    if (!showShortcuts) {
      region.querySelectorAll<HTMLElement>('.shortcuts-backdrop, .shortcuts-dialog').forEach((node) => exitThenRemove(node, 'is-exiting', 160));
      const prev = shortcutsPrevFocus;
      shortcutsPrevFocus = null;
      if (prev && prev.isConnected) prev.focus({ preventScroll: true });
      return;
    }
    if (!shortcutsPrevFocus && document.activeElement instanceof HTMLElement) {
      shortcutsPrevFocus = document.activeElement;
    }
    const rows: [string, string][] = [
      [shortcutLabel, t('graph.shortcut_palette')],
      ['/', t('graph.shortcut_search')],
      ['[', t('graph.shortcut_filters')],
      ['L', t('graph.shortcut_list')],
      ['R', t('graph.shortcut_random')],
      ['P', t('graph.shortcut_path')],
      ['K / J', t('graph.shortcut_nav_repo')],
      ['G / D / Z', t('graph.shortcut_open')],
      ['0', t('graph.shortcut_fit')],
      ['+ / -', t('graph.shortcut_zoom')],
      ['Esc', t('graph.shortcut_close')],
      ['?', t('graph.shortcut_help')],
    ];
    region.innerHTML = html`<div class="shortcuts-backdrop" data-act="close-shortcuts"></div>
      <div class="shortcuts-dialog" role="dialog" aria-modal="true" aria-label="${t('graph.shortcuts_title')}">
        <div class="shortcuts-head">
          <h2>${t('graph.shortcuts_title')}</h2>
          <button type="button" class="btn btn-ghost btn-icon btn-sm" data-act="close-shortcuts" aria-label="${t('common.close')}">${icon('x')}</button>
        </div>
        <dl class="shortcuts-list">${rows.map(([keys, desc]) => html`<div><dt>${desc}</dt><dd><kbd>${keys}</kbd></dd></div>`)}</dl>
        <p class="dim small shortcuts-foot">${t('graph.shortcut_dblclick')}</p>
      </div>`.value;
    region.querySelector<HTMLElement>('[data-act="close-shortcuts"].btn')?.focus({ preventScroll: true });
  };

  const section = <T,>(key: string, title: string, selected: number, clearAct: string, items: T[], isSel: (item: T) => boolean, row: (item: T) => unknown) => {
    const collapsed = collapsedSections.has(key);
    const expanded = expandedLists.has(key);
    const cap = SECTION_CAP[key] ?? 5;
    const shown = !expanded && items.length > cap ? items.filter((it, i) => i < cap || isSel(it)) : items;
    const hiddenCount = items.length - shown.length;
    return html`<section class="rail-section ${collapsed ? 'is-collapsed' : ''}">
      <div class="rail-section-head">
        <h2>
          <button class="rail-section-toggle" data-act="toggle-section" data-id="${key}" aria-expanded="${!collapsed}">
            <span class="chev">${icon('chevronDown')}</span>
            <span>${title}</span>
            ${collapsed && selected ? html`<span class="rail-active-count tabular">${selected}</span>` : ''}
          </button>
        </h2>
        ${selected ? html`<button class="link-btn" data-act="${clearAct}">${t('common.clear')}</button>` : ''}
      </div>
      <div class="rail-collapse" ${collapsed ? html`inert` : ''}><div class="rail-rows">
        ${shown.map(row)}
        ${hiddenCount > 0 ? html`<button class="rail-more" data-act="toggle-more" data-id="${key}">${t('graph.show_more', { count: hiddenCount })}</button>` : expanded && items.length > cap ? html`<button class="rail-more" data-act="toggle-more" data-id="${key}">${t('graph.show_less')}</button>` : ''}
      </div></div>
    </section>`;
  };

  const displayTimeline = () => {
    const data = store.data!;
    const facets = timelineFacets(data.nodes, data.timeline, store.filters, store.search(store.filters.query), store.bridgeIds);
    return data.timeline.map((p, i) => ({ ...p, count: facets[i]?.count ?? 0, top_languages: facets[i]?.topLanguages ?? [] }));
  };

  const renderPanels = () => {
    const data = store.data!;
    const { filters } = store;
    const hits = store.search(filters.query);
    const listCounts = new Map<string, number>();
    for (const n of facetNodes(data.nodes, data.timeline, filters, 'lists', hits, store.bridgeIds)) for (const id of n.star_list_ids) listCounts.set(id, (listCounts.get(id) ?? 0) + 1);
    const lists = data.star_lists.map((list) => ({ list, count: listCounts.get(list.id) ?? 0 })).filter((x) => x.count > 0 || filters.lists.has(x.list.id)).sort((a, b) => b.count - a.count || a.list.name.localeCompare(b.list.name));

    const counts = new Map<number, number>();
    const subCounts = new Map<string, number>();
    for (const n of facetNodes(data.nodes, data.timeline, filters, 'clusters', hits, store.bridgeIds)) {
      if (n.cluster_id != null) counts.set(n.cluster_id, (counts.get(n.cluster_id) ?? 0) + 1);
      if (n.subcluster_id) subCounts.set(n.subcluster_id, (subCounts.get(n.subcluster_id) ?? 0) + 1);
    }
    for (const id of filters.clusters) if (!counts.has(id)) counts.set(id, 0);
    const clusters = data.clusters.map((cluster) => ({ cluster, count: counts.get(cluster.id) ?? 0 })).filter((x) => x.count > 0 || filters.clusters.has(x.cluster.id)).sort((a, b) => b.count - a.count);

    const langCounts = new Map<string, number>();
    for (const n of facetNodes(data.nodes, data.timeline, filters, 'languages', hits, store.bridgeIds)) if (n.language) langCounts.set(n.language, (langCounts.get(n.language) ?? 0) + 1);
    for (const l of filters.languages) if (!langCounts.has(l)) langCounts.set(l, 0);
    const languages = [...langCounts].filter(([l, c]) => c > 0 || filters.languages.has(l)).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));

    const activeSingleCluster = filters.clusters.size === 1 ? [...filters.clusters][0] : null;
    const bridgeCount = facetNodes(data.nodes, data.timeline, filters, 'bridges', hits, store.bridgeIds).filter((n) => store.bridgeIds.has(n.id)).length;

    const cap = SECTION_CAP.clusters;
    const expanded = expandedLists.has('clusters');
    const topics = expanded ? clusters : clusters.filter(({ cluster }, i) => i < cap || filters.clusters.has(cluster.id));
    const renderTopic = ({ cluster, count }: (typeof clusters)[number]) => {
      const row = html`<button type="button" class="facet facet-topic" data-act="toggle-cluster" data-id="${cluster.id}" aria-pressed="${filters.clusters.has(cluster.id)}" title="${cluster.name}"><span class="dot" style="--dot:${cluster.color}"></span><span class="truncate">${cluster.name}</span><span class="facet-count tabular">${count}</span></button>`;
      if (activeSingleCluster !== cluster.id) return row;
      return html`${row}<div class="topic-open">
        ${(cluster.subclusters ?? []).map((sub) => html`<button type="button" class="facet facet-sub" data-act="toggle-subcluster" data-id="${sub.id}" aria-pressed="${filters.subcluster === sub.id}" title="${sub.keywords.join(' · ')}"><span class="truncate">${sub.name}</span><span class="facet-count tabular">${subCounts.get(sub.id) ?? 0}</span></button>`)}
        ${cluster.description ? html`<p class="muted small">${cluster.description}</p>` : ''}
        ${cluster.keywords.length ? html`<div class="badges">${cluster.keywords.slice(0, 4).map((kw) => html`<button type="button" class="badge" data-act="tag-query" data-id="${kw}">${kw}</button>`)}</div>` : ''}
        <a class="link-btn small" href="${href('/data', { cluster: String(cluster.id) })}">${t('graph.view_cluster_data')}</a>
      </div>`;
    };

    el('[data-region="panels"]').innerHTML = html`
      <section class="rail-topics">
        <div class="rail-head">
          <h2>${t('graph.clusters')}</h2>
          <span class="muted small tabular" aria-live="polite">${t('graph.showing_repos', { count: store.visibleNodes.length })}</span>
          ${filters.clusters.size || filters.bridgesOnly ? html`<button type="button" class="link-btn small" data-act="clear-clusters">${t('common.clear')}</button>` : ''}
        </div>
        <div class="rail-rows">
          ${topics.map(renderTopic)}
          ${clusters.length > cap ? html`<button class="rail-more" data-act="toggle-more" data-id="clusters">${expanded ? t('graph.show_less') : t('graph.show_more', { count: clusters.length - topics.length })}</button>` : ''}
          ${bridgeCount > 0 ? html`<button type="button" class="facet" data-act="toggle-bridges" aria-pressed="${Boolean(filters.bridgesOnly)}">${icon('route')}<span class="truncate">${t('graph.bridges')}</span><span class="facet-count tabular">${bridgeCount}</span></button>` : ''}
        </div>
      </section>
      ${lists.length ? section('lists', t('graph.my_lists'), filters.lists.size, 'clear-lists', lists, ({ list }) => filters.lists.has(list.id), ({ list, count }) => html`<button type="button" class="facet" data-act="toggle-list" data-id="${list.id}" aria-pressed="${filters.lists.has(list.id)}" title="${list.description ?? ''}">${icon('folder')}<span class="truncate">${list.id === UNCATEGORIZED_LIST_ID ? t('graph.uncategorized') : list.name}</span><span class="facet-count tabular">${count}</span></button>`) : ''}
      ${languages.length ? section('languages', t('search.languages'), filters.languages.size, 'clear-languages', languages, ([l]) => filters.languages.has(l), ([l, count]) => html`<button type="button" class="facet" data-act="toggle-language" data-id="${l}" aria-pressed="${filters.languages.has(l)}">${icon('code')}<span class="truncate">${l}</span><span class="facet-count tabular">${count}</span></button>`) : ''}`.value;
    renderTimelineOnly();
  };

  const renderTimelineOnly = () => {
    el('[data-region="timeline"]').innerHTML = renderTimeline(displayTimeline(), previewRange ?? store.filters.timeRange).value;
  };

  const syncCanvasInset = () => {
    if (!canvas) return;
    const listEl = root.querySelector<HTMLElement>('.node-list');
    const stageEl = root.querySelector<HTMLElement>('.graph-stage');
    canvas.setRightInset(showList && listEl && stageEl && stageEl.clientWidth > 540 ? listEl.offsetWidth + 24 : 0);
  };

  const VIRTUAL_ROW_PX = 54;
  const VIRTUAL_OVERSCAN = 8;
  const VIRTUAL_THRESHOLD = 60;
  let listNodesCache: ReturnType<typeof orderedVisibleNodes> = [];
  let listClusterMapCache = new Map<number, NonNullable<typeof store.data>['clusters'][number]>();
  let listRangeKey = '';
  let listScrollRaf = 0;

  const renderListRow = (n: (typeof listNodesCache)[number]) => {
    const cluster = n.cluster_id != null ? listClusterMapCache.get(n.cluster_id) : undefined;
    const hit = store.filters.query.trim() ? store.search(store.filters.query).get(n.id) : undefined;
    return html`<li><button type="button" class="node-list-item" data-act="select" data-id="${n.id}" ${store.selectedId === n.id ? html`aria-current="true"` : ''}>
      <span class="node-list-title">
        ${avatarMarkup(n.owner, avatarUrl(n.owner_avatar_url, 40), 'avatar avatar-xs')}
        <span class="truncate small node-list-name">${repoNameMarkup(n.owner, n.name, hit?.marks)}</span>
        ${cluster ? html`<span class="dot" style="--dot:${cluster.color}" title="${cluster.name}"></span>` : ''}
        <span class="dim small tabular node-list-stars">${compactCount(n.stargazers_count)}</span>
      </span>
      ${hit?.reasons.length ? searchReasons(hit) : html`<span class="truncate muted small node-list-desc">${stripInlineCode(n.ai_summary || n.description || t('common.no_description'))}</span>`}
    </button></li>`;
  };

  const paintVirtualWindow = (ul: HTMLUListElement, force = false) => {
    const nodes = listNodesCache;
    if (!nodes.length) {
      if (force) ul.innerHTML = html`<li class="node-list-empty muted small">${t('graph.list_empty')}</li>`.value;
      return;
    }
    if (nodes.length <= VIRTUAL_THRESHOLD) {
      if (force) {
        listRangeKey = `all:${nodes.length}`;
        ul.innerHTML = html`${nodes.map(renderListRow)}`.value;
      }
      return;
    }
    const viewH = ul.clientHeight || 520;
    const scrollTop = ul.scrollTop;
    const start = Math.max(0, Math.floor(scrollTop / VIRTUAL_ROW_PX) - VIRTUAL_OVERSCAN);
    const end = Math.min(nodes.length, Math.ceil((scrollTop + viewH) / VIRTUAL_ROW_PX) + VIRTUAL_OVERSCAN);
    const rk = `${start}:${end}`;
    if (!force && rk === listRangeKey) return;
    listRangeKey = rk;
    const topPx = start * VIRTUAL_ROW_PX;
    const bottomPx = Math.max(0, (nodes.length - end) * VIRTUAL_ROW_PX);
    ul.innerHTML = html`${topPx > 0 ? html`<li class="node-list-spacer" aria-hidden="true" style="height:${topPx}px"></li>` : ''}${nodes.slice(start, end).map(renderListRow)}${bottomPx > 0 ? html`<li class="node-list-spacer" aria-hidden="true" style="height:${bottomPx}px"></li>` : ''}`.value;
  };

  const renderList = () => {
    const region = el('[data-region="list"]');
    root.querySelector('.graph-stage')?.classList.toggle('has-list', showList);
    const nodes = orderedVisibleNodes();
    const key = showList ? `${listSort}:${store.filters.query}:${nodes.map((n) => n.id).join(',')}` : 'closed';
    if (key === listKey && region.firstElementChild) return;
    listKey = key;
    listNodesCache = nodes;
    listClusterMapCache = new Map((store.data?.clusters ?? []).map((c) => [c.id, c]));
    listRangeKey = '';
    region.innerHTML = showList
      ? html`<div class="node-list" id="graph-node-list" aria-label="${t('graph.repository_list')}">
          <div class="node-list-head">
            <h2>${t('graph.repository_list')} <span class="muted tabular">${nodes.length}</span></h2>
            <div class="node-list-actions">
              ${renderSelect({
                attrs: html`data-list-sort`,
                className: 'select-xs',
                ariaLabel: t('graph.list_sort'),
                value: listSort,
                options: [
                  { value: 'starred', label: t(defaultSort(store.filters.query).field === 'relevance' ? 'data.relevance' : 'data.starred_date') },
                  { value: 'stars', label: t('data.stars') },
                  { value: 'name', label: t('data.repository') },
                ],
              })}
              <button type="button" class="btn btn-ghost btn-icon btn-sm" data-act="hide-list" aria-label="${t('common.close')}">${icon('x')}</button>
            </div>
          </div>
          <ul></ul>
        </div>`.value
      : html`<button type="button" class="btn btn-outline btn-sm list-toggle" data-act="show-list" aria-controls="graph-node-list" aria-expanded="false">${icon('list')}${t('graph.browse_as_list')}</button>`.value;
    if (showList) {
      const ul = region.querySelector<HTMLUListElement>('ul');
      if (ul) {
        paintVirtualWindow(ul, true);
        if (nodes.length > VIRTUAL_THRESHOLD) {
          ul.addEventListener('scroll', () => {
            if (listScrollRaf) return;
            listScrollRaf = requestAnimationFrame(() => {
              listScrollRaf = 0;
              paintVirtualWindow(ul);
            });
          }, { passive: true });
        }
      }
    }
    syncCanvasInset();
  };

  const syncListSelection = (scroll: boolean) => {
    const ul = el('[data-region="list"]').querySelector<HTMLUListElement>('.node-list ul');
    if (scroll && ul && store.selectedId != null && listNodesCache.length > VIRTUAL_THRESHOLD) {
      const idx = listNodesCache.findIndex((n) => n.id === store.selectedId);
      if (idx >= 0) {
        const targetTop = idx * VIRTUAL_ROW_PX;
        if (targetTop < ul.scrollTop || targetTop + VIRTUAL_ROW_PX > ul.scrollTop + ul.clientHeight) {
          ul.scrollTop = Math.max(0, targetTop - Math.floor(ul.clientHeight / 2));
        }
        paintVirtualWindow(ul, true);
      }
    }
    let target: HTMLElement | null = null;
    for (const btn of el('[data-region="list"]').querySelectorAll<HTMLButtonElement>('.node-list-item')) {
      const on = Number(btn.dataset.id) === store.selectedId;
      if (on) {
        btn.setAttribute('aria-current', 'true');
        target = btn;
      } else btn.removeAttribute('aria-current');
    }
    if (scroll && target) target.scrollIntoView({ block: 'nearest' });
  };

  const renderDetailsRegion = () => {
    const region = el('[data-region="details"]');
    const node = store.selected;
    window.clearTimeout(detailsClearTimer);
    const focusInside = document.activeElement instanceof HTMLElement && region.contains(document.activeElement);
    root.querySelector('.graph-page')?.classList.toggle('has-details', Boolean(node));
    if (!node) {
      renderedDetailsId = null;
      region.inert = true;
      if (focusInside) {
        (root.querySelector<HTMLElement>('.node-list-item[aria-current="true"]') ?? root.querySelector<HTMLElement>('[data-act="toggle-filters"]'))?.focus({ preventScroll: true });
      }
      if (reducedMotion()) region.innerHTML = '';
      else detailsClearTimer = window.setTimeout(() => { if (!store.selected) region.innerHTML = ''; }, 240);
      return;
    }
    const sameRepo = renderedDetailsId === node.id;
    const prevScroll = sameRepo ? (region.querySelector<HTMLElement>('.details-body')?.scrollTop ?? 0) : 0;
    renderedDetailsId = node.id;
    region.inert = false;
    const ordered = orderedVisibleNodes();
    const index = ordered.findIndex((n) => n.id === node.id);
    const nav = index >= 0 && ordered.length > 1 ? { hasPrev: index > 0, hasNext: index < ordered.length - 1 } : undefined;
    region.innerHTML = renderDetails(node, {
      ...details,
      pathActive: pathPickFrom === node.id || Boolean(activePath?.nodes.includes(node.id)),
      topic: null,
      nav,
      languages: store.filters.languages,
      lists: store.filters.lists,
      clusters: store.filters.clusters,
    }).value;
    if (sameRepo && prevScroll > 0) {
      const body = region.querySelector<HTMLElement>('.details-body');
      if (body) body.scrollTop = prevScroll;
    }
  };

  const scheduleHoverRender = () => {
    window.clearTimeout(hoverTimer);
    const region = root.querySelector<HTMLElement>('[data-region="hover"]');
    if (!region) return;
    // The details panel already describes the selected repository.
    if (hoverId == null || hoverId === store.selectedId) {
      exitThenRemove(region.querySelector<HTMLElement>('.hover-card'), 'is-exiting', 140);
      return;
    }
    hoverTimer = window.setTimeout(() => {
      const node = hoverId == null ? null : store.nodeById.get(hoverId);
      if (!node) return;
      region.innerHTML = renderHoverCard(node).value;
      // The card stays in its corner, unless the repository it describes is there.
      const card = region.querySelector<HTMLElement>('.hover-card')!;
      const box = card.getBoundingClientRect();
      const avatar = canvas?.avatarRect(node.id);
      const covers = avatar && avatar.right > box.left - 8 && avatar.left < box.right && avatar.top < box.bottom + 8 && avatar.bottom > box.top;
      card.classList.toggle('is-low', Boolean(covers));
    }, region.firstElementChild ? 0 : 40);
  };

  const updateCanvas = () => {
    canvas?.setView({
      visible: new Set(store.visibleNodes.map((n) => n.id)),
      selectedId: store.selectedId,
      pathNodes: activePath ? new Set(activePath.nodes) : undefined,
      pathEdges: activePath ? pathEdgeSet(activePath.nodes) : undefined,
      showTrajectories: store.settings.showTrajectories,
      hqRendering: store.settings.hqRendering,
      showClusterLabels: store.settings.showClusterLabels,
    });
  };

  const focusKey = (active: HTMLElement): string | null => {
    if (active.classList.contains('timeline-bar') && active.dataset.index) return `.timeline-bar[data-index="${active.dataset.index}"]`;
    if (!active.dataset.act) return null;
    const scope = active.closest('[data-region="details"]') ? '[data-region="details"] ' : '';
    const idSel = active.dataset.id ? `[data-id="${CSS.escape(active.dataset.id)}"]` : '';
    return `${scope}[data-act="${CSS.escape(active.dataset.act)}"]${idSel}`;
  };

  renderFrame();

  let filtersBefore = store.filters;
  cleanups.push(
    store.subscribe(['data'], renderFrame),
    store.subscribe(['filters'], () => {
      if (!canvas) return;
      const next = store.filters;
      const detailsAffected = next.languages !== filtersBefore.languages || next.lists !== filtersBefore.lists || next.clusters !== filtersBefore.clusters;
      filtersBefore = next;
      preserveFocus(root, () => {
        renderSummary();
        renderPanels();
        if (detailsAffected) renderDetailsRegion();
        renderList();
        syncListSelection(next.query === '' && store.selectedId != null);
        updateCanvas();
        syncChromeBadges();
        if (store.selectedId == null && !activePath) canvas!.fitVisible();
        if (!applyingRoute) writeRoute(pathPair, !stepping);
      }, focusKey);
    }),
    store.subscribe(['selection'], () => {
      if (!canvas) return;
      const fromRelated = document.activeElement instanceof HTMLElement && document.activeElement.classList.contains('related-item') && root.contains(document.activeElement);
      syncListSelection(true);
      renderDetailsRegion();
      renderPathBar();
      syncTitle();
      const srStatus = root.querySelector<HTMLElement>('[data-region="sr-status"]');
      if (srStatus) {
        const selected = store.selectedId != null ? store.nodeById.get(store.selectedId) : null;
        srStatus.textContent = selected ? `${selected.full_name} (${selected.stargazers_count}★)` : '';
      }
      if (fromRelated && store.selectedId != null) focusRelatedItem(root);
      updateCanvas();
      if (applyingRoute) return;
      if (store.selectedId == null) leaveRepo();
      else writeRoute(pathPair, !stepping);
    }),
    store.subscribe(['settings'], () => {
      if (!canvas) return;
      updateCanvas();
      renderDetailsRegion();
    }),
    onRoute((route) => {
      if (route.path !== '/' && route.path !== '/graph') return;
      previewRange = null;
      applyingRoute = true;
      const nextPath = applyRoute(route);
      applyingRoute = false;
      applyPathPair(nextPath, Boolean(nextPath));
    }),
  );

  const toggleCluster = (btn: HTMLElement) => {
    const id = Number(btn.dataset.id);
    if (Number.isFinite(id)) store.toggleIn('clusters', id);
  };
  const toggleList = (btn: HTMLElement) => btn.dataset.id && store.toggleIn('lists', btn.dataset.id);
  const toggleLanguage = (btn: HTMLElement) => btn.dataset.id && store.toggleIn('languages', btn.dataset.id);

  cleanups.push(
    onAction(root, 'click', {
      retry: () => void store.load(),
      'toggle-filters': () => {
        if (window.innerWidth < 1200 && store.selectedId != null) {
          store.select(null);
          setFiltersOpen(true);
        } else setFiltersOpen(!filtersOpen);
      },
      'close-filters': () => setFiltersOpen(false),
      'clear-search': () => store.setFilters({ query: '' }),
      'edit-search': () => openPalette(store.filters.query),
      'copy-link': (btn) => void copyWithFeedback(location.href, btn),
      'copy-repo': (btn) => btn.dataset.value && void copyWithFeedback(btn.dataset.value, btn),
      'tag-query': (btn) => {
        const tag = btn.dataset.id ?? '';
        if (!tag) return;
        store.setFilters({ query: tag });
      },
      'toggle-shortcuts': () => {
        showShortcuts = !showShortcuts;
        renderShortcuts();
      },
      'close-shortcuts': () => {
        showShortcuts = false;
        renderShortcuts();
      },
      'toggle-section': (btn) => {
        const key = btn.dataset.id ?? '';
        if (!key) return;
        if (collapsedSections.has(key)) collapsedSections.delete(key);
        else collapsedSections.add(key);
        preserveFocus(root, renderPanels, focusKey);
        if (!collapsedSections.has(key)) root.querySelector(`[data-act="toggle-section"][data-id="${key}"]`)?.closest('.rail-section')?.scrollIntoView({ block: 'nearest' });
      },
      'toggle-more': (btn) => {
        const key = btn.dataset.id ?? '';
        if (!key) return;
        if (expandedLists.has(key)) expandedLists.delete(key);
        else expandedLists.add(key);
        preserveFocus(root, renderPanels, focusKey);
      },
      'zoom-in': () => canvas?.zoomBy(1.35),
      'zoom-out': () => canvas?.zoomBy(1 / 1.35),
      'zoom-fit': () => canvas?.resetView(),
      'random-repo': pickRandomRepo,
      'export-png': () => {
        void canvas?.exportPng().then((blob) => {
          if (blob) downloadFile(`mynebula-graph-${new Date().toISOString().slice(0, 10)}.png`, blob, 'image/png');
        });
      },
      'start-path': () => {
        if (store.selectedId == null) return;
        if (pathPickFrom === store.selectedId) {
          clearPath();
          return;
        }
        pathPair = null;
        activePath = null;
        pathPickFrom = store.selectedId;
        renderPathBar();
        renderDetailsRegion();
        updateCanvas();
        writeRoute(null);
      },
      'clear-path': () => clearPath(),
      'trace-discover': (btn) => {
        const targetId = Number(btn.dataset.id);
        if (!Number.isFinite(targetId) || store.selectedId == null || targetId === store.selectedId) return;
        applyPathPair([store.selectedId, targetId], true);
        writeRoute(pathPair, true);
      },
      'select-hop': (btn) => {
        const id = Number(btn.dataset.id);
        if (!Number.isFinite(id)) return;
        store.select(id);
      },
      'prev-repo': () => stepSelectedRepo(-1),
      'next-repo': () => stepSelectedRepo(1),
      'clear-all': () => {
        clearPath(false);
        store.clearFilters();
        store.select(null);
      },
      'toggle-list': toggleList,
      list: toggleList,
      'toggle-cluster': toggleCluster,
      cluster: toggleCluster,
      'toggle-subcluster': (btn) => {
        const subId = btn.dataset.id ?? '';
        if (!subId) return;
        store.setFilters({ subcluster: store.filters.subcluster === subId ? null : subId });
      },
      'toggle-bridges': () => {
        store.setFilters({ bridgesOnly: !store.filters.bridgesOnly });
      },
      'toggle-language': toggleLanguage,
      language: toggleLanguage,
      'clear-lists': () => store.setFilters({ lists: new Set() }),
      'clear-clusters': () => store.setFilters({ clusters: new Set(), subcluster: null, bridgesOnly: false }),
      'clear-languages': () => store.setFilters({ languages: new Set() }),
      'timeline-clear': () => {
        previewRange = null;
        store.setFilters({ timeRange: null });
      },
      'timeline-year': (btn) => {
        const points = store.data?.timeline ?? [];
        const range = timelineYears(points).find((y) => y.year === btn.dataset.id)?.range;
        if (!range) return;
        const current = store.filters.timeRange;
        const same = current?.[0] === range[0] && current[1] === range[1];
        const whole = range[0] === 0 && range[1] === points.length - 1;
        store.setFilters({ timeRange: same || whole ? null : range });
      },
      'timeline-step': (btn) => {
        const range = store.filters.timeRange;
        const by = Number(btn.dataset.id);
        const last = (store.data?.timeline.length ?? 0) - 1;
        if (!range || range[0] + by < 0 || range[1] + by > last) return;
        stepping = true;
        store.setFilters({ timeRange: [range[0] + by, range[1] + by] });
        stepping = false;
      },
      'show-list': () => {
        showList = true;
        renderList();
        syncListSelection(true);
        if (activePath && activePath.nodes.length > 1) canvas?.fitNodes(activePath.nodes, 280);
        else if (store.selectedId != null) canvas?.recentre();
        else canvas?.fitVisible(280);
        (root.querySelector<HTMLElement>('.node-list-item') ?? root.querySelector<HTMLElement>('[data-act="hide-list"]'))?.focus();
      },
      'hide-list': () => {
        showList = false;
        renderList();
        if (activePath && activePath.nodes.length > 1) canvas?.fitNodes(activePath.nodes, 280);
        else if (store.selectedId != null) canvas?.recentre();
        else canvas?.fitVisible(280);
        root.querySelector<HTMLElement>('[data-act="show-list"]')?.focus();
      },
      select: (btn) => handleNodePick(Number(btn.dataset.id)),
      topic: (btn) => {
        if (!btn.dataset.id) return;
        const params = sharedViewParams(currentRoute().params);
        params.set('topic', btn.dataset.id);
        navigate('/data', params);
      },
      'close-details': () => store.select(null),
      'related-tab': (btn) => {
        details.relatedTab = btn.dataset.tab as DetailsState['relatedTab'];
        renderDetailsRegion();
        focusRelatedTab(root, details.relatedTab);
      },
    }),
  );

  const onKey = (e: KeyboardEvent) => {
    // Modal guard: while the shortcuts dialog is open, pause all background graph shortcuts and trap Tab inside it.
    if (showShortcuts) {
      if (e.key === 'Escape' || e.key === '?') {
        e.preventDefault();
        showShortcuts = false;
        renderShortcuts();
        return;
      }
      if (e.key === 'Tab') {
        const dialog = root.querySelector<HTMLElement>('.shortcuts-dialog');
        const focusables = dialog ? [...dialog.querySelectorAll<HTMLElement>('button, [href], [tabindex]:not([tabindex="-1"])')] : [];
        if (focusables.length) {
          e.preventDefault();
          const curIdx = focusables.indexOf(document.activeElement as HTMLElement);
          const nextIdx = e.shiftKey
            ? (curIdx <= 0 ? focusables.length - 1 : curIdx - 1)
            : (curIdx + 1) % focusables.length;
          focusables[nextIdx].focus();
        }
      }
      return;
    }
    const tab = moveRelatedTab(e);
    if (tab) {
      details.relatedTab = tab;
      renderDetailsRegion();
      focusRelatedTab(root, tab);
      return;
    }
    if (moveRelatedItem(e, root)) return;
    const list = root.querySelector<HTMLElement>('#graph-node-list');
    if (list && list.contains(document.activeElement) && !(document.activeElement as HTMLElement)?.closest('input, select, textarea') && arrowListNav(e, '.node-list-item', list)) return;

    const inField = Boolean((e.target as HTMLElement).closest('input, select, textarea'));
    const noMod = !e.metaKey && !e.ctrlKey && !e.altKey;
    if (noMod && !inField && !document.querySelector('.palette')) {
      const k = e.key.toLowerCase();
      if (e.key === '0') return e.preventDefault(), void canvas?.resetView();
      if (e.key === '+' || e.key === '=') return e.preventDefault(), void canvas?.zoomBy(1.35);
      if (e.key === '-') return e.preventDefault(), void canvas?.zoomBy(1 / 1.35);
      if (e.key === '[') return e.preventDefault(), void root.querySelector<HTMLElement>('[data-act="toggle-filters"]')?.click();
      if (k === 'l') {
        e.preventDefault();
        showList = !showList;
        renderList();
        if (showList) syncListSelection(true);
        return;
      }
      if (e.key === '/') {
        e.preventDefault();
        openPalette(store.filters.query);
        return;
      }
      if (k === 'r') return e.preventDefault(), pickRandomRepo();
      if (store.selectedId != null && openFromKey(e, root)) return;
      if (k === 'p') {
        if (pathPickFrom != null || pathPair != null) return e.preventDefault(), clearPath();
        if (store.selectedId != null) {
          e.preventDefault();
          pathPickFrom = store.selectedId;
          renderPathBar();
          renderDetailsRegion();
          return;
        }
      }
      if (k === 'j' && store.selectedId != null) return e.preventDefault(), stepSelectedRepo(1);
      if (k === 'k' && store.selectedId != null) return e.preventDefault(), stepSelectedRepo(-1);
      if (e.key === '?') {
        e.preventDefault();
        showShortcuts = !showShortcuts;
        renderShortcuts();
        return;
      }
    }
    if (e.key !== 'Escape' || document.querySelector('.palette') || inField) return;
    if (showShortcuts) {
      showShortcuts = false;
      renderShortcuts();
    } else if (pathPickFrom != null || pathPair != null) clearPath();
    else if (store.selectedId != null) store.select(null);
    else if (window.innerWidth < 900 && filtersOpen) setFiltersOpen(false);
    else if (showList) {
      showList = false;
      renderList();
    }
  };
  window.addEventListener('keydown', onKey);
  cleanups.push(() => window.removeEventListener('keydown', onKey));

  const onChange = (e: Event) => {
    const target = e.target as HTMLButtonElement | HTMLSelectElement;
    if (!target.matches('[data-list-sort]')) return;
    listSort = target.value as typeof listSort;
    renderList();
    syncListSelection(false);
  };
  const onRailOver = (e: MouseEvent) => {
    const tEl = e.target as HTMLElement;
    const clusterBtn = tEl.closest<HTMLElement>('[data-act="toggle-cluster"]');
    if (clusterBtn && root.contains(clusterBtn)) {
      canvas?.setExternalNodeHover(null);
      const id = Number(clusterBtn.dataset.id);
      if (Number.isFinite(id)) canvas?.setExternalClusterHover(id);
      return;
    }
    const listBtn = tEl.closest<HTMLElement>('.node-list-item');
    if (listBtn && root.contains(listBtn)) {
      canvas?.setExternalClusterHover(null);
      const id = Number(listBtn.dataset.id);
      if (Number.isFinite(id)) canvas?.setExternalNodeHover(id);
      return;
    }
    canvas?.setExternalClusterHover(null);
    canvas?.setExternalNodeHover(null);
  };
  const onRailLeave = () => {
    canvas?.setExternalClusterHover(null);
    canvas?.setExternalNodeHover(null);
  };

  const onResize = () => {
    syncCanvasInset();
  };

  root.addEventListener('change', onChange);
  root.addEventListener('mouseover', onRailOver);
  root.addEventListener('mouseleave', onRailLeave);
  window.addEventListener('resize', onResize, { passive: true });
  cleanups.push(
    () => root.removeEventListener('change', onChange),
    () => root.removeEventListener('mouseover', onRailOver),
    () => root.removeEventListener('mouseleave', onRailLeave),
    () => window.removeEventListener('resize', onResize),
    attachTimelineBrush(
      root,
      () => store.data?.timeline ?? [],
      () => store.filters.timeRange,
      (range) => {
        previewRange = range;
        renderTimelineOnly();
      },
      (range) => {
        previewRange = null;
        store.setFilters({ timeRange: range });
      },
    ),
  );

  return () => {
    window.clearTimeout(hoverTimer);
    window.clearTimeout(detailsClearTimer);
    cancelAnimationFrame(listScrollRaf);
    cleanups.forEach((fn) => fn());
    canvas?.destroy();
  };
};
