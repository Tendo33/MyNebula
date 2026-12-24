import { avatarUrl, html, onAction, qs, type Raw } from './html';
import { getLang, setLang, t } from './i18n';
import { icon } from './icons';
import { avatarMarkup, searchNote, exportRepos, formatDate, highlightMatch, reducedMotion, repoNameMarkup, searchReasons, type ExportFormat } from './pages/common';
import { compareHref } from './pages/compare';
import { sortRepos } from './pages/dataQuery';
import { currentRoute, navigate } from './router';
import {
  buildLanguageFacets,
  buildTagFacets,
  isOperatorOnlyQuery,
  matchesFacetSearch,
  normalizeSearchQuery,
  paletteTarget,
  parseStarsThreshold,
} from './search';
import { createRepoSearch, textCoverage, type SearchHit, type SearchHits } from './searchIndex';
import { hasActiveFilters, recentTimelineRange } from './filters';
import { inTimes } from './searchTime';
import { store } from './store';
import { getTheme, setTheme } from './theme';
import type { ClusterInfo, GraphNode } from './types';

export const shortcutLabel = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘K' : 'Ctrl K';

type FilterType = 'all' | 'repos' | 'clusters' | 'languages' | 'tags';
interface ActionDef {
  id: string;
  title: string;
  keywords: string;
  iconName: string;
  run: () => void;
}
type Result =
  | { type: 'repo'; id: number; title: string; subtitle?: string | null; meta: string; date?: string | null; data: GraphNode; hit: SearchHit }
  | { type: 'cluster'; id: number; title: string; subtitle?: string | null; meta: string; data: ClusterInfo }
  | { type: 'language' | 'tag'; id: string; title: string; subtitle: string; meta: string }
  | { type: 'action'; id: string; title: string; subtitle?: string; meta: string; iconName: string; run: () => void };

const TYPE_LABELS: Record<Result['type'], string> = {
  repo: 'search.type_repo',
  cluster: 'search.type_cluster',
  language: 'search.type_language',
  tag: 'search.type_tag',
  action: 'search.type_action',
};
const RECENT_KEY = 'nebula_recent_searches';
const STAR_RANGES = [1000, 10000, 50000];
/** Shown as examples too: the words on the button are what gets searched. */
const TIME_SEARCHES = ['time_recent', 'time_this_year', 'time_last_year', 'time_stale'];

const loadRecent = (): string[] => {
  try {
    return JSON.parse(localStorage.getItem(RECENT_KEY) ?? '[]');
  } catch {
    return [];
  }
};
const saveRecent = (items: string[]) => {
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify(items));
  } catch {
    // Keep session-only history when storage is unavailable.
  }
};

const buildActions = (): ActionDef[] => {
  const nextTheme = document.documentElement.classList.contains('dark') ? 'light' : 'dark';
  const nextLang = getLang() === 'zh' ? 'en' : 'zh';
  const exportVisible = (format: ExportFormat) => () => exportRepos(format, store.visibleNodes.length ? store.visibleNodes : store.nodes);
  const defs: [string, string, string, string, () => void][] = [
    ['go-graph', 'search.action_graph', 'graph map home nebula 图谱 首页 星云', 'network', () => navigate('/')],
    ['go-data', 'search.action_data', 'data table list csv 数据 表格 列表', 'table', () => navigate('/data')],
    ['go-recap', 'search.action_recap', 'recap review year history replay timeline 回顾 年度 总结 重放 历史', 'history', () => navigate('/recap')],
    ['go-settings', 'search.action_settings', 'settings config site appearance 设置 配置 外观', 'sliders', () => navigate('/settings')],
    ['toggle-theme', nextTheme === 'dark' ? 'search.action_theme_dark' : 'search.action_theme_light', `theme dark light mode appearance 主题 深色 浅色 暗黑 ${getTheme()}`, nextTheme === 'dark' ? 'moon' : 'sun', () => setTheme(nextTheme)],
    ['toggle-lang', nextLang === 'zh' ? 'search.action_lang_zh' : 'search.action_lang_en', 'language english chinese zh en 语言 中文 英文', 'globe', () => setLang(nextLang)],
    [
      'random-repo',
      'search.action_random_repo',
      'random explore surprise lucky repo 随机 探索 仓库',
      'shuffle',
      () => {
        const pool = store.visibleNodes.length ? store.visibleNodes : store.nodes;
        const pick = pool[Math.floor(Math.random() * pool.length)];
        if (pick) navigate(paletteTarget(currentRoute().path), { node: String(pick.id) });
      },
    ],
    ...(hasActiveFilters(store.filters)
      ? [['clear-filters', 'search.action_clear_filters', 'clear reset filters 清除 重置 筛选', 'x', () => { store.clearFilters(); store.select(null); }] as [string, string, string, string, () => void]]
      : []),
    ...(store.data
      ? [
          ...(store.data.timeline.length > 0
            ? [
                [
                  'filter-recent',
                  'search.action_filter_recent',
                  'recent latest new stars months timeline 近期 最近 新增 星标 时间',
                  'calendar',
                  () => {
                    const range = store.data ? recentTimelineRange(store.data.timeline, 3) : null;
                    if (!range) return;
                    store.setFilters({ timeRange: range });
                    if (currentRoute().path === '/settings') navigate('/');
                  },
                ] as [string, string, string, string, () => void],
              ]
            : []),
          ['export-md', 'search.action_export_md', 'export markdown awesome readme list 导出 文档 列表', 'fileText', exportVisible('md')] as [string, string, string, string, () => void],
          ['export-csv', 'search.action_export_csv', 'export csv excel table 导出 表格', 'download', exportVisible('csv')] as [string, string, string, string, () => void],
          ['export-canvas', 'search.action_export_canvas', 'export obsidian canvas json graph map 导出 画布', 'network', exportVisible('canvas')] as [string, string, string, string, () => void],
        ]
      : []),
    ['copy-link', 'search.action_copy_link', 'copy share link url 复制 分享 链接', 'link', () => void navigator.clipboard?.writeText(location.href).catch(() => {})],
    ['toggle-trajectories', 'search.action_toggle_trajectories', 'trajectories edges links lines 轨迹 连线 边', 'network', () => store.updateSettings({ showTrajectories: !store.settings.showTrajectories })],
    ['toggle-avatars', 'search.action_toggle_avatars', 'avatars hq quality rendering 头像 高质量 渲染', 'sliders', () => store.updateSettings({ hqRendering: !store.settings.hqRendering })],
    ['toggle-cluster-labels', 'search.action_toggle_cluster_labels', 'cluster labels territory names 聚类 标签 名称', 'tag', () => store.updateSettings({ showClusterLabels: !store.settings.showClusterLabels })],
  ];
  return defs.map(([id, label, keywords, iconName, run]) => ({ id, title: t(label), keywords, iconName, run }));
};

const facetCache = new WeakMap<
  GraphNode[],
  { languages: [string, number][]; tags: [string, number][] }
>();

const cachedFacetsFor = (nodes: GraphNode[]) => {
  let entry = facetCache.get(nodes);
  if (!entry) {
    entry = {
      languages: buildLanguageFacets(nodes, Number.POSITIVE_INFINITY),
      tags: buildTagFacets(nodes, Number.POSITIVE_INFINITY),
    };
    facetCache.set(nodes, entry);
  }
  return entry;
};

export const buildResults = (
  nodes: GraphNode[],
  clusters: ClusterInfo[],
  query: string,
  filter: FilterType,
  search: (query: string) => SearchHits = createRepoSearch(nodes),
): Result[] => {
  const raw = normalizeSearchQuery(query);
  if (!raw) return [];
  const commandOnly = raw.startsWith('>');
  const norm = commandOnly ? raw.slice(1).trim() : raw;
  const results: Result[] = [];
  if (commandOnly || filter === 'all') {
    const actions = buildActions().filter((a) => !norm || a.title.toLowerCase().includes(norm) || a.keywords.toLowerCase().includes(norm));
    const toRes = (a: ActionDef): Result => ({ type: 'action', id: a.id, title: a.title, meta: '', iconName: a.iconName, run: a.run });
    if (commandOnly) return actions.map(toRes);
    if (norm.length >= 2) actions.slice(0, 3).forEach((a) => results.push(toRes(a)));
  }
  const facetsOff = parseStarsThreshold(norm) !== null || isOperatorOnlyQuery(norm);
  if (filter === 'all' || filter === 'repos') {
    const hits = search(norm);
    const rows = nodes.filter((n) => hits.has(n.id));
    sortRepos(rows, { field: !isOperatorOnlyQuery(norm) ? 'relevance' : hits.times ? 'starred_at' : 'stargazers_count', direction: 'desc' }, hits)
      .slice(0, 20)
      .forEach((n) =>
        results.push({ type: 'repo', id: n.id, title: n.full_name, subtitle: n.ai_summary || n.description, meta: n.stargazers_count.toLocaleString(), date: hits.times?.[0] && (hits.times[0].field === 'updated' ? n.last_commit_time : n.starred_at), data: n, hit: hits.get(n.id)! }),
      );
  }
  if (facetsOff) return results;
  if (filter === 'all' || filter === 'clusters') {
    // With a time in the query, a topic counts what falls in it, and is left out when nothing does.
    const times = search(norm).times;
    const countOf = (c: ClusterInfo) => (times ? nodes.filter((n) => n.cluster_id === c.id && inTimes(times, n)).length : c.repo_count);
    clusters.filter((c) => c.name.toLowerCase().includes(norm) || textCoverage(norm, [c.name, c.description, ...(c.keywords ?? [])]) > 0.5).filter((c) => !times || countOf(c)).slice(0, 5).forEach((c) =>
      results.push({ type: 'cluster', id: c.id, title: c.name || t('search.cluster_fallback_name', { id: c.id }), subtitle: c.description, meta: t('search.repo_count', { count: countOf(c) }), data: c }),
    );
  }
  const facets = filter === 'all' || filter === 'languages' || filter === 'tags' ? cachedFacetsFor(nodes) : null;
  if (facets && (filter === 'all' || filter === 'languages')) {
    facets.languages.filter(([l]) => matchesFacetSearch(l, norm)).slice(0, 5).forEach(([l, count]) =>
      results.push({ type: 'language', id: l, title: l, subtitle: t('search.filter_by_language', { language: l }), meta: t('search.repo_count', { count }) }),
    );
  }
  if (facets && (filter === 'all' || filter === 'tags')) {
    facets.tags.filter(([tag]) => matchesFacetSearch(tag, norm)).slice(0, 5).forEach(([tag, count]) =>
      results.push({ type: 'tag', id: tag, title: tag, subtitle: t('search.filter_by_tag', { tag }), meta: t('search.repo_count', { count }) }),
    );
  }
  return results;
};

const resultIcon = (r: Result): Raw => {
  if (r.type === 'repo') return avatarMarkup(r.data.owner, avatarUrl(r.data.owner_avatar_url, 48), 'avatar avatar-sm');
  if (r.type === 'cluster') return html`<span class="dot dot-xl" style="background:${r.data.color}"></span>`;
  return html`<span class="accent">${icon(r.type === 'action' ? r.iconName : r.type === 'language' ? 'code' : 'tag')}</span>`;
};

let open: ((query?: string) => void) | null = null;
/** Open the search dialog, optionally with a query already in it. */
export const openPalette = (query?: string): void => open?.(query);

export const initPalette = (): void => {
  const host = document.createElement('div');
  document.body.appendChild(host);
  let isOpen = false;
  let closeTimer = 0;
  let query = '';
  let filter: FilterType = 'all';
  let selected = 0;
  let results: Result[] = [];
  let recent = loadRecent();
  let previousFocus: HTMLElement | null = null;

  const addRecent = (v: string) => {
    if (!v.trim()) return;
    recent = [v, ...recent.filter((item) => item !== v)].slice(0, 5);
    saveRecent(recent);
  };

  const close = () => {
    if (!isOpen) return;
    isOpen = false;
    window.clearTimeout(closeTimer);
    previousFocus?.focus();
    const els = [...host.querySelectorAll<HTMLElement>('.palette-backdrop, .palette')];
    if (!els.length || reducedMotion()) {
      host.innerHTML = '';
      return;
    }
    els.forEach((el) => {
      el.classList.add('is-exiting');
      el.inert = true;
    });
    closeTimer = window.setTimeout(() => {
      if (!isOpen) host.innerHTML = '';
    }, 160);
  };

  const go = (params: Record<string, string>) => navigate(paletteTarget(currentRoute().path), params);

  const goSearch = (v: string, facet: 'search' | 'language' = 'search') => {
    addRecent(query || v);
    close();
    go(facet === 'language' ? { language: v } : { q: v });
  };

  const onDataPage = () => paletteTarget(currentRoute().path) === '/data';

  /** Show every match in place. On the graph the query joins the filters already set. */
  const showAll = () => {
    const v = query.trim();
    if (!v) return;
    if (['/', '/graph'].includes(currentRoute().path)) {
      addRecent(v);
      close();
      store.select(null);
      store.setFilters({ query: v });
    } else goSearch(v);
  };

  const choose = (r: Result) => {
    if (r.type === 'action') {
      close();
      r.run();
      return;
    }
    addRecent(query);
    close();
    if (r.type === 'repo') go({ node: String(r.data.id) });
    else if (r.type === 'cluster') go({ cluster: String(r.data.id) });
    else if (r.type === 'language') go({ language: r.title });
    else go({ q: r.title });
  };

  const syncSelection = () => {
    const body = host.querySelector<HTMLElement>('[data-region="body"]');
    const input = host.querySelector<HTMLInputElement>('[data-input]');
    if (!body) return;
    if (!results.length || !query.trim()) {
      input?.removeAttribute('aria-activedescendant');
      return;
    }
    body.querySelectorAll<HTMLElement>('.palette-item').forEach((el, i) => el.setAttribute('aria-selected', String(i === selected)));
    input?.setAttribute('aria-activedescendant', `palette-option-${selected}`);
    body.querySelector(`[data-index="${selected}"]`)?.scrollIntoView({ block: 'nearest' });
  };

  const renderBody = () => {
    const body = host.querySelector<HTMLElement>('[data-region="body"]');
    const footer = host.querySelector<HTMLElement>('[data-region="count"]');
    if (!body || !footer) return;
    results = buildResults(store.nodes, store.data?.clusters ?? [], query, filter, store.search);
    selected = Math.min(selected, Math.max(results.length - 1, 0));
    body.setAttribute('role', results.length ? 'listbox' : 'presentation');
    const clearBtn = host.querySelector<HTMLElement>('[data-act="clear-query"]');
    if (clearBtn) clearBtn.hidden = !query;
    const hits = query.trim() && !query.trim().startsWith('>') ? store.search(normalizeSearchQuery(query)) : null;
    const matches = hits?.size ?? 0;
    const note = hits ? searchNote(hits) : '';
    // Names, uses, and tags find alternatives to one another; a list of dates or star counts does not.
    const rivals = isOperatorOnlyQuery(query) ? [] : results.flatMap((r) => (r.type === 'repo' ? [r.id] : [])).slice(0, 3);
    // With repositories matched, the row above the list already gives the full count.
    footer.textContent = results.length && !matches ? t('search.results_count', { count: results.length }) : '';
    qs(host, '[data-region="all"]').innerHTML = html`${note ? html`<p class="palette-corrected small muted" role="status">${note}</p>` : ''}${matches
      ? html`<button type="button" class="palette-all-btn" data-act="show-all">${icon(onDataPage() ? 'table' : 'network')}<span>${t(onDataPage() ? 'search.show_all_data' : 'search.show_all_graph', { count: matches })}</span><kbd class="hide-sm">⇧↵</kbd></button>${rivals.length > 1 ? html`<a class="btn btn-outline btn-sm palette-compare" data-act="compare" href="${compareHref(rivals)}">${icon('columns')}${t('compare.top', { count: rivals.length })}</a>` : ''}`
      : ''}`.value;

    if (!query.trim()) {
      const topLangs = buildLanguageFacets(store.nodes, 5);
      const topTags = buildTagFacets(store.nodes, 6);
      body.innerHTML = html`<div class="palette-empty">
        ${recent.length ? html`<div class="palette-group"><div class="palette-section-head"><span class="eyebrow">${t('search.recent')}</span><button class="link-btn small" data-act="clear-recent">${t('common.clear')}</button></div><div class="chips">${recent.map((item) => html`<button class="chip" data-act="fill" data-value="${item}">${icon('clock')}${item}</button>`)}</div></div>` : ''}
        <div class="palette-group"><span class="eyebrow">${t('search.quick_time')}</span><div class="chips">${TIME_SEARCHES.map((key) => html`<button class="chip chip-accent" data-act="fill" data-value="${t(`search.${key}`)}">${icon('calendar')}${t(`search.${key}`)}</button>`)}</div></div>
        ${topLangs.length ? html`<div class="palette-group"><span class="eyebrow">${t('search.quick_languages')}</span><div class="chips">${topLangs.map(([l, c]) => html`<button class="chip chip-accent" data-act="fill" data-value="${l}">${icon('code')}${l}<span class="chip-count tabular">${c}</span></button>`)}</div></div>` : ''}
        ${topTags.length ? html`<div class="palette-group"><span class="eyebrow">${t('search.quick_tags')}</span><div class="chips">${topTags.map(([tag, c]) => html`<button class="chip chip-accent" data-act="fill" data-value="${tag}">${icon('tag')}${tag}<span class="chip-count tabular">${c}</span></button>`)}</div></div>` : ''}
        <div class="palette-group"><span class="eyebrow">${t('search.quick_stars')}</span><div class="chips">${STAR_RANGES.map((min) => html`<button class="chip chip-accent" data-act="stars" data-value="${min}">${icon('star')}${min / 1000}k+</button>`)}</div></div>
        <div class="palette-group"><span class="eyebrow">${t('search.quick_actions')}</span><div class="chips">${buildActions().slice(0, 6).map((a) => html`<button class="chip chip-accent" data-act="run-action" data-id="${a.id}">${icon(a.iconName)}${a.title}</button>`)}</div></div>
      </div>`.value;
      syncSelection();
      return;
    }
    const clean = query.trim().startsWith('>') ? query.trim().slice(1).trim() : query.trim();
    body.innerHTML = results.length
      ? html`${results.map(
          (r, i) => html`<button class="palette-item" role="option" id="palette-option-${i}" data-act="choose" data-index="${i}" aria-selected="${i === selected}">
            ${resultIcon(r)}
            <span class="palette-item-body">
              <span class="palette-item-title">${r.type === 'repo' ? html`<span class="truncate strong">${repoNameMarkup(r.data.owner, r.data.name, r.hit.marks)}</span>` : html`<span class="truncate strong">${highlightMatch(r.title, clean)}</span>`}${r.type === 'repo' ? '' : html`<span class="type-tag">${t(TYPE_LABELS[r.type])}</span>`}</span>
              ${r.subtitle ? html`<span class="muted small truncate">${highlightMatch(r.subtitle, r.type === 'repo' ? r.hit.marks : clean)}</span>` : ''}
              ${r.type === 'repo' ? searchReasons(r.hit) : ''}
            </span>
            <span class="stars palette-meta muted small nowrap tabular">${r.type === 'repo' && r.date ? html`${icon('calendar')}${formatDate(r.date)}` : html`${r.type === 'repo' ? icon('star') : ''}${r.meta}`}${r.type === 'repo' && r.data.language ? html`<span class="hide-sm"> · ${r.data.language}</span>` : ''}</span>
            <span class="palette-arrow">${icon('arrowRight')}</span>
          </button>`,
        )}`.value
      : html`<div class="pad"><p class="small">${t('search.noResults', { query: query.trim() })}</p><p class="muted small">${t('search.tryDifferent')}</p></div>`.value;
    syncSelection();
  };

  open = (initial = '') => {
    if (isOpen) return;
    window.clearTimeout(closeTimer);
    isOpen = true;
    previousFocus = document.activeElement as HTMLElement | null;
    query = initial;
    filter = 'all';
    selected = 0;
    const filters: [FilterType, string][] = [
      ['all', t('search.all')],
      ['repos', t('search.repos')],
      ['clusters', t('search.clusters')],
      ['languages', t('search.languages')],
      ['tags', t('search.tags')],
    ];
    host.innerHTML = html`<div class="palette-backdrop" data-act="close"></div>
      <div class="palette" role="dialog" aria-modal="true" aria-label="${t('search.placeholder')}">
        <div class="palette-input">
          ${icon('search')}
          <input type="text" data-input role="combobox" aria-autocomplete="list" aria-expanded="true" aria-controls="palette-listbox" placeholder="${t('search.placeholder')}" aria-label="${t('search.placeholder')}" />
          <button type="button" class="link-btn small palette-clear" data-act="clear-query" hidden>${t('common.clear')}</button>
          <kbd class="hide-sm">${shortcutLabel}</kbd>
          <button class="btn btn-ghost btn-icon btn-sm" data-act="close" aria-label="${t('common.close')}">${icon('x')}</button>
        </div>
        <div class="palette-filters toggle-group">${filters.map(
          ([k, label]) => html`<button class="toggle-item" data-act="filter" data-value="${k}" aria-pressed="${filter === k}">${label}</button>`,
        )}</div>
        <div class="palette-all" data-region="all"></div>
        <div class="palette-body" id="palette-listbox" data-region="body"></div>
        <div class="palette-footer small muted">
          <span><kbd>↑↓</kbd>${t('search.navigate')}</span>
          <span><kbd>↵</kbd>${t('search.select')}</span>
          <span><kbd>esc</kbd>${t('search.close')}</span>
          <span class="grow"></span><span class="tabular" data-region="count"></span>
        </div>
      </div>`.value;
    const input = host.querySelector<HTMLInputElement>('[data-input]')!;
    input.value = initial;
    renderBody();
    input.focus();
    input.select();
  };

  const setQuery = (next: string) => {
    query = next;
    const input = host.querySelector<HTMLInputElement>('[data-input]');
    if (input) {
      input.value = next;
      input.focus();
    }
    selected = 0;
    renderBody();
  };

  onAction(host, 'click', {
    close,
    filter: (btn) => {
      filter = btn.dataset.value as FilterType;
      host.querySelectorAll('[data-act="filter"]').forEach((el) => el.setAttribute('aria-pressed', String(el === btn)));
      renderBody();
    },
    'show-all': showAll,
    fill: (btn) => setQuery(btn.dataset.value!),
    'clear-query': () => setQuery(''),
    stars: (btn) => goSearch(`stars:>${btn.dataset.value}`),
    'clear-recent': () => {
      recent = [];
      saveRecent(recent);
      renderBody();
    },
    choose: (btn) => choose(results[Number(btn.dataset.index)]),
    // The link itself navigates; only the dialog has to go.
    compare: () => {
      addRecent(query);
      close();
    },
    'run-action': (btn) => {
      const action = buildActions().find((a) => a.id === btn.dataset.id);
      if (!action) return;
      close();
      action.run();
    },
  });

  host.addEventListener('input', (e) => {
    query = (e.target as HTMLInputElement).value;
    selected = 0;
    renderBody();
  });

  // Back changes the page underneath, so the dialog goes too.
  window.addEventListener('popstate', () => close());
  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (isOpen) close();
      else open?.();
      return;
    }
    if (!isOpen || e.isComposing) return;
    const inInput = document.activeElement instanceof HTMLInputElement && host.contains(document.activeElement);
    if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && inInput && results.length) {
      e.preventDefault();
      selected = Math.max(0, Math.min(results.length - 1, selected + (e.key === 'ArrowDown' ? 1 : -1)));
      syncSelection();
    } else if (e.key === 'Enter' && inInput) {
      e.preventDefault();
      if (e.shiftKey) showAll();
      else if (results[selected]) choose(results[selected]);
      else if (query.trim()) goSearch(query.trim());
    } else if (e.key === 'Escape') {
      e.preventDefault();
      close();
    } else if (e.key === 'Tab') {
      const focusable = [...host.querySelectorAll<HTMLElement>('input, button, a[href]')].filter((el) => !el.hidden);
      const idx = focusable.indexOf(document.activeElement as HTMLElement);
      if (e.shiftKey && idx <= 0) {
        e.preventDefault();
        focusable[focusable.length - 1]?.focus();
      } else if (!e.shiftKey && idx === focusable.length - 1) {
        e.preventDefault();
        focusable[0]?.focus();
      }
    }
  });
};
