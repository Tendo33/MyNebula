import { avatarUrl, html, type Raw } from '../html';
import { t } from '../i18n';
import { icon } from '../icons';
import { arrowListNav, avatarMarkup, compactCount, formatDate, formatInlineCode, formatRelativeAge, stripInlineCode } from '../pages/common';
import { compareHref } from '../pages/compare';
import { href } from '../router';
import { detailTopicLabels } from '../search';
import { discoverSemanticNeighborhood } from './path';
import { store } from '../store';
import { UNCATEGORIZED_LIST_ID, type GraphNode, type GraphPayload } from '../types';

export type RelatedTab = 'similar' | 'discover' | 'sameTags' | 'sameLang';
const RELATED_TABS: RelatedTab[] = ['similar', 'discover', 'sameTags', 'sameLang'];

export const focusRelatedTab = (root: ParentNode, tab: RelatedTab): void => {
  root.querySelector<HTMLElement>(`[data-region="details"] [data-act="related-tab"][data-tab="${tab}"]`)?.focus({ preventScroll: true });
};

export const moveRelatedTab = (event: KeyboardEvent): RelatedTab | null => {
  if ((event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') || event.altKey || event.metaKey || event.ctrlKey) return null;
  const active = document.activeElement;
  if (!(active instanceof HTMLElement) || active.dataset.act !== 'related-tab') return null;
  const idx = RELATED_TABS.indexOf(active.dataset.tab as RelatedTab);
  if (idx < 0) return null;
  event.preventDefault();
  return RELATED_TABS[(idx + (event.key === 'ArrowRight' ? 1 : RELATED_TABS.length - 1)) % RELATED_TABS.length];
};

export const focusRelatedItem = (root: ParentNode): void => {
  const region = root.querySelector<HTMLElement>('[data-region="details"]');
  if (!region) return;
  const target = region.querySelector<HTMLElement>('.related-item') ?? region.querySelector<HTMLElement>('[data-act="related-tab"][aria-pressed="true"]');
  target?.focus({ preventScroll: true });
  target?.scrollIntoView({ block: 'nearest' });
};

export const moveRelatedItem = (event: KeyboardEvent, root: HTMLElement): boolean => {
  if (event.altKey || event.metaKey || event.ctrlKey) return false;
  const active = document.activeElement;
  if (!(active instanceof HTMLElement) || !root.contains(active)) return false;
  if (active.dataset.act === 'related-tab' && event.key === 'ArrowDown') {
    const first = active.closest('[data-region="details"]')?.querySelector<HTMLElement>('.related-item');
    if (!first) return false;
    event.preventDefault();
    first.focus({ preventScroll: true });
    first.scrollIntoView({ block: 'nearest' });
    return true;
  }
  if (!active.classList.contains('related-item')) return false;
  const list = active.closest<HTMLElement>('.related-list');
  if (!list) return false;
  if (event.key === 'ArrowUp' && list.querySelector('.related-item') === active) {
    const tab = list.closest('.details-related')?.querySelector<HTMLElement>('[data-act="related-tab"][aria-pressed="true"]');
    if (!tab) return false;
    event.preventDefault();
    tab.focus({ preventScroll: true });
    return true;
  }
  return arrowListNav(event, '.related-item', list);
};

type SimilarRaw = {
  repo: GraphNode;
  score: number;
  signals?: import('../types').EdgeSignals;
  sharedTags: string[];
  sameList: boolean;
};

type DiscoverRaw = {
  repo: GraphNode;
  viaNames: string[];
  viaCount: number;
};

type SameTagRaw = {
  repo: GraphNode;
  overlap: string[];
};

interface RelatedNodeCache {
  similar?: SimilarRaw[];
  discover?: DiscoverRaw[];
  sameTags?: SameTagRaw[];
  sameLang?: GraphNode[];
}

const MAX_RELATED_CACHE = 250;
let relatedCacheData: GraphPayload | null = null;
const relatedCache = new Map<number, RelatedNodeCache>();

const getCacheBucket = (nodeId: number): RelatedNodeCache => {
  if (store.data !== relatedCacheData) {
    relatedCacheData = store.data;
    relatedCache.clear();
  }
  let bucket = relatedCache.get(nodeId);
  if (!bucket) {
    if (relatedCache.size >= MAX_RELATED_CACHE) {
      const oldest = relatedCache.keys().next().value;
      if (oldest !== undefined) relatedCache.delete(oldest);
    }
    bucket = {};
    relatedCache.set(nodeId, bucket);
  }
  return bucket;
};

const computeSimilar = (node: GraphNode): SimilarRaw[] => {
  const emptySet: ReadonlySet<string> = new Set();
  const nodeTags = store.normalizedTagsByNode.get(node.id) ?? emptySet;
  const lists = new Set(node.star_list_ids.filter((lid) => lid !== UNCATEGORIZED_LIST_ID));
  return (store.weightedAdjacency.get(node.id) ?? []).flatMap(({ id, weight: score, signals }) => {
    const repo = store.nodeById.get(id);
    if (!repo) return [];
    const otherTags = store.normalizedTagsByNode.get(repo.id) ?? emptySet;
    const sharedTags = [...otherTags].filter((tag) => nodeTags.has(tag)).slice(0, 2);
    const sameList = signals ? Boolean(signals.list) : repo.star_list_ids.some((lid) => lists.has(lid));
    return [{ repo, score, signals, sharedTags, sameList }];
  });
};

const computeDiscover = (node: GraphNode): DiscoverRaw[] =>
  discoverSemanticNeighborhood(node.id, store.weightedAdjacency, 10).flatMap(({ id, via, viaCount }) => {
    const repo = store.nodeById.get(id);
    if (!repo) return [];
    const viaNames = via
      .map((vid) => store.nodeById.get(vid)?.name)
      .filter((name): name is string => Boolean(name))
      .slice(0, 2);
    return [{ repo, viaNames, viaCount }];
  });

/** Uses the inverted `store.nodesByTag` index so tag overlap avoids scanning the entire graph. */
const computeSameTags = (node: GraphNode): SameTagRaw[] => {
  const nodeTags = store.normalizedTagsByNode.get(node.id);
  if (!nodeTags?.size) return [];
  const candidates = new Map<number, { repo: GraphNode; overlap: string[] }>();
  for (const tag of nodeTags) {
    for (const cand of store.nodesByTag.get(tag) ?? []) {
      if (cand.id === node.id) continue;
      let entry = candidates.get(cand.id);
      if (!entry) {
        entry = { repo: cand, overlap: [] };
        candidates.set(cand.id, entry);
      }
      entry.overlap.push(tag);
    }
  }
  return [...candidates.values()]
    .map(({ repo, overlap }) => {
      const otherSize = store.normalizedTagsByNode.get(repo.id)?.size ?? overlap.length;
      const ratio = overlap.length / Math.max(Math.min(nodeTags.size, otherSize), 1);
      return { repo, overlap, ratio };
    })
    .filter(({ overlap, ratio }) => overlap.length >= 1 && ratio >= 0.25)
    .sort((a, b) => b.overlap.length - a.overlap.length || b.ratio - a.ratio || b.repo.stargazers_count - a.repo.stargazers_count)
    .slice(0, 10)
    .map(({ repo, overlap }) => ({ repo, overlap: overlap.slice(0, 3) }));
};

const computeSameLang = (node: GraphNode): GraphNode[] =>
  node.language
    ? (store.nodesByLanguage.get(node.language) ?? []).filter((n) => n.id !== node.id).slice(0, 10)
    : [];

type RelatedEntry = { repo: GraphNode; reason?: string; traceable?: boolean };

const formatRelatedTab = (node: GraphNode, tab: RelatedTab): RelatedEntry[] => {
  const bucket = getCacheBucket(node.id);
  if (tab === 'similar') {
    const raw = (bucket.similar ??= computeSimilar(node));
    return raw.map(({ repo, score, signals, sharedTags, sameList }) => {
      const shared = sharedTags.join(', ');
      const pct = Math.max(1, Math.min(99, Math.round(score * 100)));
      if (signals) {
        const parts: string[] = [];
        if (signals.sem && signals.sem > 0) parts.push(t('repoDetails.reason_semantic_signal', { pct: Math.round(signals.sem * 100) }));
        if (shared) parts.push(shared);
        if (sameList) parts.push(t('repoDetails.reason_list'));
        if (!parts.length && signals.lang) parts.push(t('repoDetails.reason_lang_only'));
        return { repo, reason: parts.join(' · ') || t('repoDetails.reason_semantic', { pct }) };
      }
      const meta = [shared, sameList ? t('repoDetails.reason_list') : ''].filter(Boolean).join(' · ');
      return { repo, reason: meta || t('repoDetails.reason_semantic', { pct }) };
    });
  }
  if (tab === 'discover') {
    const raw = (bucket.discover ??= computeDiscover(node));
    return raw.map(({ repo, viaNames, viaCount }) => {
      const names = viaNames.join(', ');
      const extra = viaCount > viaNames.length ? ` +${viaCount - viaNames.length}` : '';
      return {
        repo,
        reason: names ? `${t('repoDetails.reason_via', { names })}${extra}` : undefined,
        traceable: true,
      };
    });
  }
  if (tab === 'sameTags') {
    const raw = (bucket.sameTags ??= computeSameTags(node));
    return raw.map(({ repo, overlap }) => ({ repo, reason: overlap.join(', ') }));
  }
  const raw = (bucket.sameLang ??= computeSameLang(node));
  return raw.map((repo) => ({ repo }));
};

export const relatedFor = (node: GraphNode): Record<RelatedTab, RelatedEntry[]> => ({
  similar: formatRelatedTab(node, 'similar'),
  discover: formatRelatedTab(node, 'discover'),
  sameTags: formatRelatedTab(node, 'sameTags'),
  sameLang: formatRelatedTab(node, 'sameLang'),
});

const safeHomepage = (url: string | null | undefined): string | null => {
  const trimmed = url?.trim() ?? '';
  if (!trimmed || /\s/.test(trimmed)) return null;
  try {
    const parsed = new URL(trimmed);
    return (parsed.protocol === 'http:' || parsed.protocol === 'https:') && parsed.hostname ? parsed.href : null;
  } catch {
    return null;
  }
};

const repoAvatar = (node: GraphNode, size: 'sm' | 'md') =>
  avatarMarkup(node.owner, avatarUrl(node.owner_avatar_url, size === 'sm' ? 48 : 80), `avatar avatar-${size}`);

const relatedItem = ({ repo, reason, traceable }: RelatedEntry, allowTrace: boolean): Raw => {
  const btn = html`<button type="button" class="related-item" data-act="select" data-id="${repo.id}">
    ${repoAvatar(repo, 'sm')}
    <span class="related-body">
      <span class="related-title"><span class="truncate strong">${repo.name}</span><span class="dim small nowrap">${[repo.language, formatRelativeAge(repo.last_commit_time)].filter(Boolean).join(' · ')}</span></span>
      <span class="muted small clamp-1">${stripInlineCode(repo.description || repo.ai_summary || t('common.no_description'))}</span>
      ${reason ? html`<span class="dim small truncate">${reason}</span>` : ''}
    </span>
    <span class="related-stars dim small tabular">${compactCount(repo.stargazers_count)}</span>
  </button>`;
  if (!traceable || !allowTrace) return btn;
  return html`<div class="related-row">
    ${btn}
    <button type="button" class="btn btn-ghost btn-icon btn-sm related-trace" data-act="trace-discover" data-id="${repo.id}" title="${t('repoDetails.trace_path')}" aria-label="${t('repoDetails.trace_path')}">${icon('route')}</button>
  </div>`;
};

const OPEN_IN = [
  { key: 'g', label: 'GitHub', url: (n: GraphNode) => n.html_url },
  { key: 'd', label: 'DeepWiki', url: (n: GraphNode) => `https://deepwiki.com/${n.full_name}` },
  { key: 'z', label: 'zRead', url: (n: GraphNode) => `https://zread.ai/${n.full_name}` },
];

/** G, D and Z open the repository in the details panel on GitHub, DeepWiki and zRead. */
export const openFromKey = (event: KeyboardEvent, root: ParentNode): boolean => {
  const link = [...root.querySelectorAll<HTMLElement>('.details [data-open-key]')].find((a) => a.dataset.openKey === event.key.toLowerCase());
  if (!link || event.repeat) return false;
  event.preventDefault();
  link.click();
  return true;
};

export interface DetailsState {
  relatedTab: RelatedTab;
  graphLink?: boolean;
  pathAction?: boolean;
  pathActive?: boolean;
  clusters?: ReadonlySet<number>;
  languages?: ReadonlySet<string>;
  lists?: ReadonlySet<string>;
  topic?: string | null;
  month?: string | null;
  nav?: { hasPrev: boolean; hasNext: boolean };
}

export const renderDetails = (node: GraphNode, state: DetailsState): Raw => {
  const lists = (store.data?.star_lists ?? []).filter((l) => l.id !== UNCATEGORIZED_LIST_ID && node.star_list_ids.includes(l.id));
  const cluster = store.data?.clusters.find((c) => c.id === node.cluster_id);
  const bridge = store.bridgeByNode.get(node.id);
  const bridgedClusters = bridge
    ? bridge.externalClusters
        .map((cid) => store.data?.clusters.find((c) => c.id === cid))
        .filter((c): c is NonNullable<typeof c> => Boolean(c))
        .slice(0, 3)
    : [];
  const topics = detailTopicLabels(node.topics ?? [], node.ai_tags ?? []);
  const selectedTopic = state.topic?.trim().toLowerCase() ?? '';
  const summary = (node.ai_summary || node.description || '').trim();
  const current = formatRelatedTab(node, state.relatedTab);
  const bucket = getCacheBucket(node.id);
  const tabCount = (tab: RelatedTab): number | null => {
    if (tab === state.relatedTab) return current.length;
    if (tab === 'similar') return (store.weightedAdjacency.get(node.id) ?? []).length;
    if (tab === 'sameLang') return node.language ? Math.min(10, Math.max(0, (store.nodesByLanguage.get(node.language)?.length ?? 0) - 1)) : 0;
    if (tab === 'discover') return bucket.discover ? bucket.discover.length : null;
    return bucket.sameTags ? bucket.sameTags.length : null;
  };
  const emptyKey =
    state.relatedTab === 'similar'
      ? 'repoDetails.noSimilar'
      : state.relatedTab === 'discover'
        ? 'repoDetails.noDiscover'
        : state.relatedTab === 'sameTags'
          ? 'repoDetails.noSameTags'
          : 'repoDetails.noSameLang';
  const toggle = (tab: RelatedTab, label: string) => {
    const count = tabCount(tab);
    return html`<button type="button" class="toggle-item" data-act="related-tab" data-tab="${tab}" aria-pressed="${state.relatedTab === tab}">${label}${count != null ? html`<span class="toggle-count tabular">${count}</span>` : ''}</button>`;
  };
  const starredMonth = node.starred_at?.slice(0, 7);
  const updatedAge = formatRelativeAge(node.last_commit_time);
  const homepage = safeHomepage(node.homepage);
  // The author's own line, next to the generated summary.
  const original = node.ai_summary?.trim() && node.description?.trim() !== summary ? (node.description ?? '').trim() : '';
  // The two closest are the ones it is most often chosen against.
  const rivals = (store.weightedAdjacency.get(node.id) ?? []).slice(0, 2).map(({ id }) => id);
  const sameLanguage = node.language ? (store.nodesByLanguage.get(node.language)?.length ?? 0) : 0;

  return html`<div class="details" data-repo-id="${node.id}">
    <div class="details-header">
      <div class="details-topline">
        <span class="details-owner-row">
          ${repoAvatar(node, 'sm')}
          <span class="muted truncate">${node.owner}</span>
          ${node.archived ? html`<span class="badge" title="${t('repoDetails.archived_hint')}">${t('repoDetails.archived')}</span>` : ''}
        </span>
        <div class="details-header-actions">
          ${state.nav
            ? html`<button class="btn btn-ghost btn-icon btn-sm" data-act="prev-repo" ${state.nav.hasPrev ? '' : html`disabled`} title="${t('repoDetails.prev_repo')}" aria-label="${t('repoDetails.prev_repo')}">${icon('chevronLeft')}</button>
                <button class="btn btn-ghost btn-icon btn-sm" data-act="next-repo" ${state.nav.hasNext ? '' : html`disabled`} title="${t('repoDetails.next_repo')}" aria-label="${t('repoDetails.next_repo')}">${icon('chevronRight')}</button>`
            : ''}
          ${state.pathAction
            ? html`<button class="btn btn-ghost btn-icon btn-sm ${state.pathActive ? 'is-active-tool' : ''}" data-act="start-path" aria-pressed="${Boolean(state.pathActive)}" title="${t('graph.find_path')}" aria-label="${t('graph.find_path')}">${icon('route')}</button>`
            : ''}
          <button class="btn btn-ghost btn-icon btn-sm" data-act="copy-link" title="${t('common.copy_link')}" aria-label="${t('common.copy_link')}">${icon('link')}</button>
          <button class="btn btn-ghost btn-icon btn-sm" data-act="close-details" title="${t('repoDetails.close')}" aria-label="${t('repoDetails.close')}">${icon('x')}</button>
        </div>
      </div>
      <div class="details-name"><h2><a href="${node.html_url}" target="_blank" rel="noopener noreferrer" title="${node.full_name}">${node.name}</a></h2><button type="button" class="details-copy-repo" data-act="copy-repo" data-value="${node.full_name}" title="${t('common.copy_repo')}" aria-label="${t('common.copy_repo')}">${icon('copy')}</button></div>
    </div>
    <div class="details-body">
      <div class="details-open">
        ${OPEN_IN.map(({ key, label, url }, i) => html`<a class="btn ${i ? 'btn-outline' : 'btn-primary'}" href="${url(node)}" target="_blank" rel="noopener noreferrer" data-open-key="${key}" aria-keyshortcuts="${key.toUpperCase()}" title="${t(`repoDetails.open_${label.toLowerCase()}`)} (${key.toUpperCase()})">${label}</a>`)}
        <button type="button" class="btn btn-outline btn-icon" data-act="copy-repo" data-value="git clone https://github.com/${node.full_name}.git" title="${t('repoDetails.copy_clone')}" aria-label="${t('repoDetails.copy_clone')}">${icon('terminal')}</button>
      </div>
      <div class="details-about">
        <p class="details-summary">${summary ? formatInlineCode(summary) : t('repoDetails.no_ai_summary')}</p>
        ${original ? html`<p class="dim small clamp-2" title="${original}">${formatInlineCode(original)}</p>` : ''}
      </div>
      ${topics.length
        ? html`<div class="badges">${topics.map(({ label, filterable }) =>
            state.topic !== undefined && filterable
              ? html`<button class="badge" data-act="topic" data-id="${label}" aria-pressed="${selectedTopic === label.toLowerCase()}" title="${t('search.filter_by_topic', { topic: label })}">${label}</button>`
              : html`<button class="badge" data-act="tag-query" data-id="${label}" title="${t('search.filter_by_tag', { tag: label })}">${label}</button>`,
          )}</div>`
        : ''}
      ${state.graphLink || homepage
        ? html`<div class="details-links">
            ${state.graphLink ? html`<a href="${href('/', { node: String(node.id) })}">${icon('network')}${t('repoDetails.view_in_graph')}</a>` : ''}
            ${homepage ? html`<a href="${homepage}" target="_blank" rel="noopener noreferrer">${t('repoDetails.homepage')} ${icon('external')}</a>` : ''}
          </div>`
        : ''}
      <dl class="facts">
        <div><dt>${t('repoDetails.stars')}</dt><dd class="tabular">${node.stargazers_count.toLocaleString()}</dd></div>
        ${node.language ? html`<div><dt>${t('data.language')}</dt><dd><button class="cluster-tag" data-act="language" data-id="${node.language}" aria-pressed="${state.languages?.has(node.language) ?? false}" title="${t('search.filter_by_language', { language: node.language })}">${node.language}</button></dd></div>` : ''}
        ${cluster ? html`<div><dt>${t('data.cluster')}</dt><dd><button type="button" class="cluster-tag" data-act="cluster" data-id="${cluster.id}" aria-pressed="${state.clusters?.has(cluster.id) ?? false}" title="${t('search.filter_by_cluster', { cluster: cluster.name })}"><span class="dot" style="--dot:${cluster.color}"></span><span class="truncate">${cluster.name}</span></button></dd></div>` : ''}
        ${bridgedClusters.length ? html`<div><dt>${t('repoDetails.bridges')}</dt><dd>${bridgedClusters.map((bc) => html`<button type="button" class="cluster-tag" data-act="cluster" data-id="${bc.id}" aria-pressed="${state.clusters?.has(bc.id) ?? false}" title="${t('search.filter_by_cluster', { cluster: bc.name })}"><span class="dot" style="--dot:${bc.color}"></span><span class="truncate">${bc.name}</span></button>`)}</dd></div>` : ''}
        ${lists.length
          ? html`<div><dt>${t('graph.my_lists')}</dt><dd>${
              state.lists
                ? lists.map((l) => html`<button class="cluster-tag" data-act="list" data-id="${l.id}" aria-pressed="${state.lists?.has(l.id) ?? false}" title="${l.name}">${l.name}</button>`)
                : lists.map((l) => l.name).join(' · ')
            }</dd></div>`
          : ''}
        ${node.license ? html`<div><dt>${t('repoDetails.license')}</dt><dd><span class="tabular">${node.license}</span></dd></div>` : ''}
        ${node.starred_at
          ? html`<div><dt>${t('repoDetails.starred')}</dt><dd class="tabular">${
              state.month !== undefined && starredMonth
                ? html`<button class="cluster-tag tabular" data-act="month" data-id="${starredMonth}" aria-pressed="${state.month === starredMonth}" title="${t('search.filter_by_month', { month: starredMonth })}"><time datetime="${node.starred_at}">${formatDate(node.starred_at)}</time></button>`
                : html`<time datetime="${node.starred_at}">${formatDate(node.starred_at)}</time>`
            }</dd></div>`
          : ''}
        ${node.last_commit_time ? html`<div><dt>${t('repoDetails.updated')}</dt><dd class="tabular"><span class="nowrap"><time datetime="${node.last_commit_time}">${formatDate(node.last_commit_time)}</time>${updatedAge ? html` <span class="dim small">(${updatedAge})</span>` : ''}</span></dd></div>` : ''}
      </dl>
      <section class="details-related">
        <div class="related-head">
          <h3>${t('repoDetails.relatedRepos')}</h3>
          ${rivals.length ? html`<a class="btn btn-outline btn-sm" href="${compareHref([node.id, ...rivals])}" title="${t('compare.with_similar', { count: rivals.length })}">${icon('columns')}${t('compare.action')}</a>` : ''}
        </div>
        <div class="toggle-group">
          ${toggle('similar', t('repoDetails.similar'))}
          ${toggle('discover', t('repoDetails.discover'))}
          ${toggle('sameTags', t('repoDetails.sameTags'))}
          ${toggle('sameLang', t('repoDetails.sameLang'))}
        </div>
        <div class="related-panel">
          ${current.length ? html`<div class="related-list">${current.map((entry) => relatedItem(entry, Boolean(state.pathAction)))}</div>` : html`<p class="muted small related-empty">${t(emptyKey)}</p>`}
          ${state.relatedTab === 'sameLang' && !state.graphLink && sameLanguage > current.length + 1
            ? html`<a class="link-btn related-all" href="${href('/data', { language: node.language! })}">${t('repoDetails.all_in_language', { count: sameLanguage, language: node.language! })}</a>`
            : ''}
        </div>
      </section>
    </div>
  </div>`;
};

export const renderHoverCard = (node: GraphNode): Raw => {
  const cluster = store.data?.clusters.find((c) => c.id === node.cluster_id);
  return html`<div class="hover-card">
    <div class="hover-card-head">
      ${repoAvatar(node, 'sm')}
      <strong class="truncate">${node.full_name}</strong>
      <span class="stars muted small tabular nowrap">${icon('star')}${node.stargazers_count.toLocaleString()}</span>
    </div>
    ${node.description || node.ai_summary ? html`<p class="muted small clamp-3">${formatInlineCode(node.description || node.ai_summary || '')}</p>` : ''}
    ${node.language || cluster || node.archived
      ? html`<div class="hover-card-meta dim small">
          ${cluster ? html`<span class="hover-card-cluster"><span class="dot" style="--dot:${cluster.color}"></span><span class="truncate">${cluster.name}</span></span>` : ''}
          ${node.archived ? html`<span class="nowrap">${t('repoDetails.archived')}</span>` : ''}
          ${node.language ? html`<span class="nowrap">${node.language}</span>` : ''}
        </div>`
      : ''}
  </div>`;
};
