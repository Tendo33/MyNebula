import { html, onAction } from '../html';
import { getLang, setLang, t } from '../i18n';
import { icon } from '../icons';
import { buildLanguageFacets } from '../search';
import { site } from '../site';
import { store } from '../store';
import { getTheme, setTheme, type ThemePreference } from '../theme';
import { UNCATEGORIZED_LIST_ID } from '../types';
import { copyWithFeedback, downloadFile, reposToCsv, reposToMarkdown, reposToObsidianCanvas } from './common';
import { applySiteGate, rememberSiteDraft, rememberSiteFile, renderSiteSection, restoreSiteFile, submitSiteForm, syncSitePreview } from './siteForm';

const SYNC_PRESETS = [
  ['sync', 'settings.sync_preset_sync', 'pnpm sync'],
  ['llm', 'settings.sync_preset_llm', 'pnpm sync -- --llm-names'],
  ['dry', 'settings.sync_preset_dry', 'pnpm sync -- --dry-run'],
  ['stats', 'settings.sync_preset_stats', 'pnpm stats'],
] as const;

const row = (title: string, desc: string, control: unknown) =>
  html`<div class="setting"><div class="setting-text"><span class="setting-title">${title}</span><span class="muted small">${desc}</span></div><div class="setting-control">${control}</div></div>`;

const toggleSwitch = (key: string, checked: boolean, label: string) =>
  html`<button role="switch" class="switch" data-act="switch" data-key="${key}" aria-checked="${checked}" aria-label="${label}"><span></span></button>`;

const segmented = (act: string, label: string, current: string, options: [string, string][]) =>
  html`<div class="toggle-group" role="group" aria-label="${label}">${options.map(([v, text]) => html`<button class="toggle-item" data-act="${act}" data-value="${v}" aria-pressed="${current === v}">${text}</button>`)}</div>`;

let restoreSettingsFocus: { act: string; value: string } | null = null;

export const mountSettings = (root: HTMLElement): (() => void) => {
  let syncPreset: string = SYNC_PRESETS[0][0];

  const render = () => {
    const { settings, data } = store;
    const summarized = data ? data.nodes.filter((n) => Boolean(n.ai_summary?.trim())).length : 0;
    const userLists = data ? data.star_lists.filter((l) => l.id !== UNCATEGORIZED_LIST_ID).length : 0;
    const sortedClusters = data ? [...data.clusters].sort((a, b) => b.repo_count - a.repo_count) : [];
    const totalClustered = sortedClusters.reduce((s, c) => s + c.repo_count, 0) || 1;
    const topLangs = data ? buildLanguageFacets(data.nodes, 8) : [];
    const activePreset = SYNC_PRESETS.find(([id]) => id === syncPreset) ?? SYNC_PRESETS[0];

    root.innerHTML = html`<div class="settings"><div class="settings-inner">
      <section class="settings-section">
        <h2>${t('settings.appearance')}</h2>
        <div class="setting-list">
          ${row(t('settings.theme'), t('settings.theme_desc'), segmented('theme', t('settings.theme'), getTheme(), [['light', t('settings.theme_light')], ['dark', t('settings.theme_dark')], ['system', t('settings.theme_system')]]))}
          ${row(t('settings.language'), t('settings.language_desc'), segmented('lang', t('settings.language'), getLang(), [['en', 'English'], ['zh', '中文']]))}
          ${row(t('settings.hq_rendering'), t('settings.hq_rendering_desc'), toggleSwitch('hqRendering', settings.hqRendering, t('settings.hq_rendering')))}
          ${row(t('settings.show_trajectories'), t('settings.show_trajectories_desc'), toggleSwitch('showTrajectories', settings.showTrajectories, t('settings.show_trajectories')))}
          ${row(t('settings.show_cluster_labels'), t('settings.show_cluster_labels_desc'), toggleSwitch('showClusterLabels', settings.showClusterLabels, t('settings.show_cluster_labels')))}
        </div>
      </section>

      ${renderSiteSection()}

      <section class="settings-section">
        <h2>${t('settings.data')}</h2>
        <div>
          <dl class="setting-list facts-list">
            <div><dt>${t('settings.generated_at')}</dt><dd>${data ? new Date(data.generated_at).toLocaleString(getLang(), { dateStyle: 'medium', timeStyle: 'short' }) : '—'}</dd></div>
            <div><dt>${t('settings.repos')}</dt><dd class="tabular">${data ? `${data.nodes.length.toLocaleString()} / ${data.total_repos.toLocaleString()}` : '—'}</dd></div>
            <div><dt>${t('settings.groups_links')}</dt><dd class="tabular">${data ? `${data.clusters.length} · ${data.edges.length.toLocaleString()}` : '—'}</dd></div>
            ${data && userLists > 0 ? html`<div><dt>${t('settings.star_lists')}</dt><dd class="tabular">${userLists}</dd></div>` : ''}
            ${data ? html`<div><dt>${t('settings.summaries_coverage')}</dt><dd class="tabular">${summarized.toLocaleString()} / ${data.nodes.length.toLocaleString()}</dd></div>` : ''}
          </dl>
          ${sortedClusters.length
            ? html`<div class="cluster-dist">
                <div class="cluster-dist-head"><span class="muted small">${t('settings.cluster_distribution')}</span></div>
                <div class="cluster-bar" role="img" aria-label="${t('settings.cluster_distribution')}">${sortedClusters.map((c) => html`<span class="cluster-bar-seg" style="width:${((c.repo_count / totalClustered) * 100).toFixed(2)}%;background:${c.color}" title="${c.name} (${c.repo_count})"></span>`)}</div>
                <div class="cluster-dist-legend">${sortedClusters.map((c) => html`<a class="cluster-legend-item small muted" href="#/?cluster=${c.id}" title="${c.name}"><span class="dot" style="--dot:${c.color}"></span><span class="truncate">${c.name}</span><span class="dim tabular">${c.repo_count}</span></a>`)}</div>
              </div>`
            : ''}
          ${topLangs.length
            ? html`<div class="lang-dist"><span class="muted small">${t('settings.language_distribution')}</span><div class="chips">${topLangs.map(([lang, count]) => html`<a class="chip" href="#/data?language=${encodeURIComponent(lang)}">${icon('code')}${lang}<span class="chip-count tabular">${count}</span></a>`)}</div></div>`
            : ''}
          ${data
            ? html`<div class="setting data-export-row"><div class="setting-text"><span class="setting-title">${t('settings.export_data')}</span><span class="muted small">${t('settings.export_data_desc')}</span></div><div class="setting-control data-export-actions"><button type="button" class="btn btn-outline btn-sm" data-act="export-csv">${icon('download')}${t('common.export_csv')}</button><button type="button" class="btn btn-outline btn-sm" data-act="export-md">${icon('fileText')}${t('common.export_md')}</button><button type="button" class="btn btn-outline btn-sm" data-act="export-canvas" title="${t('common.export_canvas')}">${icon('network')}${t('common.export_canvas_short')}</button><button type="button" class="btn btn-outline btn-sm" data-act="export-json">${icon('download')}${t('common.export_json')}</button></div></div>`
            : ''}
          ${data && data.total_repos > data.nodes.length ? html`<p class="muted small settings-note">${t('settings.missing_repos', { count: data.total_repos - data.nodes.length })}</p>` : ''}
        </div>
      </section>

      <section class="settings-section">
        <h2>${t('settings.sync')}</h2>
        <div class="sync-help">
          <p class="muted">${t('settings.sync_desc')}</p>
          <div class="sync-presets chips">${SYNC_PRESETS.map(([id, label]) => html`<button type="button" class="chip" data-act="sync-preset" data-id="${id}" aria-pressed="${id === activePreset[0]}">${t(label)}</button>`)}</div>
          <div class="code-row">
            <pre class="code" data-sync-cmd>${activePreset[2]}</pre>
            <button type="button" class="btn btn-ghost btn-icon btn-sm code-copy" data-act="copy-sync" title="${t('common.copy')}" aria-label="${t('common.copy')}">${icon('copy')}</button>
          </div>
          <p class="muted small">${t('settings.sync_flags')}</p>
          ${/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(site.repository.trim())
            ? html`<a class="btn btn-outline btn-sm sync-actions-link" href="https://github.com/${site.repository.trim()}/actions/workflows/pages.yml" target="_blank" rel="noopener noreferrer">${t('settings.open_actions')} ${icon('external')}</a>`
            : ''}
        </div>
      </section>
    </div></div>`.value;

    restoreSiteFile(root);
    const pending = restoreSettingsFocus;
    restoreSettingsFocus = null;
    if (pending) root.querySelector<HTMLElement>(`[data-act="${CSS.escape(pending.act)}"][data-value="${CSS.escape(pending.value)}"]`)?.focus({ preventScroll: true });
  };

  render();
  const unsubscribe = store.subscribe(['data'], render);
  const offClick = onAction(root, 'click', {
    theme: (btn, ev) => {
      const { clientX: x, clientY: y } = ev as MouseEvent;
      setTheme(btn.dataset.value as ThemePreference, x || y ? { x, y } : undefined);
      root.querySelectorAll('[data-act="theme"]').forEach((el) => el.setAttribute('aria-pressed', String(el === btn)));
    },
    lang: (btn) => {
      restoreSettingsFocus = { act: 'lang', value: btn.dataset.value ?? '' };
      setLang(btn.dataset.value as 'en' | 'zh');
    },
    switch: (btn) => {
      const key = btn.dataset.key as 'hqRendering' | 'showTrajectories' | 'showClusterLabels';
      store.updateSettings({ [key]: !store.settings[key] });
      btn.setAttribute('aria-checked', String(store.settings[key]));
    },
    'sync-preset': (btn) => {
      const preset = SYNC_PRESETS.find(([id]) => id === btn.dataset.id);
      if (!preset) return;
      syncPreset = preset[0];
      const pre = root.querySelector<HTMLElement>('[data-sync-cmd]');
      if (pre) pre.textContent = preset[2];
      root.querySelectorAll('[data-act="sync-preset"]').forEach((el) => el.setAttribute('aria-pressed', String(el === btn)));
    },
    'copy-sync': (btn) => void copyWithFeedback(root.querySelector<HTMLElement>('[data-sync-cmd]')?.textContent?.trim() || 'pnpm sync', btn),
    'export-csv': () => store.data && downloadFile(`mynebula-stars-${new Date().toISOString().slice(0, 10)}.csv`, reposToCsv(store.data.nodes, store.data.clusters), 'text/csv;charset=utf-8'),
    'export-md': () => store.data && downloadFile(`mynebula-stars-${new Date().toISOString().slice(0, 10)}.md`, reposToMarkdown(store.data.nodes, store.data.clusters, site.name), 'text/markdown;charset=utf-8'),
    'export-canvas': () => store.data && downloadFile(`mynebula-stars-${new Date().toISOString().slice(0, 10)}.canvas`, reposToObsidianCanvas(store.data.nodes, store.data.edges, store.data.clusters), 'application/json;charset=utf-8'),
    'export-json': () => store.data && downloadFile(`mynebula-graph-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(store.data, null, 2), 'application/json;charset=utf-8'),
    'show-token': (btn) => {
      const input = root.querySelector<HTMLInputElement>('#site-token');
      if (!input) return;
      const show = input.type === 'password';
      input.type = show ? 'text' : 'password';
      btn.setAttribute('aria-pressed', String(show));
      btn.textContent = t(show ? 'settings.site_hide_token' : 'settings.site_show_token');
    },
  });

  const onSubmit = (e: Event) => {
    const form = e.target;
    if (form instanceof HTMLFormElement && form.id === 'site-form' && root.contains(form)) {
      e.preventDefault();
      void submitSiteForm(form);
    }
  };
  const onInput = (e: Event) => {
    const form = root.querySelector<HTMLFormElement>('#site-form');
    if (!form || !form.contains(e.target as Node)) return;
    if (e.target instanceof HTMLInputElement && e.target.type === 'file') rememberSiteFile(e.target.files?.[0] ?? null);
    rememberSiteDraft(form, root.querySelector<HTMLInputElement>('#site-token')?.value ?? '');
    applySiteGate(form);
    syncSitePreview(form);
    if (e.target instanceof HTMLElement) e.target.removeAttribute('aria-invalid');
  };
  const onKey = (e: KeyboardEvent) => {
    if ((e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') || e.altKey || e.metaKey || e.ctrlKey) return;
    const active = document.activeElement;
    if (!(active instanceof HTMLElement) || !root.contains(active) || (active.dataset.act !== 'theme' && active.dataset.act !== 'lang')) return;
    const items = [...(active.parentElement?.querySelectorAll<HTMLElement>('.toggle-item') ?? [])];
    const idx = items.indexOf(active);
    if (idx < 0 || items.length < 2) return;
    e.preventDefault();
    items[(idx + (e.key === 'ArrowRight' ? 1 : items.length - 1)) % items.length]?.click();
  };

  root.addEventListener('submit', onSubmit);
  root.addEventListener('input', onInput);
  root.addEventListener('change', onInput);
  root.addEventListener('keydown', onKey);
  return () => {
    unsubscribe();
    offClick();
    root.removeEventListener('submit', onSubmit);
    root.removeEventListener('input', onInput);
    root.removeEventListener('change', onInput);
    root.removeEventListener('keydown', onKey);
  };
};
