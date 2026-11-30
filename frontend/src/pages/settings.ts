import { html, onAction } from '../html';
import { getLang, setLang, t } from '../i18n';
import { applySiteGate, rememberSiteDraft, rememberSiteFile, renderSiteSection, restoreSiteFile, submitSiteForm } from './siteForm';
import { store } from '../store';
import { getTheme, setTheme, type ThemePreference } from '../theme';

const row = (title: string, desc: string, control: unknown) =>
  html`<div class="setting">
    <div class="setting-text"><span class="setting-title">${title}</span><span class="muted small">${desc}</span></div>
    <div class="setting-control">${control}</div>
  </div>`;

const toggleSwitch = (key: string, checked: boolean, label: string) =>
  html`<button role="switch" class="switch" data-act="switch" data-key="${key}" aria-checked="${checked}" aria-label="${label}"><span></span></button>`;

const segmented = (act: string, label: string, current: string, options: [string, string][]) =>
  html`<div class="toggle-group" role="group" aria-label="${label}">${options.map(
    ([value, text]) => html`<button class="toggle-item" data-act="${act}" data-value="${value}" aria-pressed="${current === value}">${text}</button>`,
  )}</div>`;

/** Survives the settings remount that a language change triggers. */
let restoreSettingsFocus: { act: string; value: string } | null = null;

export const mountSettings = (root: HTMLElement): (() => void) => {
  const render = () => {
    const { settings, data } = store;
    root.innerHTML = html`<div class="settings">
      <section class="settings-section">
      <h2>${t('settings.appearance')}</h2>
      <div class="setting-list">
        ${row(t('settings.theme'), t('settings.theme_desc'), segmented('theme', t('settings.theme'), getTheme(), [
          ['light', t('settings.theme_light')],
          ['dark', t('settings.theme_dark')],
          ['system', t('settings.theme_system')],
        ]))}
        ${row(t('settings.language'), t('settings.language_desc'), segmented('lang', t('settings.language'), getLang(), [
          ['en', 'English'],
          ['zh', '中文'],
        ]))}
        ${row(t('settings.hq_rendering'), t('settings.hq_rendering_desc'), toggleSwitch('hqRendering', settings.hqRendering, t('settings.hq_rendering')))}
        ${row(t('settings.show_trajectories'), t('settings.show_trajectories_desc'), toggleSwitch('showTrajectories', settings.showTrajectories, t('settings.show_trajectories')))}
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
      </dl>
      ${data && data.total_repos > data.nodes.length ? html`<p class="muted small settings-note">${t('settings.missing_repos', { count: data.total_repos - data.nodes.length })}</p>` : ''}
      </div>
      </section>

      <section class="settings-section">
      <h2>${t('settings.sync')}</h2>
      <div class="sync-help">
        <p class="muted">${t('settings.sync_desc')}</p>
        <pre class="code">pnpm sync</pre>
        <p class="muted small">${t('settings.sync_flags')}</p>
      </div>
      </section>
    </div>`.value;
    restoreSiteFile(root);
    const pending = restoreSettingsFocus;
    restoreSettingsFocus = null;
    if (!pending) return;
    [...root.querySelectorAll<HTMLElement>('[data-act]')].find(
      (button) => button.dataset.act === pending.act && button.dataset.value === pending.value,
    )?.focus({ preventScroll: true });
  };

  render();
  const unsubscribe = store.subscribe(['data'], render);
  const offClick = onAction(root, 'click', {
    theme: (button, event) => {
      const { clientX: x, clientY: y } = event as MouseEvent;
      restoreSettingsFocus = { act: 'theme', value: button.dataset.value ?? '' };
      setTheme(button.dataset.value as ThemePreference, x || y ? { x, y } : undefined);
      render();
    },
    lang: (button) => {
      restoreSettingsFocus = { act: 'lang', value: button.dataset.value ?? '' };
      setLang(button.dataset.value as 'en' | 'zh');
    },
    switch: (button) => {
      const key = button.dataset.key as 'hqRendering' | 'showTrajectories';
      store.updateSettings({ [key]: !store.settings[key] });
      button.setAttribute('aria-checked', String(store.settings[key]));
    },
    'show-token': (button) => {
      const input = root.querySelector<HTMLInputElement>('#site-token');
      if (!input) return;
      const show = input.type === 'password';
      input.type = show ? 'text' : 'password';
      button.setAttribute('aria-pressed', String(show));
      button.textContent = t(show ? 'settings.site_hide_token' : 'settings.site_show_token');
    },
  });
  const onSubmit = (event: Event) => {
    const form = event.target;
    if (!(form instanceof HTMLFormElement) || form.id !== 'site-form' || !root.contains(form)) return;
    event.preventDefault();
    void submitSiteForm(form);
  };
  const onInput = (event: Event) => {
    const form = root.querySelector<HTMLFormElement>('#site-form');
    if (!form || !form.contains(event.target as Node)) return;
    if (event.target instanceof HTMLInputElement && event.target.type === 'file') rememberSiteFile(event.target.files?.[0] ?? null);
    const token = root.querySelector<HTMLInputElement>('#site-token')?.value ?? '';
    rememberSiteDraft(form, token);
    applySiteGate(form);
    if (event.target instanceof HTMLElement) event.target.removeAttribute('aria-invalid');
  };
  root.addEventListener('submit', onSubmit);
  root.addEventListener('input', onInput);
  const onKey = (event: KeyboardEvent) => {
    if ((event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') || event.altKey || event.metaKey || event.ctrlKey) return;
    const active = document.activeElement;
    if (!(active instanceof HTMLElement) || !root.contains(active)) return;
    if (active.dataset.act !== 'theme' && active.dataset.act !== 'lang') return;
    const items = [...(active.parentElement?.querySelectorAll<HTMLElement>('.toggle-item') ?? [])];
    const index = items.indexOf(active);
    if (index < 0 || items.length < 2) return;
    event.preventDefault();
    const step = event.key === 'ArrowRight' ? 1 : items.length - 1;
    items[(index + step) % items.length]?.click();
  };
  root.addEventListener('keydown', onKey);
  return () => {
    unsubscribe();
    offClick();
    root.removeEventListener('keydown', onKey);
    root.removeEventListener('submit', onSubmit);
    root.removeEventListener('input', onInput);
  };
};
