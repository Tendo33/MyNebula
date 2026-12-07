import { html, type Raw } from '../html';
import { t } from '../i18n';
import { icon } from '../icons';
import { siteAsset, siteFile, siteOverrides } from '../site';
import {
  draftAfterPublish,
  draftFromSite,
  loadWriteToken,
  publishSiteIdentity,
  saveWriteToken,
  validateSiteDraft,
  type PublishResult,
  type SiteDraft,
  type SiteField,
  type SiteIssue,
} from '../siteAdmin';
import type { SiteConfig } from '../types';

let draftOverride: SiteDraft | null = null;
let chosenFile: File | null = null;
let chosenFileUrl: string | null = null;
let status: { kind: 'idle' | 'saving' | 'saved' | 'error'; issue?: SiteIssue; http?: number } = { kind: 'idle' };

const LOCK_VAR = {
  repository: 'SITE_REPOSITORY',
  name: 'SITE_NAME',
  tagline: 'SITE_TAGLINE',
  description: 'SITE_DESCRIPTION',
  icon: 'SITE_ICON',
  themeColor: 'SITE_THEME_COLOR',
  defaultLanguage: 'SITE_DEFAULT_LANGUAGE',
  url: 'SITE_URL',
} as const satisfies Partial<Record<keyof SiteConfig, string>>;

const FIELD_ID: Record<SiteField, string> = {
  repository: 'site-repository',
  name: 'site-name',
  icon: 'site-icon',
  themeColor: 'site-color',
  url: 'site-url',
  token: 'site-token',
  iconFile: 'site-icon-file',
};

const locked = (k: keyof typeof LOCK_VAR) => siteOverrides.includes(k);
const gate = (k: keyof typeof LOCK_VAR, open: boolean) => (locked(k) ? html`disabled data-site-fixed` : open ? html`data-site-gate` : html`disabled data-site-gate`);
const hintFor = (k: keyof typeof LOCK_VAR, hint: string) => (locked(k) ? `${hint} ${t('settings.site_locked', { variable: LOCK_VAR[k] })}` : hint);
const statusMessage = () =>
  status.kind === 'saving'
    ? t('settings.site_saving')
    : status.kind === 'saved'
      ? t(siteOverrides.length ? 'settings.site_saved_overrides' : 'settings.site_saved')
      : status.kind === 'error' && status.issue
        ? status.issue === 'github'
          ? t('settings.site_err_github', { status: status.http ?? 0 })
          : t(`settings.site_err_${status.issue}`)
        : '';

const field = (id: string, label: string, hint: string, control: Raw) =>
  html`<div class="site-field"><label for="${id}">${label}</label>${control}<span class="muted small" id="${id}-hint">${hint}</span></div>`;

export const renderSiteSection = (): Raw => {
  const draft = draftOverride ?? draftFromSite(siteFile);
  const token = loadWriteToken();
  const open = token.trim().length > 0;
  const radio = (val: SiteDraft['defaultLanguage'], label: string) =>
    html`<label class="site-choice"><input type="radio" name="defaultLanguage" value="${val}" ${draft.defaultLanguage === val ? html`checked` : ''} /><span>${label}</span></label>`;

  return html`<section class="settings-section">
    <h2 id="site-heading">${t('settings.site')}</h2>
    <div>
      <p class="muted small" id="site-intro">${t('settings.site_desc')}</p>
      <form class="site-form" id="site-form" method="post" action="#/settings" aria-labelledby="site-heading">
        <div class="site-field">
          <label for="site-token">${t('settings.site_token')}</label>
          <div class="site-token">
            <input id="site-token" type="password" value="${token}" autocapitalize="none" autocorrect="off" spellcheck="false" autocomplete="off" enterkeyhint="done" aria-describedby="site-token-hint" />
            <button class="btn btn-outline" type="button" data-act="show-token" aria-pressed="false" aria-controls="site-token">${t('settings.site_show_token')}</button>
          </div>
          <span class="muted small" id="site-token-hint">${t('settings.site_token_hint')}</span>
        </div>
        <details class="site-fields-disclosure" ${open ? html`open` : ''}>
          <summary class="site-fields-summary"><span class="chev">${icon('chevronDown')}</span><span data-site-summary>${t(open ? 'settings.site_fields_open' : 'settings.site_fields_locked')}</span></summary>
          <div class="site-fields-body">
            <div class="site-preview" aria-label="${t('settings.site_preview')}">
              <span class="dim small">${t('settings.site_preview')}</span>
              <div class="site-preview-bar">
                <img class="wordmark-mark" data-preview-icon src="${chosenFileUrl ?? siteAsset(draft.icon || 'logo.png')}" alt="" width="20" height="20" />
                <span class="strong truncate" data-preview-name>${draft.name || 'MyNebula'}</span>
                <span class="dim small truncate" data-preview-tagline>${draft.tagline}</span>
              </div>
            </div>
            ${field('site-repository', t('settings.site_repository'), hintFor('repository', t('settings.site_repository_hint')), html`<input id="site-repository" name="repository" value="${draft.repository}" required autocapitalize="none" autocorrect="off" spellcheck="false" autocomplete="off" aria-describedby="site-repository-hint" ${gate('repository', open)} />`)}
            ${field('site-name', t('settings.site_name'), hintFor('name', t('settings.site_name_hint')), html`<input id="site-name" name="name" value="${draft.name}" required maxlength="80" autocomplete="off" aria-describedby="site-name-hint" ${gate('name', open)} />`)}
            ${field('site-tagline', t('settings.site_tagline'), hintFor('tagline', t('settings.site_tagline_hint')), html`<input id="site-tagline" name="tagline" value="${draft.tagline}" maxlength="160" aria-describedby="site-tagline-hint" ${gate('tagline', open)} />`)}
            ${field('site-description', t('settings.site_description'), hintFor('description', t('settings.site_description_hint')), html`<textarea id="site-description" name="description" rows="3" maxlength="500" aria-describedby="site-description-hint" ${gate('description', open)}>${draft.description}</textarea>`)}
            ${field('site-icon', t('settings.site_icon'), hintFor('icon', t('settings.site_icon_hint')), html`<input id="site-icon" name="icon" value="${draft.icon}" autocapitalize="none" autocorrect="off" spellcheck="false" autocomplete="off" aria-describedby="site-icon-hint" ${gate('icon', open)} />`)}
            ${field('site-icon-file', t('settings.site_icon_file'), hintFor('icon', t('settings.site_icon_file_hint')), html`<input id="site-icon-file" name="iconFile" type="file" accept="image/png,image/jpeg,image/webp,.ico" aria-describedby="site-icon-file-hint" ${gate('icon', open)} />`)}
            ${field('site-color', t('settings.site_color'), hintFor('themeColor', t('settings.site_color_hint')), html`<div class="site-color-row"><span class="site-color-swatch" data-color-swatch style="background:${/^#[0-9a-fA-F]{6}$/.test(draft.themeColor) ? draft.themeColor : 'transparent'}"></span><input id="site-color" name="themeColor" value="${draft.themeColor}" autocapitalize="none" spellcheck="false" autocomplete="off" aria-describedby="site-color-hint" ${gate('themeColor', open)} /></div>`)}
            <fieldset class="site-field" ${gate('defaultLanguage', open)}>
              <legend>${t('settings.site_language')}</legend>
              <div class="site-choices">${radio('auto', t('settings.site_language_auto'))}${radio('en', 'English')}${radio('zh', '中文')}</div>
              ${locked('defaultLanguage') ? html`<span class="muted small">${t('settings.site_locked', { variable: LOCK_VAR.defaultLanguage })}</span>` : ''}
            </fieldset>
            ${field('site-url', t('settings.site_url'), hintFor('url', t('settings.site_url_hint')), html`<input id="site-url" name="url" type="url" value="${draft.url}" inputmode="url" autocapitalize="none" autocorrect="off" spellcheck="false" autocomplete="url" aria-describedby="site-url-hint" ${gate('url', open)} />`)}
          </div>
        </details>
        <p class="site-status" id="site-status" data-kind="${status.kind}" role="status" aria-live="polite">${statusMessage()}</p>
        <button class="btn btn-primary site-submit" type="submit" data-site-gate ${open && status.kind !== 'saving' ? '' : html`disabled`}>${status.kind === 'saving' ? t('settings.site_saving') : t('settings.site_save')}</button>
      </form>
    </div>
  </section>`;
};

const readDraft = (form: HTMLFormElement): SiteDraft => {
  const val = (name: string) => (form.elements.namedItem(name) as HTMLInputElement | null)?.value ?? '';
  const lang = val('defaultLanguage');
  return { repository: val('repository'), name: val('name'), tagline: val('tagline'), description: val('description'), icon: val('icon'), themeColor: val('themeColor'), defaultLanguage: lang === 'en' || lang === 'zh' ? lang : 'auto', url: val('url') };
};

const shake = (el: HTMLElement | null) => {
  if (!el) return;
  el.classList.remove('is-shaking');
  void el.offsetWidth;
  el.classList.add('is-shaking');
  el.addEventListener('animationend', () => el.classList.remove('is-shaking'), { once: true });
};

const markInvalid = (form: HTMLFormElement, fieldName: SiteField | undefined): void => {
  form.querySelectorAll<HTMLElement>('[aria-invalid]').forEach((el) => el.removeAttribute('aria-invalid'));
  if (!fieldName) return;
  const disclosure = form.querySelector<HTMLDetailsElement>('.site-fields-disclosure');
  if (disclosure && fieldName !== 'token') disclosure.open = true;
  const input = form.querySelector<HTMLElement>(`#${FIELD_ID[fieldName]}`);
  input?.setAttribute('aria-invalid', 'true');
  shake(input);
  if (input && !input.hasAttribute('disabled')) input.focus();
};

export const applySiteGate = (form: HTMLFormElement): void => {
  const open = (form.querySelector<HTMLInputElement>('#site-token')?.value ?? '').trim().length > 0;
  const disclosure = form.querySelector<HTMLDetailsElement>('.site-fields-disclosure');
  const summary = form.querySelector<HTMLElement>('[data-site-summary]');
  if (summary) summary.textContent = t(open ? 'settings.site_fields_open' : 'settings.site_fields_locked');
  if (disclosure && open) disclosure.open = true;
  form.querySelectorAll<HTMLElement>('[data-site-gate]').forEach((node) => {
    node.toggleAttribute('disabled', (node instanceof HTMLButtonElement && status.kind === 'saving') || !open);
  });
};

const syncSiteForm = (invalid?: SiteField): void => {
  const form = document.querySelector<HTMLFormElement>('#site-form');
  if (!form) return;
  const submit = form.querySelector<HTMLButtonElement>('[type="submit"]');
  if (submit) submit.textContent = status.kind === 'saving' ? t('settings.site_saving') : t('settings.site_save');
  applySiteGate(form);
  const statusNode = form.querySelector<HTMLElement>('#site-status');
  if (statusNode) {
    statusNode.dataset.kind = status.kind;
    statusNode.textContent = statusMessage();
    if (status.kind === 'error') shake(statusNode);
  }
  markInvalid(form, status.kind === 'error' ? invalid : undefined);
};

export const restoreSiteFile = (root: ParentNode): void => {
  if (!chosenFile) return;
  const input = root.querySelector<HTMLInputElement>('#site-icon-file');
  if (!input || input.files?.[0] === chosenFile) return;
  const transfer = new DataTransfer();
  transfer.items.add(chosenFile);
  input.files = transfer.files;
};

export const rememberSiteFile = (file: File | null): void => {
  chosenFile = file;
  if (chosenFileUrl) URL.revokeObjectURL(chosenFileUrl);
  chosenFileUrl = file ? URL.createObjectURL(file) : null;
};

export const submitSiteForm = async (form: HTMLFormElement): Promise<void> => {
  const submitted = readDraft(form);
  draftOverride = submitted;
  const token = form.querySelector<HTMLInputElement>('#site-token')?.value ?? '';
  saveWriteToken(token);
  const file = (form.elements.namedItem('iconFile') as HTMLInputElement | null)?.files?.[0] ?? chosenFile;
  chosenFile = file;
  const invalid = validateSiteDraft(submitted, file, token);
  if (invalid) {
    status = { kind: 'error', issue: invalid.issue };
    return syncSiteForm(invalid.field);
  }
  status = { kind: 'saving' };
  syncSiteForm();
  const result: PublishResult = await publishSiteIdentity(submitted, token, file).catch((): PublishResult => ({ ok: false, issue: 'github', status: 0 }));
  if (!result.ok) {
    status = { kind: 'error', issue: result.issue, http: result.status };
    return syncSiteForm(result.field);
  }
  const currentForm = document.querySelector<HTMLFormElement>('#site-form');
  const next = draftAfterPublish(submitted, currentForm ? readDraft(currentForm) : (draftOverride ?? submitted), result.icon);
  draftOverride = next;
  if (chosenFile === file) chosenFile = null;
  if (currentForm) {
    const iconInput = currentForm.querySelector<HTMLInputElement>('#site-icon');
    if (iconInput && iconInput.value === submitted.icon) iconInput.value = next.icon;
    if (!chosenFile) {
      const liveFile = currentForm.querySelector<HTMLInputElement>('#site-icon-file');
      if (liveFile) liveFile.value = '';
    }
  }
  status = { kind: 'saved' };
  syncSiteForm();
};

export const syncSitePreview = (form: HTMLFormElement): void => {
  const color = (form.querySelector<HTMLInputElement>('#site-color')?.value ?? '').trim();
  const swatch = form.querySelector<HTMLElement>('[data-color-swatch]');
  if (swatch) swatch.style.background = /^#[0-9a-fA-F]{6}$/.test(color) ? color : 'transparent';
  const nameEl = form.querySelector<HTMLElement>('[data-preview-name]');
  const tagEl = form.querySelector<HTMLElement>('[data-preview-tagline]');
  const iconEl = form.querySelector<HTMLImageElement>('[data-preview-icon]');
  if (nameEl) nameEl.textContent = (form.querySelector<HTMLInputElement>('#site-name')?.value ?? '').trim() || 'MyNebula';
  if (tagEl) tagEl.textContent = (form.querySelector<HTMLInputElement>('#site-tagline')?.value ?? '').trim();
  if (iconEl) iconEl.src = chosenFileUrl ?? siteAsset((form.querySelector<HTMLInputElement>('#site-icon')?.value ?? '').trim() || 'logo.png');
};

export const rememberSiteDraft = (form: HTMLFormElement, token: string): void => {
  draftOverride = readDraft(form);
  saveWriteToken(token);
};
