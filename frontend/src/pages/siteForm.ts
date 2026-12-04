import { html, type Raw } from '../html';
import { t } from '../i18n';
import { siteFile, siteOverrides } from '../site';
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

const fieldId: Record<SiteField, string> = {
  repository: 'site-repository',
  name: 'site-name',
  icon: 'site-icon',
  themeColor: 'site-color',
  url: 'site-url',
  token: 'site-token',
  iconFile: 'site-icon-file',
};

const locked = (key: keyof typeof LOCK_VAR): boolean => siteOverrides.includes(key);

/** A `SITE_*` variable keeps the control closed. Otherwise it stays closed until a write key is entered. */
const gate = (key: keyof typeof LOCK_VAR, open: boolean) =>
  locked(key) ? html`disabled data-site-fixed` : open ? html`data-site-gate` : html`disabled data-site-gate`;

const hintFor = (key: keyof typeof LOCK_VAR, hint: string): string =>
  locked(key) ? `${hint} ${t('settings.site_locked', { variable: LOCK_VAR[key] })}` : hint;

const issueText = (issue: SiteIssue, http?: number): string => {
  if (issue === 'github') return t('settings.site_err_github', { status: http ?? 0 });
  return t(`settings.site_err_${issue}`);
};

const statusMessage = (): string => {
  if (status.kind === 'saving') return t('settings.site_saving');
  if (status.kind === 'saved') return siteOverrides.length ? t('settings.site_saved_overrides') : t('settings.site_saved');
  if (status.kind === 'error' && status.issue) return issueText(status.issue, status.http);
  return '';
};

const radio = (draft: SiteDraft, value: SiteDraft['defaultLanguage'], label: string) => html`<label class="site-choice">
  <input type="radio" name="defaultLanguage" value="${value}" ${draft.defaultLanguage === value ? html`checked` : ''} />
  <span>${label}</span>
</label>`;

const field = (id: string, label: string, hint: string, control: Raw) => html`<div class="site-field">
  <label for="${id}">${label}</label>
  ${control}
  <span class="muted small" id="${id}-hint">${hint}</span>
</div>`;

export const renderSiteSection = (): Raw => {
  const draft = draftOverride ?? draftFromSite(siteFile);
  const token = loadWriteToken();
  const open = token.trim().length > 0;
  const message = statusMessage();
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
          <summary class="site-fields-summary" data-site-summary>${t(open ? 'settings.site_fields_open' : 'settings.site_fields_locked')}</summary>
          <div class="site-fields-body">
        ${field(
          'site-repository',
          t('settings.site_repository'),
          hintFor('repository', t('settings.site_repository_hint')),
          html`<input id="site-repository" name="repository" value="${draft.repository}" required autocapitalize="none" autocorrect="off" spellcheck="false" autocomplete="off" aria-describedby="site-repository-hint" ${gate('repository', open)} />`,
        )}
        ${field(
          'site-name',
          t('settings.site_name'),
          hintFor('name', t('settings.site_name_hint')),
          html`<input id="site-name" name="name" value="${draft.name}" required maxlength="80" autocomplete="off" aria-describedby="site-name-hint" ${gate('name', open)} />`,
        )}
        ${field(
          'site-tagline',
          t('settings.site_tagline'),
          hintFor('tagline', t('settings.site_tagline_hint')),
          html`<input id="site-tagline" name="tagline" value="${draft.tagline}" maxlength="160" aria-describedby="site-tagline-hint" ${gate('tagline', open)} />`,
        )}
        ${field(
          'site-description',
          t('settings.site_description'),
          hintFor('description', t('settings.site_description_hint')),
          html`<textarea id="site-description" name="description" rows="3" maxlength="500" aria-describedby="site-description-hint" ${gate('description', open)}>${draft.description}</textarea>`,
        )}
        ${field(
          'site-icon',
          t('settings.site_icon'),
          hintFor('icon', t('settings.site_icon_hint')),
          html`<input id="site-icon" name="icon" value="${draft.icon}" autocapitalize="none" autocorrect="off" spellcheck="false" autocomplete="off" aria-describedby="site-icon-hint" ${gate('icon', open)} />`,
        )}
        ${field(
          'site-icon-file',
          t('settings.site_icon_file'),
          hintFor('icon', t('settings.site_icon_file_hint')),
          html`<input id="site-icon-file" name="iconFile" type="file" accept="image/png,image/jpeg,image/webp,.ico" aria-describedby="site-icon-file-hint" ${gate('icon', open)} />`,
        )}
        ${field(
          'site-color',
          t('settings.site_color'),
          hintFor('themeColor', t('settings.site_color_hint')),
          html`<input id="site-color" name="themeColor" value="${draft.themeColor}" autocapitalize="none" spellcheck="false" autocomplete="off" aria-describedby="site-color-hint" ${gate('themeColor', open)} />`,
        )}
        <fieldset class="site-field" ${gate('defaultLanguage', open)}>
          <legend>${t('settings.site_language')}</legend>
          <div class="site-choices">
            ${radio(draft, 'auto', t('settings.site_language_auto'))}
            ${radio(draft, 'en', 'English')}
            ${radio(draft, 'zh', '中文')}
          </div>
          ${locked('defaultLanguage') ? html`<span class="muted small">${t('settings.site_locked', { variable: LOCK_VAR.defaultLanguage })}</span>` : ''}
        </fieldset>
        ${field(
          'site-url',
          t('settings.site_url'),
          hintFor('url', t('settings.site_url_hint')),
          html`<input id="site-url" name="url" type="url" value="${draft.url}" inputmode="url" autocapitalize="none" autocorrect="off" spellcheck="false" autocomplete="url" aria-describedby="site-url-hint" ${gate('url', open)} />`,
        )}
          </div>
        </details>
        <p class="site-status" id="site-status" data-kind="${status.kind}" role="status" aria-live="polite">${message}</p>
        <button class="btn btn-primary" type="submit" data-site-gate ${open && status.kind !== 'saving' ? '' : html`disabled`}>${status.kind === 'saving' ? t('settings.site_saving') : t('settings.site_save')}</button>
      </form>
    </div>
  </section>`;
};

const readDraft = (form: HTMLFormElement): SiteDraft => {
  const value = (name: string) => (form.elements.namedItem(name) as HTMLInputElement | null)?.value ?? '';
  const language = value('defaultLanguage');
  return {
    repository: value('repository'),
    name: value('name'),
    tagline: value('tagline'),
    description: value('description'),
    icon: value('icon'),
    themeColor: value('themeColor'),
    defaultLanguage: language === 'en' || language === 'zh' ? language : 'auto',
    url: value('url'),
  };
};

const markInvalid = (root: ParentNode, field: SiteField | undefined): void => {
  const form = root instanceof Element && root.matches('#site-form') ? root : root.querySelector('#site-form');
  form?.querySelectorAll<HTMLElement>('[aria-invalid]').forEach((input) => input.removeAttribute('aria-invalid'));
  if (!field || !form) return;
  const disclosure = form.querySelector<HTMLDetailsElement>('.site-fields-disclosure');
  if (disclosure && field !== 'token') disclosure.open = true;
  const input = form.querySelector<HTMLElement>(`#${fieldId[field]}`);
  input?.setAttribute('aria-invalid', 'true');
  if (input instanceof HTMLElement && !input.hasAttribute('disabled')) input.focus();
};

const liveForm = (): HTMLFormElement | null => document.querySelector('#site-form');

/** Write the publish result onto the form that is on the page now, not nodes captured before the request. */
/** Identity fields and Save stay closed until the write key has something in it. */
export const applySiteGate = (form: HTMLFormElement): void => {
  const open = (form.querySelector<HTMLInputElement>('#site-token')?.value ?? '').trim().length > 0;
  const disclosure = form.querySelector<HTMLDetailsElement>('.site-fields-disclosure');
  const summary = form.querySelector<HTMLElement>('[data-site-summary]');
  if (summary) summary.textContent = t(open ? 'settings.site_fields_open' : 'settings.site_fields_locked');
  if (disclosure && open) disclosure.open = true;
  form.querySelectorAll<HTMLElement>('[data-site-gate]').forEach((node) => {
    const saving = node instanceof HTMLButtonElement && status.kind === 'saving';
    node.toggleAttribute('disabled', saving || !open);
  });
};

const syncSiteForm = (invalid?: SiteField): void => {
  const form = liveForm();
  if (!form) return;
  const submit = form.querySelector<HTMLButtonElement>('[type="submit"]');
  if (submit) submit.textContent = status.kind === 'saving' ? t('settings.site_saving') : t('settings.site_save');
  applySiteGate(form);
  const statusNode = form.querySelector<HTMLElement>('#site-status');
  if (statusNode) {
    statusNode.dataset.kind = status.kind;
    statusNode.textContent = statusMessage();
  }
  markInvalid(form, status.kind === 'error' ? invalid : undefined);
};

/** Put the chosen icon back after Settings replaces its DOM. */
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
};

/** Publish the open site form. The result is applied to whichever `#site-form` is mounted when the request ends. */
export const submitSiteForm = async (form: HTMLFormElement): Promise<void> => {
  const submitted = readDraft(form);
  draftOverride = submitted;
  const token = form.querySelector<HTMLInputElement>('#site-token')?.value ?? '';
  saveWriteToken(token);
  const fileInput = form.elements.namedItem('iconFile') as HTMLInputElement | null;
  const file = fileInput?.files?.[0] ?? chosenFile;
  chosenFile = file;
  const invalid = validateSiteDraft(submitted, file, token);
  if (invalid) {
    status = { kind: 'error', issue: invalid.issue };
    syncSiteForm(invalid.field);
    return;
  }
  status = { kind: 'saving' };
  syncSiteForm();
  const result: PublishResult = await publishSiteIdentity(submitted, token, file).catch(
    (): PublishResult => ({ ok: false, issue: 'github', status: 0 }),
  );
  if (!result.ok) {
    status = { kind: 'error', issue: result.issue, http: result.status };
    syncSiteForm(result.field);
    return;
  }
  const currentForm = liveForm();
  const current = currentForm ? readDraft(currentForm) : (draftOverride ?? submitted);
  const next = draftAfterPublish(submitted, current, result.icon);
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

export const rememberSiteDraft = (form: HTMLFormElement, token: string): void => {
  draftOverride = readDraft(form);
  saveWriteToken(token);
};
