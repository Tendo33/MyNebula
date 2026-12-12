import type { SiteConfig } from './types';

const TOKEN_KEY = 'nebula_site_write_token';
/** GitHub's Contents API rejects a file above 1 MB. */
const ICON_BYTES = 1_000_000;

export interface SiteDraft {
  repository: string;
  name: string;
  tagline: string;
  description: string;
  icon: string;
  themeColor: string;
  defaultLanguage: SiteConfig['defaultLanguage'];
  url: string;
}

export type SiteField = 'repository' | 'name' | 'icon' | 'themeColor' | 'url' | 'token' | 'iconFile';

/** Why a publish was refused. `github` keeps the HTTP status for the message. */
export type SiteIssue =
  | 'repository'
  | 'name'
  | 'icon'
  | 'color'
  | 'url'
  | 'file-type'
  | 'file-size'
  | 'token'
  | 'unauthorized'
  | 'forbidden'
  | 'missing'
  | 'conflict'
  | 'github';

export type PublishResult = { ok: true; icon: string } | { ok: false; field?: SiteField; issue: SiteIssue; status?: number };

const REPO = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const HEX = /^#[0-9a-fA-F]{6}$/;
const ICON_FILE = /\.(png|jpe?g|webp|ico)$/i;

/**
 * Keep edits made while a publish was in flight.
 * The uploaded icon replaces the icon text only when that field was left alone.
 */
export const draftAfterPublish = (submitted: SiteDraft, current: SiteDraft, icon: string): SiteDraft =>
  current.icon === submitted.icon ? { ...current, icon } : current;

export const draftFromSite = (site: SiteConfig): SiteDraft => ({
  repository: site.repository,
  name: site.name,
  tagline: site.tagline,
  description: site.description,
  icon: site.icon,
  themeColor: site.themeColor,
  defaultLanguage: site.defaultLanguage,
  url: site.url,
});

export const loadWriteToken = (): string => {
  try {
    return sessionStorage.getItem(TOKEN_KEY) ?? '';
  } catch {
    return '';
  }
};

/** Kept for this tab only. The token is never written into the repository or the build. */
export const saveWriteToken = (token: string): void => {
  try {
    if (token) sessionStorage.setItem(TOKEN_KEY, token);
    else sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    /* Private mode can reject storage; the in-memory field still works for this submit. */
  }
};

const isValidHttpUrl = (raw: string): boolean => {
  if (!raw || /\s/.test(raw)) return false;
  try {
    const parsed = new URL(raw);
    return (parsed.protocol === 'http:' || parsed.protocol === 'https:') && Boolean(parsed.hostname);
  } catch {
    return false;
  }
};

export const validateSiteDraft = (draft: SiteDraft, file: File | null, token: string): { field: SiteField; issue: SiteIssue } | null => {
  if (!REPO.test(draft.repository.trim())) return { field: 'repository', issue: 'repository' };
  if (!draft.name.trim()) return { field: 'name', issue: 'name' };
  const iconValue = draft.icon.trim();
  if (!iconValue && !file) return { field: 'icon', issue: 'icon' };
  if (iconValue && /^[a-z][a-z0-9+.-]*:/i.test(iconValue) && !isValidHttpUrl(iconValue)) {
    return { field: 'icon', issue: 'icon' };
  }
  if (!HEX.test(draft.themeColor.trim())) return { field: 'themeColor', issue: 'color' };
  if (draft.url.trim() && !isValidHttpUrl(draft.url.trim())) return { field: 'url', issue: 'url' };
  if (file && !ICON_FILE.test(file.name)) return { field: 'iconFile', issue: 'file-type' };
  if (file && file.size > ICON_BYTES) return { field: 'iconFile', issue: 'file-size' };
  if (!token.trim()) return { field: 'token', issue: 'token' };
  return null;
};

export const encodeBase64 = (bytes: Uint8Array): string => {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
};

export const encodeText = (value: string): string => encodeBase64(new TextEncoder().encode(value));

export const decodeBase64 = (value: string): string => {
  const binary = atob(value.replace(/\s/g, ''));
  const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0));
  return new TextDecoder().decode(bytes);
};

/** Keep unknown keys. A new icon also becomes the home-screen icon; the share image stays. */
export const mergeSiteFile = (current: Record<string, unknown>, draft: SiteDraft, icon: string): Record<string, unknown> => {
  const previousIcon = typeof current.icon === 'string' ? current.icon : '';
  const appleIcon = icon !== previousIcon || typeof current.appleIcon !== 'string' ? icon : current.appleIcon;
  return {
    ...current,
    name: draft.name.trim(),
    tagline: draft.tagline.trim(),
    description: draft.description.trim(),
    icon,
    appleIcon,
    themeColor: draft.themeColor.trim(),
    defaultLanguage: draft.defaultLanguage,
    url: draft.url.trim().replace(/\/+$/, ''),
    repository: draft.repository.trim(),
  };
};

export const contentsUrl = (repository: string, path: string): string => {
  const slash = repository.indexOf('/');
  const owner = encodeURIComponent(repository.slice(0, slash));
  const repo = encodeURIComponent(repository.slice(slash + 1));
  const file = path.split('/').map((part) => encodeURIComponent(part)).join('/');
  return `https://api.github.com/repos/${owner}/${repo}/contents/${file}`;
};

export const issueForStatus = (status: number): SiteIssue => {
  if (status === 401) return 'unauthorized';
  if (status === 403) return 'forbidden';
  if (status === 404) return 'missing';
  if (status === 409) return 'conflict';
  return 'github';
};

const iconFilename = (file: File): string => {
  const ext = file.name.split('.').pop()?.toLowerCase() ?? 'png';
  return `site-icon.${ext === 'jpeg' ? 'jpg' : ext}`;
};

interface RemoteFile {
  sha: string;
  text: string;
}

const githubHeaders = (token: string): Record<string, string> => ({
  Accept: 'application/vnd.github+json',
  Authorization: `Bearer ${token.trim()}`,
  'X-GitHub-Api-Version': '2022-11-28',
});

/**
 * Commit the icon (when one was chosen) and `site.config.json` to `main`.
 * The token travels only in the Authorization header.
 */
export const publishSiteIdentity = async (
  draft: SiteDraft,
  token: string,
  file: File | null,
  fetchImpl: typeof fetch = fetch,
): Promise<PublishResult> => {
  const invalid = validateSiteDraft(draft, file, token);
  if (invalid) return { ok: false, ...invalid };
  const repository = draft.repository.trim();
  const headers = githubHeaders(token);

  const safeFetch = async (url: string, init: RequestInit): Promise<Response | null> => {
    try {
      const signal = typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function' ? AbortSignal.timeout(20_000) : undefined;
      return await fetchImpl(url, signal ? { ...init, signal } : init);
    } catch {
      return null;
    }
  };

  const readFile = async (path: string): Promise<RemoteFile | PublishResult | null> => {
    const response = await safeFetch(contentsUrl(repository, path), { headers });
    if (!response) return { ok: false, issue: 'github', status: 0 };
    if (response.status === 404) return null;
    if (!response.ok) return { ok: false, issue: issueForStatus(response.status), status: response.status };
    const body = (await response.json()) as { sha?: unknown; content?: unknown };
    if (typeof body.sha !== 'string') return { ok: false, issue: 'missing' };
    return { sha: body.sha, text: typeof body.content === 'string' ? decodeBase64(body.content) : '' };
  };

  const putFile = async (path: string, content: string, message: string, sha?: string): Promise<PublishResult | null> => {
    const response = await safeFetch(contentsUrl(repository, path), {
      method: 'PUT',
      headers: { ...headers, 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, content, branch: 'main', ...(sha ? { sha } : {}) }),
    });
    if (!response) return { ok: false, issue: 'github', status: 0 };
    if (!response.ok) return { ok: false, issue: issueForStatus(response.status), status: response.status };
    return null;
  };

  let icon = draft.icon.trim();
  if (file) {
    const path = `frontend/public/${iconFilename(file)}`;
    const existing = await readFile(path);
    if (existing && 'ok' in existing) return existing;
    const failed = await putFile(path, encodeBase64(new Uint8Array(await file.arrayBuffer())), 'Update site icon', existing?.sha);
    if (failed) return failed;
    icon = iconFilename(file);
  }

  const currentFile = await readFile('site.config.json');
  if (!currentFile) return { ok: false, issue: 'missing' };
  if ('ok' in currentFile) return currentFile;
  let current: Record<string, unknown>;
  try {
    const parsed = JSON.parse(currentFile.text) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return { ok: false, issue: 'github', status: 200 };
    current = parsed as Record<string, unknown>;
  } catch {
    return { ok: false, issue: 'github', status: 200 };
  }
  const next = `${JSON.stringify(mergeSiteFile(current, draft, icon), null, 2)}\n`;
  const failed = await putFile('site.config.json', encodeText(next), 'Update site identity', currentFile.sha);
  return failed ?? { ok: true, icon };
};
