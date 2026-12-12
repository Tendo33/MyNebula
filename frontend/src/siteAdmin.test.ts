import { describe, expect, it } from 'vitest';
import {
  decodeBase64,
  draftAfterPublish,
  encodeText,
  issueForStatus,
  mergeSiteFile,
  publishSiteIdentity,
  validateSiteDraft,
  type SiteDraft,
} from './siteAdmin';

const draft: SiteDraft = {
  repository: 'Tendo33/MyNebula',
  name: '星图',
  tagline: '我的星标',
  description: '描述',
  icon: 'logo.png',
  themeColor: '#fafafa',
  defaultLanguage: 'auto',
  url: 'https://star.example',
};

const jsonResponse = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

describe('site identity publishing', () => {
  it('refuses to publish without a write key and does not call GitHub', async () => {
    let called = false;
    const result = await publishSiteIdentity(draft, '  ', null, () => {
      called = true;
      return Promise.resolve(new Response());
    });
    expect(result).toEqual({ ok: false, field: 'token', issue: 'token' });
    expect(called).toBe(false);
  });

  it('rejects an icon that is not a png, jpeg, webp, or ico', () => {
    const file = { name: 'mark.svg', size: 100 } as File;
    expect(validateSiteDraft(draft, file, 'ghp_secret')?.issue).toBe('file-type');
  });

  it('caps an icon at 1 MB and refuses a blank repository before calling GitHub', async () => {
    expect(validateSiteDraft(draft, { name: 'a.png', size: 1_000_000 } as File, 'ghp_secret')).toBeNull();
    expect(validateSiteDraft(draft, { name: 'a.png', size: 1_000_001 } as File, 'ghp_secret')?.issue).toBe('file-size');
    let called = false;
    const result = await publishSiteIdentity({ ...draft, repository: '  ' }, 'ghp_secret', null, () => {
      called = true;
      return Promise.resolve(new Response());
    });
    expect(result).toEqual({ ok: false, field: 'repository', issue: 'repository' });
    expect(called).toBe(false);
  });

  it('keeps edits made while a publish was in flight', () => {
    expect(draftAfterPublish(draft, draft, 'site-icon.png').icon).toBe('site-icon.png');
    const renamed = draftAfterPublish(draft, { ...draft, name: 'During' }, 'site-icon.png');
    expect(renamed.name).toBe('During');
    expect(renamed.icon).toBe('site-icon.png');
    expect(draftAfterPublish(draft, { ...draft, icon: 'other.png' }, 'site-icon.png').icon).toBe('other.png');
  });

  it('round-trips unicode and keeps the token out of the committed file', async () => {
    expect(decodeBase64(encodeText('星图'))).toBe('星图');
    const calls: { url: string; init: RequestInit }[] = [];
    const current = { name: 'Old', icon: 'logo.png', ogImage: 'logo.png', extra: true };
    const fetchImpl = (async (url: string, init?: RequestInit) => {
      calls.push({ url: String(url), init: init ?? {} });
      if (init?.method !== 'PUT') return jsonResponse(200, { sha: 'abc', content: encodeText(JSON.stringify(current)) });
      return jsonResponse(200, { content: {} });
    }) as typeof fetch;
    const result = await publishSiteIdentity(draft, 'ghp_secret', null, fetchImpl);
    expect(result).toEqual({ ok: true, icon: 'logo.png' });
    const put = calls.find((call) => call.init.method === 'PUT');
    const body = JSON.parse(String(put?.init.body));
    const committed = JSON.parse(decodeBase64(body.content)) as Record<string, unknown>;
    expect(committed.name).toBe('星图');
    expect(committed.extra).toBe(true);
    expect(committed.ogImage).toBe('logo.png');
    expect(committed.appleIcon).toBe('logo.png');
    expect(JSON.stringify(body)).not.toContain('ghp_secret');
    expect(JSON.stringify(put?.init.headers)).toContain('ghp_secret');
  });

  it('follows a changed icon onto the home-screen icon and leaves the share image', () => {
    const next = mergeSiteFile({ icon: 'logo.png', appleIcon: 'logo.png', ogImage: 'logo.png' }, draft, 'site-icon.png');
    expect(next.icon).toBe('site-icon.png');
    expect(next.appleIcon).toBe('site-icon.png');
    expect(next.ogImage).toBe('logo.png');
  });

  it('maps GitHub status codes onto a reason', () => {
    expect(issueForStatus(401)).toBe('unauthorized');
    expect(issueForStatus(403)).toBe('forbidden');
    expect(issueForStatus(404)).toBe('missing');
    expect(issueForStatus(409)).toBe('conflict');
    expect(issueForStatus(422)).toBe('github');
    expect(issueForStatus(500)).toBe('github');
  });

  it('rejects malformed URLs, unsafe icon schemes, and handles network failures cleanly', async () => {
    expect(validateSiteDraft({ ...draft, url: 'https://' }, null, 'ghp_secret')?.issue).toBe('url');
    expect(validateSiteDraft({ ...draft, url: 'https://star.example/bad url' }, null, 'ghp_secret')?.issue).toBe('url');
    expect(validateSiteDraft({ ...draft, icon: 'javascript:alert(1)' }, null, 'ghp_secret')?.issue).toBe('icon');
    const result = await publishSiteIdentity(draft, 'ghp_secret', null, () => Promise.reject(new TypeError('Failed to fetch')));
    expect(result).toEqual({ ok: false, issue: 'github', status: 0 });
  });
});
