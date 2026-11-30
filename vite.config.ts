import { loadEnv } from 'vite';
import { defineConfig, type Plugin } from 'vitest/config';
import { readSiteConfigFile, resolveSiteConfig, siteOverrideKeys } from './site-config.ts';
import type { SiteConfig } from './frontend/src/types.ts';

interface SiteBundle {
  site: SiteConfig;
  file: SiteConfig;
  overrides: (keyof SiteConfig)[];
}

const VIRTUAL_ID = 'virtual:site-config';
const RESOLVED_ID = `\0${VIRTUAL_ID}`;

const escapeAttribute = (value: string): string =>
  value.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

const readSiteBundle = (mode: string): SiteBundle => {
  const root = process.cwd();
  const env = loadEnv(mode, root, '');
  const raw = readSiteConfigFile(root);
  return {
    site: resolveSiteConfig(raw, env),
    file: resolveSiteConfig(raw, {}),
    overrides: siteOverrideKeys(env),
  };
};

const assetPath = (value: string): string =>
  /^(?:[a-z]+:)?\/\//i.test(value) || value.startsWith('/') ? value : `./${value.replace(/^\.?\//, '')}`;

const iconType = (path: string): string => {
  const ext = path.split(/[?#]/, 1)[0]?.split('.').pop()?.toLowerCase();
  if (ext === 'svg') return 'image/svg+xml';
  if (ext === 'jpg' || ext === 'jpeg') return 'image/jpeg';
  if (ext === 'ico') return 'image/x-icon';
  if (ext === 'webp') return 'image/webp';
  return 'image/png';
};

/** Injects the site's name, icon, and metadata into index.html and the runtime bundle. */
const siteConfigPlugin = (bundle: SiteBundle): Plugin => ({
  name: 'mynebula-site-config',
  resolveId: (id) => (id === VIRTUAL_ID ? RESOLVED_ID : null),
  load: (id) =>
    id === RESOLVED_ID
      ? `export default ${JSON.stringify(bundle.site)};\nexport const siteFile = ${JSON.stringify(bundle.file)};\nexport const siteOverrides = ${JSON.stringify(bundle.overrides)};`
      : null,
  transformIndexHtml(html) {
    const site = bundle.site;
    const publicUrl = site.url.trim().replace(/\/+$/, '');
    const absolute = (path: string): string => {
      if (!publicUrl) return assetPath(path);
      try {
        return new URL(assetPath(path).replace(/^\.\//, ''), `${publicUrl}/`).href;
      } catch {
        return assetPath(path);
      }
    };
    const canonical = publicUrl
      ? `<link rel="canonical" href="${escapeAttribute(publicUrl)}/" />\n    <meta property="og:url" content="${escapeAttribute(publicUrl)}/" />`
      : '';
    const values: Record<string, string> = {
      SITE_NAME: escapeAttribute(site.name),
      SITE_DESCRIPTION: escapeAttribute(site.description),
      SITE_TAGLINE: escapeAttribute(site.tagline),
      SITE_ICON: escapeAttribute(assetPath(site.icon)),
      SITE_ICON_TYPE: iconType(site.icon),
      SITE_APPLE_ICON: escapeAttribute(assetPath(site.appleIcon)),
      SITE_OG_IMAGE: escapeAttribute(absolute(site.ogImage)),
      SITE_THEME_COLOR: escapeAttribute(site.themeColor),
      SITE_LANG: site.defaultLanguage === 'auto' ? 'en' : site.defaultLanguage,
      SITE_CANONICAL: canonical,
    };
    return html.replace(/%SITE_([A-Z_]+)%/g, (match, key: string) => values[`SITE_${key}`] ?? match);
  },
});

// `base: './'` keeps asset URLs relative so the build works under any
// GitHub Pages sub-path without configuration.
export default defineConfig(({ mode }) => ({
  root: 'frontend',
  base: './',
  plugins: [siteConfigPlugin(readSiteBundle(mode))],
  build: { target: 'es2022', outDir: 'dist', emptyOutDir: true },
  test: { root: '.', include: ['pipeline/**/*.test.ts', 'frontend/src/**/*.test.ts'] },
}));
