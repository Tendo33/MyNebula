/// <reference types="vite/client" />

declare module 'virtual:site-config' {
  import type { SiteConfig } from './types';
  const config: SiteConfig;
  export default config;
  /** `site.config.json` with defaults filled in, and no `SITE_*` overrides. */
  export const siteFile: SiteConfig;
  /** Keys whose `SITE_*` variable is non-empty at build time. */
  export const siteOverrides: (keyof SiteConfig)[];
}
