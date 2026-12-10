import './styles.css';

import { sharedViewParams } from './graph/route';
import { html, onAction, qs } from './html';
import { onLangChange, t } from './i18n';
import { icon } from './icons';
import { mountData } from './pages/data';
import { mountGraph } from './pages/graph';
import { mountSettings } from './pages/settings';
import { initPalette, openPalette, shortcutLabel } from './palette';
import { currentRoute, href, onLocation, onRoute, type Route } from './router';
import { closeSelect, initSelect } from './select';
import { site, siteAsset } from './site';
import { store } from './store';
import { initTheme } from './theme';

type Mount = (root: HTMLElement, route: Route) => () => void;

const PAGES: { key: string; paths: string[]; label: string; mount: Mount }[] = [
  { key: 'graph', paths: ['/', '/graph'], label: 'nav.graph', mount: mountGraph },
  { key: 'data', paths: ['/data'], label: 'nav.data', mount: mountData },
  { key: 'settings', paths: ['/settings'], label: 'nav.settings', mount: mountSettings },
];

const mountNotFound: Mount = (root) => {
  root.innerHTML = html`<div class="center-state">
    <h1 class="empty-title">404</h1>
    <p class="muted">${t('errors.not_found')}</p>
    <a class="btn btn-primary" href="#/">${t('nav.graph')}</a>
  </div>`.value;
  return () => {};
};

const app = document.getElementById('app')!;
let unmountPage: (() => void) | null = null;
let mountedKey: string | null = null;
let shellMounted = false;

const pageFor = (path: string) => PAGES.find((p) => p.paths.includes(path));

const tabHref = (pagePath: string, route: Route): string => {
  if (pagePath === '/settings') return href('/settings');
  return href(pagePath, pageFor(route.path)?.paths[0] === pagePath ? route.params : sharedViewParams(route.params));
};

const positionIndicator = (instant = false) => {
  const nav = app.querySelector<HTMLElement>('.tabs-nav');
  const indicator = nav?.querySelector<HTMLElement>('.tab-indicator');
  const active = nav?.querySelector<HTMLElement>('a[aria-current="page"]');
  if (!nav || !indicator) return;
  if (!active) {
    indicator.style.opacity = '0';
    return;
  }
  const navRect = nav.getBoundingClientRect();
  const tabRect = active.getBoundingClientRect();
  const left = tabRect.left - navRect.left;
  if (instant) indicator.classList.add('no-motion');
  indicator.style.opacity = '1';
  indicator.style.transform = `translate3d(${left}px, 0, 0) scaleX(${tabRect.width})`;
  if (instant) {
    void indicator.offsetWidth;
    indicator.classList.remove('no-motion');
  }
};

const syncTabs = (route: Route) => {
  const activeKey = pageFor(route.path)?.key;
  for (const anchor of app.querySelectorAll<HTMLAnchorElement>('.tabs-nav a[data-path]')) {
    const path = anchor.dataset.path;
    if (path) anchor.href = tabHref(path, route);
    if (anchor.dataset.key === activeKey) anchor.setAttribute('aria-current', 'page');
    else anchor.removeAttribute('aria-current');
  }
  positionIndicator(false);
};

const renderShell = (active: string | undefined) => {
  const route = currentRoute();
  app.innerHTML = html`
    <a class="skip-link" href="#main-content" data-act="skip">${t('common.skip_to_content')}</a>
    <header class="topbar">
      <a class="wordmark" href="#/" aria-label="${site.name}">
        <img class="wordmark-mark" src="${siteAsset(site.icon)}" alt="" width="20" height="20" />
        <span>${site.name}</span>
      </a>
      <nav class="tabs-nav" aria-label="${t('nav.label')}">
        ${PAGES.map(
          (p) => html`<a href="${tabHref(p.paths[0], route)}" data-path="${p.paths[0]}" data-key="${p.key}" ${p.key === active ? html`aria-current="page"` : ''}>${t(p.label)}</a>`,
        )}
        <span class="tab-indicator" aria-hidden="true"></span>
      </nav>
      <button class="search-hint" data-act="palette" aria-label="${t('common.command_palette')}">
        ${icon('search')}<span class="hide-sm">${t('common.search_command')}</span>
        <kbd class="hide-sm">${shortcutLabel}</kbd>
      </button>
    </header>
    <main id="main-content" class="page" tabindex="-1"></main>`.value;
  shellMounted = true;
  positionIndicator(true);
};

const mountPage = (route: Route, force = false) => {
  const page = pageFor(route.path);
  const key = page?.key ?? '404';
  if (!force && key === mountedKey) return;
  unmountPage?.();
  if (!shellMounted || force) renderShell(page?.key);
  else syncTabs(route);
  const main = qs(app, '#main-content');
  main.innerHTML = '';
  main.classList.remove('page-enter');
  void main.offsetWidth;
  if (mountedKey !== null && !force) main.classList.add('page-enter');
  document.title = !page || page.key === 'graph' ? site.name : `${t(page.label)} · ${site.name}`;
  mountedKey = key;
  unmountPage = (page?.mount ?? mountNotFound)(main, route);
};

initTheme();
initSelect();
initPalette();
onAction(app, 'click', {
  palette: () => {
    closeSelect();
    openPalette();
  },
  skip: (_, event) => {
    event.preventDefault();
    qs(app, '#main-content').focus();
  },
});
window.addEventListener('resize', () => positionIndicator(true), { passive: true });
mountPage(currentRoute());
onRoute((route) => mountPage(route));
onLocation((route) => {
  closeSelect();
  syncTabs(route);
});
onLangChange(() => {
  closeSelect();
  mountPage(currentRoute(), true);
});
void store.load();
