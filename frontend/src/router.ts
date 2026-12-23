/**
 * Hash router (`#/graph?node=1`). Static hosts such as GitHub Pages cannot
 * rewrite deep links to index.html, so history routing would 404 on refresh.
 */
export interface Route {
  path: string;
  params: URLSearchParams;
}

const listeners = new Set<(route: Route) => void>();
const locationListeners = new Set<(route: Route) => void>();

const emitLocation = (route: Route) => locationListeners.forEach((fn) => fn(route));

/** Fires for hash changes and silent URL updates, so chrome can follow the URL. */
export const onLocation = (fn: (route: Route) => void): (() => void) => {
  locationListeners.add(fn);
  return () => locationListeners.delete(fn);
};

export const currentRoute = (): Route => {
  const hash = location.hash.replace(/^#/, '') || '/';
  const qIdx = hash.indexOf('?');
  const path = qIdx === -1 ? hash : hash.slice(0, qIdx);
  const query = qIdx === -1 ? '' : hash.slice(qIdx + 1);
  return { path: path || '/', params: new URLSearchParams(query) };
};

export const href = (path: string, params?: URLSearchParams | Record<string, string>): string => {
  const query = new URLSearchParams(params).toString();
  return `#${path}${query ? `?${query}` : ''}`;
};

interface EntryState {
  /** The address this entry was opened from. */
  from?: string;
}

/** Address the current entry was opened from by `mirror(..., true)`. */
export const openedFrom = (): string | undefined => (history.state as EntryState | null)?.from;

/** Mirrors page state into the URL without navigating; `push` adds a step the Back button can undo. */
export const mirror = (path: string, params: URLSearchParams | Record<string, string>, push = false): void => {
  const target = href(path, params);
  if (target === location.hash || (target === '#/' && !location.hash)) return;
  if (push) history.pushState({ from: location.hash || '#/' } satisfies EntryState, '', target);
  else history.replaceState(history.state, '', target);
  emitLocation(currentRoute());
};

export const navigate = (path: string, params?: URLSearchParams | Record<string, string>): void => {
  const target = href(path, params);
  if (target === location.hash || (target === '#/' && !location.hash)) return;
  location.hash = target;
};

export const onRoute = (fn: (route: Route) => void): (() => void) => {
  listeners.add(fn);
  return () => listeners.delete(fn);
};

window.addEventListener('hashchange', () => {
  const route = currentRoute();
  listeners.forEach((fn) => fn(route));
  emitLocation(route);
});
