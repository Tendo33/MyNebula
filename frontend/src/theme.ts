import { site } from './site';

export type ThemePreference = 'light' | 'dark' | 'system';

const STORAGE_KEY = 'nebula_theme';
const media = window.matchMedia('(prefers-color-scheme: dark)');

const read = (): ThemePreference => {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored === 'light' || stored === 'dark' || stored === 'system') return stored;
  } catch {
    // Private mode: follow the system.
  }
  return 'system';
};

let preference = read();

const resolve = (pref: ThemePreference): 'light' | 'dark' =>
  pref === 'system' ? (media.matches ? 'dark' : 'light') : pref;

const apply = () => {
  const resolved = resolve(preference);
  document.documentElement.classList.toggle('dark', resolved === 'dark');
  document.documentElement.style.colorScheme = resolved;
  const color = resolved === 'dark' ? '#0a0a0a' : site.themeColor;
  const metas = [...document.querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]')];
  if (metas.length) {
    // Keep a single unconditional theme-color tag synced to the active app theme (even when overriding OS preference).
    metas[0].removeAttribute('media');
    metas[0].content = color;
    for (let i = 1; i < metas.length; i += 1) metas[i].remove();
  }
};

export const initTheme = (): void => {
  apply();
  media.addEventListener('change', () => preference === 'system' && apply());
};

export const getTheme = (): ThemePreference => preference;

export const setTheme = (next: ThemePreference): void => {
  preference = next;
  try {
    localStorage.setItem(STORAGE_KEY, next);
  } catch {
    // Preference stays for this session.
  }
  apply();
};
