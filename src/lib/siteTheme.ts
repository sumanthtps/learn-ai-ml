import {useCallback, useSyncExternalStore} from 'react';

export type SiteThemeId = 'sepia' | 'forest' | 'nord' | 'dusk' | 'midnight';

export type ThemeOption = {
  id: SiteThemeId | 'light' | 'dark';
  label: string;
  hint: string;
  base: 'light' | 'dark';
  swatch: {bg: string; surface: string; brand: string; text: string};
};

export const THEME_OPTIONS: ThemeOption[] = [
  {id: 'light', label: 'Light', hint: 'Warm paper', base: 'light', swatch: {bg: '#faf9f7', surface: '#f4f2ee', brand: '#4f57ad', text: '#23262b'}},
  {id: 'dark', label: 'Dark', hint: 'Soft charcoal', base: 'dark', swatch: {bg: '#16181d', surface: '#1b1e24', brand: '#a7ade1', text: '#dfe3e9'}},
  {id: 'sepia', label: 'Sepia', hint: 'Parchment, easy on the eyes', base: 'light', swatch: {bg: '#f6efe0', surface: '#efe6d0', brand: '#9c5128', text: '#3b2f20'}},
  {id: 'forest', label: 'Forest', hint: 'Calm sage green', base: 'light', swatch: {bg: '#f2f6f0', surface: '#e8efe4', brand: '#2f7345', text: '#1f2d24'}},
  {id: 'nord', label: 'Nord', hint: 'Cool arctic blues', base: 'dark', swatch: {bg: '#2e3440', surface: '#3b4252', brand: '#88c0d0', text: '#eceff4'}},
  {id: 'dusk', label: 'Dusk', hint: 'Soft violet evening', base: 'dark', swatch: {bg: '#1f1b2e', surface: '#2e2745', brand: '#cba6f0', text: '#f0eafc'}},
  {id: 'midnight', label: 'Midnight', hint: 'Deep navy, electric blue', base: 'dark', swatch: {bg: '#0a0f1c', surface: '#141d33', brand: '#7cbcff', text: '#e6edf9'}},
];

const KEY = 'learn-ai-ml:site-theme';
const IDS = new Set<string>(['sepia', 'forest', 'nord', 'dusk', 'midnight']);
const listeners = new Set<() => void>();

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function getSnapshot(): SiteThemeId | null {
  try {
    const raw = window.localStorage.getItem(KEY);
    return raw && IDS.has(raw) ? (raw as SiteThemeId) : null;
  } catch {
    return null;
  }
}

function getServerSnapshot(): SiteThemeId | null {
  return null;
}

export function useSiteTheme() {
  const theme = useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);

  const setTheme = useCallback((next: SiteThemeId | null) => {
    try {
      if (next) {
        window.localStorage.setItem(KEY, next);
      } else {
        window.localStorage.removeItem(KEY);
      }
    } catch {
      /* applied for this session only */
    }
    if (next) {
      document.documentElement.dataset.siteTheme = next;
    } else {
      delete document.documentElement.dataset.siteTheme;
    }
    listeners.forEach((listener) => listener());
  }, []);

  return [theme, setTheme] as const;
}
