import {useColorMode} from '@docusaurus/theme-common';
import {JSX, useEffect, useRef, useState} from 'react';

import {THEME_OPTIONS, useSiteTheme, type SiteThemeId} from '@site/src/lib/siteTheme';

import styles from './styles.module.css';

export default function ThemePicker(): JSX.Element {
  const {colorMode, setColorMode} = useColorMode();
  const [siteTheme, setSiteTheme] = useSiteTheme();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const pendingBase = useRef<string | null>(null);

  const activeId = siteTheme ?? colorMode;
  const active = THEME_OPTIONS.find((option) => option.id === activeId) ?? THEME_OPTIONS[0];

  useEffect(() => {
    const root = document.documentElement;
    if (siteTheme) {
      root.dataset.siteTheme = siteTheme;
    } else {
      delete root.dataset.siteTheme;
    }
  }, [siteTheme]);

  const previousMode = useRef(colorMode);

  useEffect(() => {
    const changed = previousMode.current !== colorMode;
    previousMode.current = colorMode;
    if (!siteTheme || !changed) {
      return;
    }
    const base = THEME_OPTIONS.find((option) => option.id === siteTheme)?.base;
    if (pendingBase.current) {
      if (colorMode === pendingBase.current) {
        pendingBase.current = null;
      }
      return;
    }
    if (base && base !== colorMode) {
      setSiteTheme(null);
    }
  }, [colorMode, siteTheme, setSiteTheme]);

  useEffect(() => {
    const base = THEME_OPTIONS.find((option) => option.id === siteTheme)?.base;
    if (!base) {
      return undefined;
    }
    const timer = window.setTimeout(() => {
      if (document.documentElement.dataset.theme !== base) {
        setColorMode(base);
      }
    }, 600);
    return () => window.clearTimeout(timer);
  }, []);

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    rootRef.current?.querySelector<HTMLButtonElement>('[aria-checked="true"]')?.focus();
    const onPointer = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        trigger.current?.focus();
        setOpen(false);
      }
    };
    document.addEventListener('pointerdown', onPointer);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onPointer);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const choose = (id: string, base: 'light' | 'dark') => {
    const custom = id !== 'light' && id !== 'dark';
    pendingBase.current = base !== colorMode ? base : null;
    setColorMode(base);
    setSiteTheme(custom ? (id as SiteThemeId) : null);
    setOpen(false);
    trigger.current?.focus();
  };

  return (
    <div className={styles.root} ref={rootRef}>
      <button
        type="button"
        ref={trigger}
        className={styles.trigger}
        aria-haspopup="true"
        aria-expanded={open}
        aria-label={`Colour theme: ${active.label}. Change theme`}
        title="Colour theme"
        onClick={() => setOpen((value) => !value)}>
        <svg viewBox="0 0 24 24" className={styles.icon} aria-hidden="true">
          <path
            d="M12 3a9 9 0 1 0 0 18c1.1 0 1.8-.8 1.8-1.7 0-.5-.2-.9-.5-1.2-.3-.3-.5-.7-.5-1.2 0-.9.8-1.7 1.7-1.7H16a5 5 0 0 0 5-5C21 6.4 17 3 12 3Z"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.7"
            strokeLinejoin="round"
          />
          <circle cx="7.6" cy="11" r="1.1" fill="currentColor" />
          <circle cx="10.4" cy="7.4" r="1.1" fill="currentColor" />
          <circle cx="15" cy="7.8" r="1.1" fill="currentColor" />
        </svg>
      </button>

      {open && (
        <div className={styles.menu} role="menu" aria-label="Colour themes" onKeyDown={event => {
          const items = [...event.currentTarget.querySelectorAll('button')];
          const i = items.indexOf(document.activeElement as HTMLButtonElement);
          const targets: Record<string,number> = {ArrowDown: (i+1)%items.length, ArrowUp: (i-1+items.length)%items.length, Home: 0, End: items.length-1};
          if (event.key in targets) {event.preventDefault();items[targets[event.key]].focus();}
        }}>
          {THEME_OPTIONS.map((option) => (
            <button
              key={option.id}
              type="button"
              role="menuitemradio"
              aria-checked={option.id === active.id}
              className={styles.option}
              data-active={option.id === active.id}
              onClick={() => choose(option.id, option.base)}>
              <span
                className={styles.swatch}
                style={{background: option.swatch.bg, borderColor: option.swatch.surface}}
                aria-hidden="true">
                <span className={styles.swatchBar} style={{background: option.swatch.surface}} />
                <span className={styles.swatchDot} style={{background: option.swatch.brand}} />
                <span className={styles.swatchLine} style={{background: option.swatch.text}} />
              </span>
              <span className={styles.optionText}>
                <span className={styles.optionLabel}>{option.label}</span>
                <span className={styles.optionHint}>{option.hint}</span>
              </span>
              {option.id === active.id && (
                <svg viewBox="0 0 24 24" className={styles.check} aria-hidden="true">
                  <path d="m5 12.5 4.5 4.5L19 7.5" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
