import {useHistory, useLocation} from '@docusaurus/router';
import useBaseUrl from '@docusaurus/useBaseUrl';
import {useCallback, useEffect, useRef, useState} from 'react';

import AIChatbot, {ASK_AI_EVENT} from '@site/src/components/AIChatbot';

import styles from './styles.module.css';

/* ------------------------------------------------------------------ *
 * Reading progress bar (docs only)
 * ------------------------------------------------------------------ */

function ReadingProgress({active, path}: {active: boolean; path: string}) {
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    if (!active) {
      setProgress(0);
      return undefined;
    }

    let frame = 0;
    const update = () => {
      frame = 0;
      const article = document.querySelector('article .theme-doc-markdown');
      const bounds = article?.getBoundingClientRect();
      if (!bounds) {setProgress(0);return;}
      const header = document.querySelector('.navbar')?.clientHeight ?? 0;
      const available = window.innerHeight - header;
      const length = bounds.height - available;
      setProgress(length > 0 ? Math.max(0,Math.min(1,(header-bounds.top)/length)) : Number(bounds.bottom <= window.innerHeight));
    };
    const onScroll = () => {
      if (!frame) {
        frame = window.requestAnimationFrame(update);
      }
    };

    update();
    const observer = new ResizeObserver(onScroll);
    observer.observe(document.body);
    window.addEventListener('scroll', onScroll, {passive: true});
    window.addEventListener('resize', onScroll);
    return () => {
      observer.disconnect();
      window.cancelAnimationFrame(frame);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
    };
  }, [active,path]);

  if (!active) {
    return null;
  }

  return (
    <div
      className={styles.progressTrack}
      role="progressbar"
      aria-label="Reading progress"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(progress * 100)}>
      <div className={styles.progressBar} style={{transform: `scaleX(${progress})`}} />
    </div>
  );
}

/* ------------------------------------------------------------------ *
 * Figure lightbox
 * ------------------------------------------------------------------ */

function Lightbox() {
  const [src, setSrc] = useState<string | null>(null);
  const [alt, setAlt] = useState('');

  useEffect(() => {
    const onClick = (event: MouseEvent) => {
      const target = event.target as HTMLElement | null;
      if (!(target instanceof HTMLImageElement)) {
        return;
      }
      // Only content figures — not logos, icons or linked images.
      if (!target.closest('.markdown') || target.closest('a,button,[role="dialog"],dialog')) {
        return;
      }
      event.preventDefault();
      setSrc(target.currentSrc || target.src);
      setAlt(target.alt ?? '');
    };


    document.addEventListener('click', onClick);
    return () => {
      document.removeEventListener('click', onClick);
    };
  }, []);

  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (!src || !dialog.current) return;
    dialog.current.showModal();
    const overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {document.body.style.overflow = overflow;};
  }, [src]);

  if (!src) return null;
  return <dialog ref={dialog} className={styles.imageDialog} aria-label={alt || 'Figure'}
    onCancel={() => setSrc(null)} onClick={() => setSrc(null)}>
    <button className="study-action" autoFocus onClick={() => setSrc(null)}>Close figure</button>
    <img src={src} alt={alt} />
  </dialog>;
}

/* ------------------------------------------------------------------ *
 * Keyboard shortcuts
 * ------------------------------------------------------------------ */

type Shortcut = {keys: string[]; label: string};

const SHORTCUTS: {group: string; items: Shortcut[]}[] = [
  {
    group: 'Search',
    items: [
      {keys: ['/'], label: 'Focus search'},
      {keys: ['⌘', 'K'], label: 'Open search'},
    ],
  },
  {
    group: 'Go to',
    items: [
      {keys: ['g', 'h'], label: 'Home'},
      {keys: ['g', 'e'], label: 'Explore all notes'},
      {keys: ['g', 'd'], label: 'Study desk'},
      {keys: ['g', 'f'], label: 'Recall cards'},
      {keys: ['g', 'p'], label: 'Learning path'},
      {keys: ['g', 'r'], label: 'Roadmap'},
      {keys: ['g', 'c'], label: 'Cheatsheets'},
      {keys: ['g', 'i'], label: 'Interview prep'},
    ],
  },
  {
    group: 'View',
    items: [
      {keys: ['a'], label: 'Ask AI about this page'},
      {keys: ['t'], label: 'Toggle light / dark'},
      {keys: ['?'], label: 'Show this dialog'},
      {keys: ['Esc'], label: 'Close'},
    ],
  },
];

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  const tag = target.tagName;
  return (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    target.isContentEditable
  );
}

function focusSearch() {
  const input = document.querySelector<HTMLInputElement>('.navbar__search-input');
  if (input) {
    input.focus();
    input.select();
    return;
  }
  document
    .querySelector<HTMLElement>('[class*="searchButton"], .DocSearch-Button')
    ?.click();
}

function toggleColorMode() {
  // Root renders above the color-mode provider, so drive the navbar control.
  document
    .querySelector<HTMLElement>(
      '.navbar [class*="colorModeToggle"] button, .navbar button[class*="toggleButton"]',
    )
    ?.click();
}

function ShortcutsDialog({open, onClose}: {open: boolean; onClose: () => void}) {
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement as HTMLElement | null;
    const previous = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeRef.current?.focus();
    return () => {document.body.style.overflow = previous;opener?.focus({preventScroll: true});};
  }, [open]);

  if (!open) {
    return null;
  }

  return (
    <div
      className={styles.overlay}
      role="dialog"
      aria-modal="true"
      aria-label="Keyboard shortcuts"
      onKeyDown={event => {if (event.key === 'Tab') {event.preventDefault();closeRef.current?.focus();}}}
      onClick={onClose}>
      <div className={styles.dialog} onClick={(event) => event.stopPropagation()}>
        <div className={styles.dialogHead}>
          <h2 className={styles.dialogTitle}>Keyboard shortcuts</h2>
          <button
            ref={closeRef}
            type="button"
            className={styles.dialogClose}
            onClick={onClose}
            aria-label="Close">
            ✕
          </button>
        </div>
        <div className={styles.dialogBody}>
          {SHORTCUTS.map(({group, items}) => (
            <section key={group} className={styles.shortcutGroup}>
              <h3 className={styles.shortcutGroupTitle}>{group}</h3>
              <ul className={styles.shortcutList}>
                {items.map(({keys, label}) => (
                  <li key={label} className={styles.shortcutRow}>
                    <span>{label}</span>
                    <span className={styles.keys}>
                      {keys.map((key) => (
                        <kbd key={key} className={styles.key}>
                          {key}
                        </kbd>
                      ))}
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ *
 * Root chrome
 * ------------------------------------------------------------------ */

export default function SiteChrome() {
  const location = useLocation();
  const history = useHistory();
  const [helpOpen, setHelpOpen] = useState(false);
  const docsBase = useBaseUrl('/docs/');
  const isDoc = location.pathname.startsWith(docsBase);

  const base = useBaseUrl('/');
  const go = useCallback((to: string) => history.push(base + to.slice(1)), [history,base]);

  useEffect(() => {
    let pendingChord = '';
    let chordTimer = 0;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setHelpOpen(false);
        return;
      }
      if (event.defaultPrevented || event.repeat || document.querySelector('dialog[open], [role="dialog"][aria-modal="true"]')) return;
      if (event.metaKey || event.ctrlKey || event.altKey || isTypingTarget(event.target)) {
        return;
      }

      if (pendingChord === 'g') {
        const targets: Record<string, string> = {
          h: '/',
          d: '/desk',
          f: '/desk?tab=review',
          e: '/explore',
          r: '/docs/intro',
          p: '/path',
          c: '/docs/category/cheetsheet',
          i: '/docs/category/interview',
        };
        const target = targets[event.key.toLowerCase()];
        pendingChord = '';
        window.clearTimeout(chordTimer);
        if (target) {
          event.preventDefault();
          go(target);
        }
        return;
      }

      switch (event.key) {
        case '/':
          event.preventDefault();
          focusSearch();
          break;
        case '?':
          event.preventDefault();
          setHelpOpen((open) => !open);
          break;
        case 'a':
        case 'A':
          event.preventDefault();
          window.dispatchEvent(new CustomEvent(ASK_AI_EVENT, {detail: {toggle: true}}));
          break;
        case 't':
        case 'T':
          event.preventDefault();
          toggleColorMode();
          break;
        case 'g':
        case 'G':
          pendingChord = 'g';
          chordTimer = window.setTimeout(() => {
            pendingChord = '';
          }, 1200);
          break;
        default:
          break;
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.clearTimeout(chordTimer);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [go]);

  return (
    <>
      <ReadingProgress active={isDoc} path={location.pathname} />
      <Lightbox />
      <ShortcutsDialog open={helpOpen} onClose={() => setHelpOpen(false)} />
      <AIChatbot key={location.pathname.replace(/\/+$/, '')} pageKey={location.pathname.replace(/\/+$/, '') || '/'} isDoc={isDoc} />
      <button
        type="button"
        className={styles.helpButton}
        onClick={() => setHelpOpen(true)}
        aria-label="Keyboard shortcuts">
        <kbd className={styles.key}>?</kbd>
      </button>
    </>
  );
}
