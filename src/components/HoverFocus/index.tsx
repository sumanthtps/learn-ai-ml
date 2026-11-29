import {ReactNode, RefObject, useEffect} from 'react';

import {useReadingPrefs} from '@site/src/lib/readingPrefs';

const BLOCK_SELECTOR = 'p, li, td, th, h1, h2, h3, h4, h5, h6, summary, blockquote';
const SKIP_SELECTOR =
  'pre, svg, button, input, select, textarea, a[role="button"], .katex, [role="slider"], [data-no-hover-focus]';
const LINE_CLASS = 'hover-focus-line';

export default function HoverFocus({articleRef}: {articleRef: RefObject<HTMLDivElement | null>}): ReactNode {
  const [prefs] = useReadingPrefs();
  const enabled = prefs.hover === 'on';

  useEffect(() => {
    const article = articleRef.current;
    if (!enabled || !article) {
      return undefined;
    }
    if (!window.matchMedia('(hover: hover) and (pointer: fine)').matches) {
      return undefined;
    }

    let lit: Element | null = null;

    const clear = () => {
      lit?.classList.remove(LINE_CLASS);
      lit = null;
    };

    const onMove = (event: PointerEvent) => {
      if (event.pointerType !== 'mouse') {
        return;
      }
      const target = event.target as Element | null;
      if (!target || target.closest(SKIP_SELECTOR)) {
        clear();
        return;
      }
      const block = target.closest(BLOCK_SELECTOR);
      if (block === lit) {
        return;
      }
      clear();
      lit = block;
      block?.classList.add(LINE_CLASS);
    };

    article.addEventListener('pointermove', onMove);
    article.addEventListener('pointerleave', clear);
    return () => {
      article.removeEventListener('pointermove', onMove);
      article.removeEventListener('pointerleave', clear);
      clear();
    };
  }, [enabled, articleRef]);

  return null;
}
