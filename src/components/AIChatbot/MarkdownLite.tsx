import DOMPurify from 'dompurify';
import katex from 'katex';
import {marked} from 'marked';
import {useEffect, useMemo, useRef} from 'react';

import styles from './styles.module.css';

const CODE_LANGUAGE_ALIASES: Record<string, string> = {
  bash: 'bash',
  c: 'c',
  'c++': 'cpp',
  cpp: 'cpp',
  csharp: 'csharp',
  css: 'css',
  go: 'go',
  html: 'html',
  java: 'java',
  javascript: 'javascript',
  js: 'javascript',
  json: 'json',
  plaintext: 'text',
  py: 'python',
  python: 'python',
  r: 'r',
  rust: 'rust',
  sh: 'bash',
  shell: 'bash',
  sql: 'sql',
  text: 'text',
  ts: 'typescript',
  typescript: 'typescript',
  yaml: 'yaml',
  yml: 'yaml',
};


type MathSlot = {tex: string; display: boolean};

const MATH_PATTERNS: Array<{pattern: RegExp; display: boolean}> = [
  {pattern: /\\\[([\s\S]+?)\\\]/g, display: true},
  {pattern: /\$\$([\s\S]+?)\$\$/g, display: true},
  {pattern: /^[ \t]*\[[ \t]*\n([\s\S]+?)\n[ \t]*\][ \t]*$/gm, display: true},
  {pattern: /\\\(([\s\S]+?)\\\)/g, display: false},
  {pattern: /(?<![\\$\w])\$(?![\s$])([^$\n]+?)(?<![\s\\])\$(?![\d\w])/g, display: false},
];

const CODE_SPLIT = /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]*`)/;
const PLACEHOLDER = (index: number) => `MATHSLOT${index}END`;

/** Pull formulas out before Markdown sees them, since Markdown eats the backslashes. */
function extractMath(source: string): {text: string; slots: MathSlot[]} {
  const slots: MathSlot[] = [];
  const text = source
    .split(CODE_SPLIT)
    .map((part, index) => {
      if (index % 2 === 1) return part;
      let result = part;
      for (const {pattern, display} of MATH_PATTERNS) {
        result = result.replace(pattern, (match, tex: string) => {
          const isBareBlock = match.trimStart().startsWith('[') && !match.includes('\\[');
          if (isBareBlock && !/\\[a-zA-Z]/.test(tex)) return match;
          slots.push({tex: tex.trim(), display});
          return PLACEHOLDER(slots.length - 1);
        });
      }
      return result;
    })
    .join('');
  return {text, slots};
}

function renderMath(html: string, slots: MathSlot[]): string {
  return html.replace(/MATHSLOT(\d+)END/g, (_, id: string) => {
    const slot = slots[Number(id)];
    if (!slot) return '';
    return katex.renderToString(slot.tex, {
      displayMode: slot.display,
      throwOnError: false,
      output: 'html',
    });
  });
}

/** Render model output as sanitised GitHub-flavoured Markdown. */
export default function MarkdownLite({children}: {children: string}) {
  const rootRef = useRef<HTMLDivElement>(null);
  const html = useMemo(() => {
    if (typeof window === 'undefined') return '';
    const {text, slots} = extractMath(children);
    const rendered = marked.parse(text, {
      async: false,
      breaks: true,
      gfm: true,
    }) as string;
    return renderMath(DOMPurify.sanitize(rendered, {USE_PROFILES: {html: true}}), slots);
  }, [children]);

  useEffect(() => {
    const root = rootRef.current;
    root?.querySelectorAll<HTMLAnchorElement>('a[href]').forEach((link) => {
      if (link.origin !== window.location.origin) {
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
      }
    });
    root?.querySelectorAll<HTMLTableElement>('table').forEach((table) => {
      if (table.parentElement?.classList.contains(styles.tableScroll)) return;
      const wrapper = document.createElement('div');
      wrapper.className = styles.tableScroll;
      table.parentNode?.insertBefore(wrapper, table);
      wrapper.appendChild(table);
    });
    // Some models encode multiline snippets inside a GFM table as
    // `python<br>print(...)`. Backticks intentionally escape HTML, so repair
    // that narrow shape into a real code block after the HTML is sanitised.
    root?.querySelectorAll<HTMLElement>('td code, th code').forEach((inlineCode) => {
      const source = inlineCode.textContent ?? '';
      if (!/<br\s*\/?>/i.test(source)) return;

      const lines = source.split(/<br\s*\/?>/i);
      const language = CODE_LANGUAGE_ALIASES[lines[0]?.trim().toLowerCase()];
      const code = document.createElement('code');
      code.textContent = (language ? lines.slice(1) : lines).join('\n').trim();
      if (language) code.className = `language-${language}`;

      const pre = document.createElement('pre');
      if (language) pre.dataset.language = language;
      pre.appendChild(code);
      inlineCode.replaceWith(pre);
    });
    root?.querySelectorAll<HTMLElement>('pre > code').forEach((code) => {
      const language = [...code.classList]
        .find((name) => name.startsWith('language-'))
        ?.replace('language-', '');
      if (language && code.parentElement) code.parentElement.dataset.language = language;
    });
    root?.querySelectorAll<HTMLPreElement>('pre').forEach((pre) => {
      if (pre.parentElement?.classList.contains(styles.codeWrap)) return;
      const wrapper = document.createElement('div');
      wrapper.className = styles.codeWrap;
      pre.parentNode?.insertBefore(wrapper, pre);
      wrapper.appendChild(pre);
      const button = document.createElement('button');
      button.type = 'button';
      button.className = styles.codeCopy;
      button.textContent = 'Copy';
      button.setAttribute('aria-label', 'Copy code');
      button.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(pre.querySelector('code')?.textContent ?? pre.textContent ?? '');
          button.textContent = 'Copied';
          window.setTimeout(() => {
            button.textContent = 'Copy';
          }, 1500);
        } catch {
          button.textContent = 'Copy failed';
        }
      });
      wrapper.appendChild(button);
    });
  }, [html]);

  return (
    <div
      ref={rootRef}
      className={styles.markdown}
      // Model HTML is sanitised above before it reaches the DOM.
      dangerouslySetInnerHTML={{__html: html}}
    />
  );
}
