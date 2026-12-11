import {readFileSync} from 'node:fs';
import {compile} from '@mdx-js/mdx';
import remarkFrontmatter from 'remark-frontmatter';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import katex from 'katex';

const HASH = new Set(['python', 'py', 'bash', 'sh', 'yaml', 'yml', 'toml', 'text']);
const SLASH = new Set(['js', 'javascript', 'ts', 'tsx', 'jsx', 'java', 'proto']);

let failed = 0;
for (const file of process.argv.slice(2)) {
  const text = readFileSync(file, 'utf8');
  const problems = [];
  const fm = text.match(/^---\n([\s\S]*?)\n---\n/);
  if (!fm || !/^id: \S+/m.test(fm[1]) || !/^slug: \S+/m.test(fm[1]) || !/^title: /m.test(fm[1])) problems.push('frontmatter needs title, id and slug');
  const body = fm ? text.slice(fm[0].length) : text;
  for (const m of body.matchAll(/```(\w*)[^\n]*\n([\s\S]*?)```/g)) {
    const lang = m[1].toLowerCase();
    for (const line of m[2].split('\n')) {
      const t = line.trim();
      if (HASH.has(lang) && lang !== 'text' && /^#(?!!)\s?\S/.test(t)) problems.push('code comment in ' + lang + ' block: ' + t.slice(0, 50));
      if (SLASH.has(lang) && /^\/\/\s?\S/.test(t)) problems.push('code comment in ' + lang + ' block: ' + t.slice(0, 50));
    }
  }
  const prose = body.replace(/```[\s\S]*?```/g, '');
  if (/—/.test(prose)) problems.push('em dash in prose');
  if (/github\.(com|io)/.test(body)) problems.push('github link');
  if (/<details>[^\n]*<\/details>/.test(body)) problems.push('one-line <details> breaks hydration; use block form');
  for (const m of body.matchAll(/```mermaid\n([\s\S]*?)```/g)) {
    if (/sequenceDiagram/.test(m[1]) && /(->>|-->>)[^\n]*;/.test(m[1])) problems.push('semicolon inside a sequence-diagram message (it ends the line)');
  }
  const maths = [...prose.matchAll(/\$\$([\s\S]+?)\$\$/g)].map((m) => [m[1], true]);
  const inline = prose.replace(/\$\$[\s\S]+?\$\$/g, '');
  for (const m of inline.matchAll(/(?<![\\$])\$([^$\n]+?)(?<!\\)\$/g)) maths.push([m[1], false]);
  for (const [src, display] of maths) {
    try {
      katex.renderToString(src, {throwOnError: true, displayMode: display, strict: 'ignore'});
    } catch (e) {
      problems.push('KaTeX error: ' + String(e.message).slice(0, 90));
    }
  }
  try {
    await compile(text, {
      remarkPlugins: [remarkFrontmatter, remarkGfm, remarkMath],
      rehypePlugins: [[rehypeKatex, {throwOnError: true, strict: 'ignore'}]],
    });
  } catch (e) {
    problems.push('MDX or KaTeX error: ' + String(e.message).split('\n')[0]);
  }
  if (problems.length) {
    failed++;
    console.log('FAIL ' + file);
    for (const p of problems) console.log('  - ' + p);
  } else console.log('OK ' + file);
}
process.exit(failed ? 1 : 0);
