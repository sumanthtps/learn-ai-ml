import type {IndexedDoc} from './docsIndex';

export const FORMATS: Record<string, string> = {
  lab: 'Interactive lab',
  python: 'Python code',
  diagram: 'Visual explanation',
  practice: 'Practice questions',
  project: 'Project',
};

export function normalise(text: string) {
  return text.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase();
}

export function searchWords(query: string) {
  return normalise(query).trim().split(/\s+/).filter(Boolean);
}

export function orderNotes(a: IndexedDoc, b: IndexedDoc, sort: string) {
  const byTitle = () =>
    a.title.localeCompare(b.title, 'en') ||
    a.permalink.localeCompare(b.permalink, 'en');
  if (sort === 'title') return byTitle();
  if (sort === 'reverse') return -byTitle();
  if (sort === 'updated')
    return (b.updatedAt ?? 0) - (a.updatedAt ?? 0) || byTitle();
  if (sort === 'shortest') return a.minutes - b.minutes || byTitle();
  return (a.order ?? Infinity) - (b.order ?? Infinity) || byTitle();
}
