import {useSyncExternalStore} from 'react';

export type Card = {
  id: string;
  path: string;
  question: string;
  answer: string;
  due: number;
  interval: number;
};
export type Study = {
  version: 1;
  queue: string[];
  notes: Record<string, string>;
  cards: Card[];
  dailyGoal: number;
};

const KEY = 'learn-ai-ml:study:v1';
const empty: Study = {
  version: 1,
  queue: [],
  notes: {},
  cards: [],
  dailyGoal: 2,
};
const listeners = new Set<() => void>();
let current = empty;
let rawCache: string | null = null;
let volatile = false;

function isPath(value: unknown): value is string {
  return (
    typeof value === 'string' &&
    /^\/(?:[\w.-]+\/)*docs\/[^\s\\?#]+$/.test(value)
  );
}

export function parseStudy(value: unknown): Study {
  if (!value || typeof value !== 'object')
    throw new Error('Invalid study file');
  const data = value as Study;
  if (
    data.version !== 1 ||
    !Array.isArray(data.queue) ||
    !data.queue.every(isPath) ||
    !data.notes ||
    typeof data.notes !== 'object' ||
    Array.isArray(data.notes) ||
    !Object.entries(data.notes).every(
      ([path, note]) => isPath(path) && typeof note === 'string',
    ) ||
    !Array.isArray(data.cards) ||
    !data.cards.every(
      (card) =>
        card &&
        typeof card.id === 'string' &&
        isPath(card.path) &&
        typeof card.question === 'string' &&
        typeof card.answer === 'string' &&
        card.question.trim() &&
        card.answer.trim() &&
        Number.isFinite(card.due) &&
        Number.isInteger(card.interval) &&
        card.interval >= 0 &&
        card.interval <= 60,
    ) ||
    !Number.isInteger(data.dailyGoal) ||
    data.dailyGoal < 1 ||
    data.dailyGoal > 20
  ) {
    throw new Error('Choose a valid study desk backup.');
  }
  return {
    version: 1,
    queue: [...new Set(data.queue)],
    notes: {...data.notes},
    cards: [...new Map(data.cards.map((card) => [card.id, card])).values()],
    dailyGoal: data.dailyGoal,
  };
}

function snapshot() {
  if (volatile) return current;
  try {
    const raw = window.localStorage.getItem(KEY);
    if (raw !== rawCache) {
      rawCache = raw;
      current = raw ? parseStudy(JSON.parse(raw)) : empty;
    }
  } catch {
    if (!rawCache) return current;
    current = empty;
  }
  return current;
}

function subscribe(listener: () => void) {
  const onStorage = (event: StorageEvent) => {
    if (event.key === KEY || event.key === null) listener();
  };
  listeners.add(listener);
  window.addEventListener('storage', onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener('storage', onStorage);
  };
}

export function useStudy() {
  return useSyncExternalStore(subscribe, snapshot, () => empty);
}

export function updateStudy(change: (old: Study) => Study) {
  current = change(snapshot());
  const raw = JSON.stringify(current);
  try {
    window.localStorage.setItem(KEY, raw);
    rawCache = raw;
    volatile = false;
  } catch {
    volatile = true;
  }
  listeners.forEach((listener) => listener());
}

export function toggleQueue(path: string) {
  updateStudy((s) => ({
    ...s,
    queue: s.queue.includes(path)
      ? s.queue.filter((p) => p !== path)
      : [...s.queue, path],
  }));
}

export function saveNote(path: string, text: string) {
  updateStudy((s) => {
    const notes = {...s.notes};
    if (text.trim()) notes[path] = text;
    else delete notes[path];
    return {...s, notes};
  });
}

export function mergeBackup(old: Study, incoming: Study): Study {
  return {
    ...old,
    queue: [...new Set([...old.queue, ...incoming.queue])],
    notes: {...incoming.notes, ...old.notes},
    cards: [
      ...new Map(
        [...incoming.cards, ...old.cards].map((c) => [c.id, c]),
      ).values(),
    ],
  };
}

export function downloadFile(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
