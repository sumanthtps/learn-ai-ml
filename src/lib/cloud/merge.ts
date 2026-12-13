export const SYNCED_KEYS = [
  'learn-ai-ml:read',
  'learn-ai-ml:last-visited',
  'learn-ai-ml:path-outcomes',
  'learn-ai-ml:roadmap:units',
  'learn-ai-ml:roadmap:links',
  'learn-ai-ml:study:v1',
  'learn-ai-ml:reading',
] as const;

export type SyncedKey = (typeof SYNCED_KEYS)[number];

type JsonMap = Record<string, unknown>;

function isMap(value: unknown): value is JsonMap {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

export function stableStringify(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  if (isMap(value)) {
    return `{${Object.keys(value)
      .filter((key) => value[key] !== undefined)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${stableStringify(value[key])}`)
      .join(',')}}`;
  }
  return JSON.stringify(value) ?? 'null';
}

export function same(a: unknown, b: unknown): boolean {
  return stableStringify(a) === stableStringify(b);
}

function latestTimes(local: unknown, remote: unknown): JsonMap {
  const merged: JsonMap = {};
  for (const source of [remote, local]) {
    if (!isMap(source)) continue;
    for (const [id, at] of Object.entries(source)) {
      if (typeof at !== 'number' || !Number.isFinite(at)) continue;
      const current = merged[id];
      merged[id] = typeof current === 'number' ? Math.max(current, at) : at;
    }
  }
  return merged;
}

type Card = {id: string; due: number; interval: number};

function isCard(value: unknown): value is Card {
  return isMap(value) && typeof value.id === 'string' && typeof value.due === 'number' && typeof value.interval === 'number';
}

function mergeNote(local: string, remote: string): string {
  if (local === remote || local.includes(remote)) return local;
  if (remote.includes(local)) return remote;
  return `${local}\n\n${remote}`;
}

function mergeStudy(local: JsonMap, remote: JsonMap): JsonMap {
  const queue = [...new Set([
    ...(Array.isArray(local.queue) ? local.queue : []),
    ...(Array.isArray(remote.queue) ? remote.queue : []),
  ].filter((path) => typeof path === 'string'))];

  const notes: Record<string, string> = {};
  for (const source of [remote.notes, local.notes]) {
    if (!isMap(source)) continue;
    for (const [path, text] of Object.entries(source)) {
      if (typeof text !== 'string') continue;
      notes[path] = path in notes ? mergeNote(text, notes[path]) : text;
    }
  }

  const cards = new Map<string, Card>();
  for (const source of [remote.cards, local.cards]) {
    if (!Array.isArray(source)) continue;
    for (const card of source) {
      if (!isCard(card)) continue;
      const other = cards.get(card.id);
      const keep = !other || card.interval > other.interval
        || (card.interval === other.interval && card.due >= other.due);
      if (keep) cards.set(card.id, card);
    }
  }

  return {
    ...remote,
    ...local,
    version: 1,
    queue,
    notes,
    cards: [...cards.values()],
    dailyGoal: typeof local.dailyGoal === 'number' ? local.dailyGoal : remote.dailyGoal,
  };
}

export function mergeValues(key: SyncedKey, local: unknown, remote: unknown): unknown {
  if (local === undefined) return remote;
  if (remote === undefined) return local;
  switch (key) {
    case 'learn-ai-ml:read':
    case 'learn-ai-ml:path-outcomes':
    case 'learn-ai-ml:roadmap:units':
    case 'learn-ai-ml:roadmap:links':
      return latestTimes(local, remote);
    case 'learn-ai-ml:last-visited': {
      const localAt = isMap(local) && typeof local.at === 'number' ? local.at : -1;
      const remoteAt = isMap(remote) && typeof remote.at === 'number' ? remote.at : -1;
      return remoteAt > localAt ? remote : local;
    }
    case 'learn-ai-ml:study:v1':
      return isMap(local) && isMap(remote) ? mergeStudy(local, remote) : local;
    default:
      return local;
  }
}

export type Decision = {value: unknown; pull: boolean; push: boolean};

export function reconcile(key: SyncedKey, base: unknown, local: unknown, remote: unknown): Decision {
  if (remote === undefined) return {value: local, pull: false, push: local !== undefined};
  if (local === undefined) return {value: remote, pull: true, push: false};
  if (same(local, remote)) return {value: local, pull: false, push: false};
  if (base !== undefined && same(local, base)) return {value: remote, pull: true, push: false};
  if (base !== undefined && same(remote, base)) return {value: local, pull: false, push: true};
  const value = mergeValues(key, local, remote);
  return {value, pull: !same(value, local), push: !same(value, remote)};
}
