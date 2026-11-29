export type MemoryItem = {
  time: string;
  text: string;
  hoursAgo: number;
  importance: number;
  vector: number[];
};

export const MEMORY_STREAM: MemoryItem[] = [
  {time: '07:00', text: 'Woke up and brewed coffee', hoursAgo: 11, importance: 1, vector: [0, 0.1, 0.9, 0.2]},
  {time: '09:30', text: 'Discussed the election with Maria', hoursAgo: 8.5, importance: 8, vector: [0.9, 0.3, 0, 0]},
  {time: '11:00', text: 'Reviewed the grocery list', hoursAgo: 7, importance: 2, vector: [0, 0.2, 0.5, 0.8]},
  {time: '14:00', text: 'Maria mentioned a Friday town hall', hoursAgo: 4, importance: 7, vector: [0.5, 0.9, 0, 0]},
];

export const QUERY_VECTOR = [0.4, 0.8, 0.1, 0.2];

export function cosine(a: number[], b: number[]): number {
  const dot = a.reduce((acc, v, i) => acc + v * b[i], 0);
  const na = Math.sqrt(a.reduce((acc, v) => acc + v * v, 0));
  const nb = Math.sqrt(b.reduce((acc, v) => acc + v * v, 0));
  return dot / (na * nb);
}

export function minMax(values: number[]): number[] {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo;
  return values.map((v) => (span === 0 ? 0 : (v - lo) / span));
}

export type Scored = {
  recency: number;
  importance: number;
  relevance: number;
  score: number;
};

export function scoreMemories(
  items: MemoryItem[],
  query: number[],
  decay: number,
  weights: [number, number, number],
  scaling: 'minmax' | 'raw',
): Scored[] {
  const rec = items.map((m) => Math.pow(decay, m.hoursAgo));
  const imp = items.map((m) => m.importance);
  const rel = items.map((m) => cosine(m.vector, query));
  const r = scaling === 'minmax' ? minMax(rec) : rec;
  const i = scaling === 'minmax' ? minMax(imp) : imp.map((v) => v / 10);
  const c = scaling === 'minmax' ? minMax(rel) : rel;
  return items.map((_, k) => ({
    recency: r[k],
    importance: i[k],
    relevance: c[k],
    score: weights[0] * r[k] + weights[1] * i[k] + weights[2] * c[k],
  }));
}

export function rankOrder(scored: Scored[]): number[] {
  return scored
    .map((s, k) => [s.score, k] as [number, number])
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .map((p) => p[1]);
}
