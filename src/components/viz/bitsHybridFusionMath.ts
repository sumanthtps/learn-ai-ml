export type Doc = {id: string; dense: number | null; sparse: number | null};

export const DOCS: readonly Doc[] = [
  {id: 'A', dense: 1, sparse: 2},
  {id: 'B', dense: 3, sparse: 1},
  {id: 'C', dense: 2, sparse: 5},
  {id: 'D', dense: 5, sparse: 3},
  {id: 'E', dense: 4, sparse: null},
  {id: 'F', dense: null, sparse: 4},
];

export const DEFAULTS = {k1: 1.5, b: 0.75, ratio: 12 / 50, freq: 2, rrfK: 60};

export function lengthNorm(b: number, ratio: number): number {
  return 1 - b + b * ratio;
}

export function tfPart(f: number, k1: number, b: number, ratio: number): number {
  return (f * (k1 + 1)) / (f + k1 * lengthNorm(b, ratio));
}

export function idf(n: number, df: number): number {
  return Math.log((n - df + 0.5) / (df + 0.5) + 1);
}

export function bm25Example(k1: number, b: number): number {
  return idf(1000, 300) * tfPart(2, k1, b, 12 / 50) + idf(1000, 400) * tfPart(3, k1, b, 12 / 50);
}

export function rrfTerm(rank: number | null, k: number): number {
  return rank === null ? 0 : 1 / (k + rank);
}

export type Fused = {id: string; dense: number; sparse: number; total: number; place: number};

export function fuse(k: number, useDense: boolean, useSparse: boolean): Fused[] {
  const rows = DOCS.map((d) => {
    const dense = useDense ? rrfTerm(d.dense, k) : 0;
    const sparse = useSparse ? rrfTerm(d.sparse, k) : 0;
    return {id: d.id, dense, sparse, total: dense + sparse, place: 0};
  });
  const sorted = [...rows].sort((a, b) => b.total - a.total || a.id.localeCompare(b.id));
  return rows.map((r) => ({
    ...r,
    place: 1 + sorted.filter((o) => o.total > r.total + 1e-12).length,
  }));
}

export function curve(k1: number, b: number, ratio: number, maxF: number): number[] {
  const out: number[] = [];
  for (let f = 0; f <= maxF; f++) out.push(f === 0 ? 0 : tfPart(f, k1, b, ratio));
  return out;
}
