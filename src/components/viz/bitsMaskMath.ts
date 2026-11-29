export type MaskKind = 'bidirectional' | 'causal' | 'cross' | 'triu';

export const BITS_SRC = ['the', 'cat', 'sat', 'down'];
export const BITS_TGT = ['le', 'chat', 'assis'];

export const BITS_Q: number[][] = [[1, 0], [0, 1], [1, 1], [0.5, -0.5]];

export function buildMask(kind: MaskKind, n: number, m: number): boolean[][] {
  if (kind === 'cross') return Array.from({length: m}, () => Array.from({length: n}, () => true));
  return Array.from({length: n}, (_, i) =>
    Array.from({length: n}, (_, j) => {
      if (kind === 'bidirectional') return true;
      if (kind === 'causal') return j <= i;
      return j >= i;
    }),
  );
}

export function visiblePairs(mask: boolean[][]): number {
  return mask.reduce((sum, row) => sum + row.filter(Boolean).length, 0);
}

export function scores(q: number[][], k: number[][]): number[][] {
  const d = q[0].length;
  return q.map((qi) => k.map((kj) => qi.reduce((s, v, t) => s + v * kj[t], 0) / Math.sqrt(d)));
}

export function maskedSoftmax(row: number[], visible: boolean[]): number[] {
  const kept = row.map((v, j) => (visible[j] ? v : -Infinity));
  const top = Math.max(...kept);
  const ex = kept.map((v) => (v === -Infinity ? 0 : Math.exp(v - top)));
  const total = ex.reduce((a, b) => a + b, 0);
  return ex.map((e) => e / total);
}
