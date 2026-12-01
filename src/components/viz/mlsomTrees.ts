export const AMOUNTS = [10, 20, 25, 40, 50, 75];

export const PATTERNS: Record<string, number[]> = {
  a: [1, 1, 0, 1, 0, 0],
  b: [1, 1, 1, 0, 0, 0],
  c: [1, 0, 1, 0, 1, 0],
};

export function gini(positives: number, total: number): number {
  if (total === 0) return 0;
  const p = positives / total;
  return 1 - p * p - (1 - p) * (1 - p);
}

export type SplitInfo = {k: number; n1Left: number; n1Right: number; gl: number; gr: number; weighted: number};

export function splitAt(y: number[], k: number): SplitInfo {
  const n = y.length;
  const n1Left = y.slice(0, k).reduce((a, v) => a + v, 0);
  const n1Right = y.slice(k).reduce((a, v) => a + v, 0);
  const gl = gini(n1Left, k);
  const gr = gini(n1Right, n - k);
  return {k, n1Left, n1Right, gl, gr, weighted: (k / n) * gl + ((n - k) / n) * gr};
}

export function bestSplit(y: number[]): SplitInfo {
  let best = splitAt(y, 1);
  for (let k = 2; k < y.length; k += 1) {
    const cand = splitAt(y, k);
    if (cand.weighted < best.weighted - 1e-12) best = cand;
  }
  return best;
}

export function sumSquares(bins: number, hotShare: number): number {
  if (hotShare <= 0) return 1 / bins;
  return hotShare * hotShare + ((1 - hotShare) * (1 - hotShare)) / (bins - 1);
}

export function expectedCollidingPairs(threads: number, bins: number, hotShare: number): number {
  return ((threads * (threads - 1)) / 2) * sumSquares(bins, hotShare);
}
