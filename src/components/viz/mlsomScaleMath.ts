export function messageMicros(alphaMicros: number, gbPerSec: number, bytes: number): number {
  return alphaMicros + (bytes / (gbPerSec * 1e9)) * 1e6;
}

export function crossoverBytes(alphaMicros: number, gbPerSec: number): number {
  return alphaMicros * 1e-6 * gbPerSec * 1e9;
}

export type TpuGen = {name: string; peakTops: number; gbPerSec: number; precision: string};

export const TPU_GENS: TpuGen[] = [
  {name: 'v1', peakTops: 92, gbPerSec: 34, precision: 'INT8'},
  {name: 'v2', peakTops: 45, gbPerSec: 600, precision: 'BF16'},
  {name: 'v3', peakTops: 123, gbPerSec: 900, precision: 'BF16'},
  {name: 'v4', peakTops: 275, gbPerSec: 1200, precision: 'BF16'},
  {name: 'v5p', peakTops: 459, gbPerSec: 2765, precision: 'BF16'},
  {name: 'v7', peakTops: 4614, gbPerSec: 7400, precision: 'FP8'},
  {name: '8i', peakTops: 10100, gbPerSec: 8601, precision: 'FP4'},
];

export function ridgePoint(g: TpuGen): number {
  return (g.peakTops * 1e12) / (g.gbPerSec * 1e9);
}

export function attainableTops(g: TpuGen, opsPerByte: number): number {
  return Math.min(g.peakTops, (opsPerByte * g.gbPerSec * 1e9) / 1e12);
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export type KnnPoint = {x: number; y: number; label: number; d: number};

export function knnPoints(n: number, seed: number, qx: number, qy: number): KnnPoint[] {
  const r = mulberry32(seed);
  return Array.from({length: n}, (_, i) => {
    const label = i % 2;
    const x = (label === 0 ? 2 : 5) + r() * 3;
    const y = (label === 0 ? 2 : 5) + r() * 3;
    return {x, y, label, d: (x - qx) ** 2 + (y - qy) ** 2};
  });
}

export function localTopK(points: KnnPoint[], workers: number, k: number): number[][] {
  const shards: number[][] = Array.from({length: workers}, () => []);
  points.forEach((_, i) => shards[i % workers].push(i));
  return shards.map((ids) => [...ids].sort((a, b) => points[a].d - points[b].d).slice(0, k));
}

export function mergeRounds(workers: number): number {
  return Math.ceil(Math.log2(Math.max(1, workers)));
}

export function knnSpeedup(n: number, workers: number): number {
  const steps = Math.ceil(n / workers) + mergeRounds(workers);
  return n / steps;
}
