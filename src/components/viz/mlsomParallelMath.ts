import {mulberry32} from './mlsomScaleMath';

export const BYTES: Record<string, number> = {FP64: 8, FP32: 4, FP16: 2};

export function kernelBytes(n: number, bytesPerValue: number): number {
  return n * n * bytesPerValue;
}

export function gpusForBytes(bytes: number, gpuBytes: number): number {
  return Math.ceil(bytes / gpuBytes);
}

export function partitionBytes(n: number, parts: number, bytesPerValue: number): number {
  const m = n / parts;
  return m * m * bytesPerValue;
}

export function randomFeatureBytes(n: number, features: number, bytesPerValue: number): number {
  return n * features * bytesPerValue;
}

export function formatBytes(b: number): string {
  if (b >= 1e12) return `${(b / 1e12).toFixed(b >= 1e14 ? 0 : 1)} TB`;
  if (b >= 1e9) return `${(b / 1e9).toFixed(b >= 1e11 ? 0 : 1)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(1)} MB`;
  return `${(b / 1e3).toFixed(1)} KB`;
}

export function gdPath(eta: number, steps: number, theta0 = 1): number[] {
  const out = [theta0];
  for (let i = 0; i < steps; i += 1) out.push(out[i] * (1 - 2 * eta));
  return out;
}

export function ringSeconds(workers: number, bytes: number, gbPerSec: number): number {
  return (2 * (workers - 1) * bytes) / (workers * gbPerSec * 1e9);
}

export function psSeconds(workers: number, shards: number, bytes: number, gbPerSec: number): number {
  return (2 * workers * bytes) / (shards * gbPerSec * 1e9);
}

export function stepsRatio(batch: number, noise: number): number {
  return 1 + noise / batch;
}

export function samplesRatio(batch: number, noise: number): number {
  return 1 + batch / noise;
}

export function workerTimes(workers: number, slowFactor: number): number[] {
  return Array.from({length: workers}, (_, i) => (i === workers - 1 ? slowFactor : 1));
}

export function syncRate(times: number[]): number {
  return times.length / Math.max(...times);
}

export function asyncRate(times: number[]): number {
  return times.reduce((acc, t) => acc + 1 / t, 0);
}

export type KPoint = {x: number; y: number};

export function makePoints(seed: number, perBlob: number): KPoint[] {
  const rnd = mulberry32(seed);
  const centres = [
    [2, 2], [7, 2], [12, 3], [3, 7], [8, 8], [13, 8], [2, 12], [9, 13],
  ];
  const pts: KPoint[] = [];
  centres.forEach(([cx, cy]) => {
    for (let i = 0; i < perBlob; i += 1) {
      const a = rnd() * Math.PI * 2;
      const r = Math.sqrt(rnd()) * 1.6;
      pts.push({x: cx + Math.cos(a) * r, y: cy + Math.sin(a) * r});
    }
  });
  return pts;
}

export function initialCentroids(points: KPoint[], k: number, seed: number): KPoint[] {
  const rnd = mulberry32(seed);
  const used = new Set<number>();
  const out: KPoint[] = [];
  while (out.length < k) {
    const i = Math.floor(rnd() * points.length);
    if (!used.has(i)) {
      used.add(i);
      out.push({...points[i]});
    }
  }
  return out;
}

const dist = (a: KPoint, b: KPoint) => Math.hypot(a.x - b.x, a.y - b.y);

export type LloydStep = {labels: number[]; centroids: KPoint[]; evaluated: number; skipped: number; inertia: number};

export function lloydStep(points: KPoint[], centroids: KPoint[], prune: boolean, prev: number[] | null): LloydStep {
  const k = centroids.length;
  const between = centroids.map((c) => centroids.map((d) => dist(c, d)));
  const safety = between.map((row, i) => Math.min(...row.filter((_, j) => j !== i)) / 2);
  let evaluated = 0;
  let skipped = 0;
  const labels = points.map((p, idx) => {
    const start = prune && prev ? prev[idx] : 0;
    let best = start;
    let bestD = dist(p, centroids[start]);
    evaluated += 1;
    if (prune && prev && bestD <= safety[start]) {
      skipped += k - 1;
      return best;
    }
    for (let j = 0; j < k; j += 1) {
      if (j === start) continue;
      if (prune && between[best][j] >= 2 * bestD) {
        skipped += 1;
        continue;
      }
      evaluated += 1;
      const d = dist(p, centroids[j]);
      if (d < bestD) {
        bestD = d;
        best = j;
      }
    }
    return best;
  });
  const next = centroids.map((c, j) => {
    const mine = points.filter((_, i) => labels[i] === j);
    if (!mine.length) return c;
    return {x: mine.reduce((a, q) => a + q.x, 0) / mine.length, y: mine.reduce((a, q) => a + q.y, 0) / mine.length};
  });
  const inertia = points.reduce((a, q, i) => a + dist(q, centroids[labels[i]]) ** 2, 0);
  return {labels, centroids: next, evaluated, skipped, inertia};
}
