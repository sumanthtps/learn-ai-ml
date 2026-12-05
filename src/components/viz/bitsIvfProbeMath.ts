export type Pt = [number, number];

export const SLIDE_POINTS: Pt[] = [
  [1.0, 1.2],
  [1.5, 0.8],
  [5.0, 5.1],
  [4.8, 5.4],
  [9.0, 1.0],
  [8.7, 1.3],
];

export const SLIDE_CENTROIDS: Pt[] = [
  [1.25, 1.0],
  [4.9, 5.25],
  [8.85, 1.15],
];

export {BIG_POINTS, BIG_QUERIES} from './bitsIvfProbeData';

const d2 = (a: Pt, b: Pt) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

export function nearestOrder(items: Pt[], q: Pt): number[] {
  return items
    .map((p, i) => ({i, d: d2(p, q)}))
    .sort((a, b) => a.d - b.d || a.i - b.i)
    .map((o) => o.i);
}

export function assign(points: Pt[], cents: Pt[]): number[] {
  return points.map((p) => nearestOrder(cents, p)[0]);
}

export function kmeans(points: Pt[], k: number, iters = 25): {cents: Pt[]; labels: number[]} {
  const cents: Pt[] = [points[0]];
  while (cents.length < k) {
    let best = 0;
    let bestD = -1;
    points.forEach((p, i) => {
      const dmin = Math.min(...cents.map((c) => d2(p, c)));
      if (dmin > bestD) {
        bestD = dmin;
        best = i;
      }
    });
    cents.push(points[best]);
  }
  let c = cents.map((p) => [p[0], p[1]] as Pt);
  for (let it = 0; it < iters; it++) {
    const lab = assign(points, c);
    c = c.map((old, j) => {
      const m = points.filter((_, i) => lab[i] === j);
      if (m.length === 0) return old;
      return [m.reduce((s, p) => s + p[0], 0) / m.length, m.reduce((s, p) => s + p[1], 0) / m.length] as Pt;
    });
  }
  return {cents: c, labels: assign(points, c)};
}

export type IvfResult = {
  probed: number[];
  scanned: number[];
  found: number[];
  truth: number[];
  distanceComputations: number;
  centroidDistances: number[];
};

export function ivfSearch(points: Pt[], cents: Pt[], labels: number[], q: Pt, nprobe: number, k: number): IvfResult {
  const probed = nearestOrder(cents, q).slice(0, nprobe);
  const scanned = points.map((_, i) => i).filter((i) => probed.includes(labels[i]));
  const rank = (ids: number[]) =>
    ids
      .map((i) => ({i, d: d2(points[i], q)}))
      .sort((a, b) => a.d - b.d || a.i - b.i)
      .slice(0, k)
      .map((o) => o.i);
  return {
    probed,
    scanned,
    found: rank(scanned),
    truth: rank(points.map((_, i) => i)),
    distanceComputations: cents.length + scanned.length,
    centroidDistances: cents.map((c) => Math.sqrt(d2(c, q))),
  };
}

export function recallAt(points: Pt[], cents: Pt[], labels: number[], queries: Pt[], nprobe: number, k: number) {
  let hit = 0;
  let scanned = 0;
  for (const q of queries) {
    const r = ivfSearch(points, cents, labels, q, nprobe, k);
    hit += r.found.filter((i) => r.truth.includes(i)).length;
    scanned += r.scanned.length;
  }
  return {recall: hit / (k * queries.length), scanned: scanned / queries.length};
}
