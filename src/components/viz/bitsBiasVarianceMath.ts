export const X_TRAIN = [0.02, 0.1, 0.18, 0.27, 0.35, 0.44, 0.52, 0.61, 0.7, 0.79, 0.88, 0.97];
const NOISE = [0.12, -0.18, 0.15, -0.1, 0.2, -0.14, 0.09, -0.16, 0.13, -0.08, 0.17, -0.11];
export const Y_TRAIN = X_TRAIN.map((x, i) => Math.sin(2 * Math.PI * x) + NOISE[i]);
export const X_TEST = Array.from({length: 10}, (_, i) => 0.05 + (0.9 * i) / 9);
export const Y_TEST = X_TEST.map((x) => Math.sin(2 * Math.PI * x));

export function fitPoly(degree: number): number[] {
  const m = X_TRAIN.length;
  const n = degree + 1;
  const cols: number[][] = [];
  for (let j = 0; j < n; j += 1) cols.push(X_TRAIN.map((x) => (2 * x - 1) ** j));
  const q: number[][] = [];
  const r: number[][] = Array.from({length: n}, () => new Array(n).fill(0));
  for (let j = 0; j < n; j += 1) {
    const v = cols[j].slice();
    for (let i = 0; i < j; i += 1) {
      r[i][j] = q[i].reduce((a, b, k) => a + b * v[k], 0);
      for (let k = 0; k < m; k += 1) v[k] -= r[i][j] * q[i][k];
    }
    r[j][j] = Math.sqrt(v.reduce((a, b) => a + b * b, 0));
    q.push(v.map((b) => b / r[j][j]));
  }
  const qty = q.map((col) => col.reduce((a, b, k) => a + b * Y_TRAIN[k], 0));
  const c = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let s = qty[i];
    for (let j = i + 1; j < n; j += 1) s -= r[i][j] * c[j];
    c[i] = s / r[i][i];
  }
  return c;
}

export function evalPoly(c: number[], x: number): number {
  const t = 2 * x - 1;
  return c.reduce((a, b, j) => a + b * t ** j, 0);
}

export function rmse(c: number[], xs: number[], ys: number[]): number {
  return Math.sqrt(xs.reduce((a, x, i) => a + (evalPoly(c, x) - ys[i]) ** 2, 0) / xs.length);
}
