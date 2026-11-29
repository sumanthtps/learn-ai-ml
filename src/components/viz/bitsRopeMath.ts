export const Q: [number, number] = [1.0, 0.5];
export const K: [number, number] = [0.8, 0.6];

export function rotate(v: [number, number], angle: number): [number, number] {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [c * v[0] - s * v[1], s * v[0] + c * v[1]];
}

export function dot(a: [number, number], b: [number, number]): number {
  return a[0] * b[0] + a[1] * b[1];
}

export function plainScore(): number {
  return dot(Q, K);
}

export function ropeScore(m: number, n: number, theta: number): number {
  return dot(rotate(Q, m * theta), rotate(K, n * theta));
}

export function absoluteScore(m: number, n: number, theta: number): number {
  const pm: [number, number] = [0.5 * Math.cos(m * theta), 0.5 * Math.sin(m * theta)];
  const pn: [number, number] = [0.5 * Math.cos(n * theta), 0.5 * Math.sin(n * theta)];
  return dot([Q[0] + pm[0], Q[1] + pm[1]], [K[0] + pn[0], K[1] + pn[1]]);
}

export const PAIRS = 4;
export const DIM = 8;

export function pairTheta(i: number): number {
  return Math.pow(10000, (-2 * i) / DIM);
}

export function samePairs(m: number, n: number, maxPos: number): [number, number][] {
  const d = n - m;
  const out: [number, number][] = [];
  for (let a = 0; a <= maxPos; a++) {
    const b = a + d;
    if (b >= 0 && b <= maxPos) out.push([a, b]);
  }
  return out;
}
