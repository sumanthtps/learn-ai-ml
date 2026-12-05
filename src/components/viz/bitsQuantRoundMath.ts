export type QuantMethod = 'symmetric' | 'asymmetric';

export type QuantSet = {name: string; values: number[]};

export const QR_SETS: QuantSet[] = [
  {name: 'slide vector (both signs)', values: [5.47, 3.08, -7.59, 0, -1.95, -4.57, 10.8]},
  {name: 'one-sided, after ReLU', values: [0, 0.15, 0.4, 0.7, 1.0, 1.3, 1.8, 2.2, 3.1, 4.0]},
  {name: 'one outlier of 12', values: [0.3, -0.8, 1.1, -0.2, 0.6, -1.4, 0.9, -0.5, 1.7, 12.0]},
];

export const QR_BITS = [8, 6, 4, 3];

export function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const diff = x - f;
  if (diff < 0.5) return f;
  if (diff > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

export type QuantResult = {
  scale: number;
  zero: number;
  lo: number;
  hi: number;
  qmin: number;
  qmax: number;
  scaled: number[];
  codes: number[];
  rebuilt: number[];
  clipped: boolean[];
};

export function quantiseRound(values: number[], bits: number, method: QuantMethod, keep: number): QuantResult {
  const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
  if (method === 'symmetric') {
    const alpha = keep * Math.max(...values.map((v) => Math.abs(v)));
    const qmax = 2 ** (bits - 1) - 1;
    const scale = qmax / alpha;
    const scaled = values.map((v) => scale * v);
    const rounded = scaled.map(roundHalfEven);
    const codes = rounded.map((q) => clamp(q, -qmax, qmax));
    return {
      scale,
      zero: 0,
      lo: -alpha,
      hi: alpha,
      qmin: -qmax,
      qmax,
      scaled,
      codes,
      rebuilt: codes.map((q) => q / scale),
      clipped: rounded.map((q, i) => q !== codes[i]),
    };
  }
  const beta = keep * Math.min(...values);
  const alpha = keep * Math.max(...values);
  const qmin = -(2 ** (bits - 1));
  const qmax = 2 ** (bits - 1) - 1;
  const scale = (2 ** bits - 1) / (alpha - beta);
  const zero = roundHalfEven(-scale * beta) - 2 ** (bits - 1);
  const scaled = values.map((v) => scale * v + zero);
  const rounded = scaled.map(roundHalfEven);
  const codes = rounded.map((q) => clamp(q, qmin, qmax));
  return {
    scale,
    zero,
    lo: beta,
    hi: alpha,
    qmin,
    qmax,
    scaled,
    codes,
    rebuilt: codes.map((q) => (q - zero) / scale),
    clipped: rounded.map((q, i) => q !== codes[i]),
  };
}

export function meanAbsError(a: number[], b: number[]): number {
  return a.reduce((acc, v, i) => acc + Math.abs(v - b[i]), 0) / a.length;
}

export function maxAbsError(a: number[], b: number[]): number {
  return Math.max(...a.map((v, i) => Math.abs(v - b[i])));
}

export function levelsUsed(codes: number[]): number {
  return new Set(codes).size;
}

export function levelGrid(r: QuantResult): number[] {
  const out: number[] = [];
  for (let q = r.qmin; q <= r.qmax; q += 1) out.push((q - r.zero) / r.scale);
  return out;
}

export function unclippedError(values: number[], r: QuantResult): number {
  const idx = values.map((_, i) => i).filter((i) => !r.clipped[i]);
  if (idx.length === 0) return 0;
  return idx.reduce((acc, i) => acc + Math.abs(values[i] - r.rebuilt[i]), 0) / idx.length;
}
