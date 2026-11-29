export const QUANT_WEIGHTS = [0.568123, -0.0008, 0.12, -0.31, 0.044, 0.9, -0.67, 0.0215];

export const QUANT_OUTLIER = 6;

export const QUANT_BITS = [16, 8, 6, 4, 3, 2];

export function floatRound(x: number, mantissaBits: number): number {
  if (x === 0) return 0;
  const e = Math.floor(Math.log2(Math.abs(x)));
  const step = 2 ** (e - mantissaBits);
  return Math.round(x / step) * step;
}

export function intRound(values: number[], bits: number, group: number): number[] {
  const qmax = 2 ** (bits - 1) - 1;
  const out: number[] = [];
  for (let i = 0; i < values.length; i += group) {
    const chunk = values.slice(i, i + group);
    const scale = Math.max(...chunk.map((v) => Math.abs(v))) / qmax;
    chunk.forEach((v) => {
      const q = Math.max(-qmax, Math.min(qmax, Math.round(v / scale)));
      out.push(q * scale);
    });
  }
  return out;
}

export function quantiseVector(values: number[], bits: number, group: number): number[] {
  if (bits === 16) return values.map((v) => floatRound(v, 10));
  return intRound(values, bits, group);
}

export function meanAbsError(a: number[], b: number[]): number {
  return a.reduce((acc, v, i) => acc + Math.abs(v - b[i]), 0) / a.length;
}

export function modelGigabytes(paramsBillion: number, bits: number): number {
  return (paramsBillion * bits) / 8;
}
