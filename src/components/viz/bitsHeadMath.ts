export const HEAD_TOKENS = ['brown', 'dog', 'fox', 'jumps', 'lazy', 'over'];

export const HEAD_E: number[][] = [
  [0.34, -0.18, -0.17],
  [0.92, 1.58, 1.3],
  [1.28, -0.2, -0.16],
  [-0.4, 0.97, -1.15],
  [-1.16, 0.33, -0.63],
  [-2.84, -0.78, -1.41],
];

export function headLogits(h: number[], E: number[][] = HEAD_E): number[] {
  return E.map((row) => row.reduce((acc, v, i) => acc + v * h[i], 0));
}

export function softmax(logits: number[], temperature = 1): number[] {
  const scaled = logits.map((u) => u / temperature);
  const m = Math.max(...scaled);
  const ex = scaled.map((u) => Math.exp(u - m));
  const z = ex.reduce((a, b) => a + b, 0);
  return ex.map((e) => e / z);
}

export function headParams(vocab: number, d: number, tied: boolean): number {
  return vocab * d * (tied ? 1 : 2);
}
