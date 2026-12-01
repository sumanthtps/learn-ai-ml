export const DOC_TOKENS: number[] = [
  188, 113, 122, 236, 330, 95, 231, 266, 248, 333, 281, 362, 326, 115, 92, 149, 162, 109, 87, 308, 278, 268,
  131, 105, 252, 313, 99, 203, 153, 48, 19, 24, 25, 88, 96, 94, 262, 101, 74, 216, 197, 146, 159, 107,
  99, 67, 29, 25, 16, 24, 103, 154, 52, 32, 139, 196, 125, 68, 224, 59, 140, 126, 111, 96, 100, 102,
  86, 15, 67, 100, 93, 114, 113, 131, 214, 47, 99, 162, 110, 91, 88, 95, 86, 289, 178, 309, 19, 19,
  21, 21, 19, 24, 29, 27, 28, 27, 24, 21, 20, 25, 25, 20, 22, 22, 18, 30, 19, 21, 22, 29,
  25, 23, 23, 37, 26, 26, 32, 163, 150, 284, 62, 86, 140, 162, 137, 202, 137, 157, 219, 141, 98, 178,
  160, 146, 135, 96, 272, 266, 468, 291, 202, 413, 311, 391, 237, 213, 53, 123, 96, 86, 17, 29, 14, 17,
  100, 20, 39, 277, 265, 206, 251, 403, 342, 266, 106, 229, 57, 199, 284, 131, 243, 165, 25, 20, 158, 447,
  230, 173, 274, 338, 178, 241, 195, 387, 150, 313, 159, 116, 522, 436, 259, 92, 199, 59, 219, 186, 178, 229,
  268, 223, 186, 173, 222, 165, 120, 102, 274, 139, 213, 215, 169, 141, 82, 78, 94, 174, 186, 201, 165, 222,
  167, 132, 174, 93, 155, 122, 128, 44, 190, 74, 37, 24, 37, 90, 234, 264, 386, 225, 343, 74, 121, 67,
  146, 83, 91, 203, 156, 153, 193, 118, 94, 60, 165, 126, 144, 316, 71, 152, 212, 81, 171, 120, 219, 265,
  181, 278, 148, 89, 100, 144, 69, 205, 244, 97, 185, 257, 145, 356, 272, 16, 208, 201, 286, 221, 193, 188,
  163, 189, 167, 173, 60, 181, 170, 155, 76, 305, 138, 296, 44, 107, 201, 183, 302, 250, 259, 171, 72, 123,
  100, 221, 218, 265, 121, 238, 325, 115, 82, 299, 134, 402, 165, 160, 14, 228, 285, 236, 108, 157, 190, 136,
  252, 89, 232, 332, 114, 213, 143, 235, 176, 138, 90, 146, 160, 222, 275, 149, 135, 156, 70, 182, 127, 149,
  251, 323, 190, 308, 104, 68, 121, 69, 131, 174, 124, 160, 225, 126, 204, 124, 133, 155, 165, 316, 201, 122,
  185, 94, 192, 352, 89, 177, 403, 98, 214, 277, 65, 187, 159, 192, 211, 51, 264, 134, 84, 140, 86, 88,
  99, 159, 115, 166, 220, 369, 88, 139, 84, 75, 208, 370, 233, 347, 237, 253, 166, 106, 132, 319, 95, 159,
  330, 262, 208, 394, 77, 177, 69, 88, 90, 111, 87, 36, 25, 19, 43, 39, 82, 82, 113, 44, 108, 84,
  49, 62,
];

export const VOCAB = 40;
export const BLOCKS = [32, 64, 128, 256, 512, 1024, 2048];

export type PackStats = {
  block: number;
  docs: number;
  tokens: number;
  rowRows: number;
  rowSlots: number;
  padding: number;
  cut: number;
  kept: number;
  packedRows: number;
  packedSlots: number;
  dropped: number;
};

export function packStats(block: number, lengths: number[] = DOC_TOKENS): PackStats {
  const tokens = lengths.reduce((a, b) => a + b, 0);
  const padding = lengths.reduce((a, n) => a + Math.max(block - n, 0), 0);
  const cut = lengths.reduce((a, n) => a + Math.max(n - block, 0), 0);
  const packedRows = Math.floor(tokens / block);
  return {
    block,
    docs: lengths.length,
    tokens,
    rowRows: lengths.length,
    rowSlots: lengths.length * block,
    padding,
    cut,
    kept: tokens - cut,
    packedRows,
    packedSlots: packedRows * block,
    dropped: tokens % block,
  };
}

export function rng(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function zipf(v: number = VOCAB): number[] {
  const w = Array.from({length: v}, (_, i) => 1 / (i + 1));
  const s = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / s);
}

export function entropy(q: number[]): number {
  return -q.reduce((a, x) => a + x * Math.log(x), 0);
}

export function lrAt(step: number, steps: number, warmup: number, peak: number): number {
  if (step < warmup) return (peak * step) / warmup;
  return (peak * (steps - step)) / (steps - warmup);
}

function softmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

export type TrainPoint = {step: number; lr: number; batchLoss: number; trueLoss: number};

export function train(steps: number, warmup: number, peak: number, batch: number, seed = 7): TrainPoint[] {
  const q = zipf();
  const cdf: number[] = [];
  q.reduce((c, x) => {
    cdf.push(c + x);
    return c + x;
  }, 0);
  const next = rng(seed);
  const z = new Array<number>(VOCAB).fill(0);
  const out: TrainPoint[] = [];
  for (let s = 0; s < steps; s += 1) {
    const p = softmax(z);
    const counts = new Array<number>(VOCAB).fill(0);
    for (let b = 0; b < batch; b += 1) {
      const u = next();
      let k = 0;
      while (k < VOCAB - 1 && u > cdf[k]) k += 1;
      counts[k] += 1;
    }
    let batchLoss = 0;
    let trueLoss = 0;
    for (let i = 0; i < VOCAB; i += 1) {
      batchLoss -= (counts[i] * Math.log(p[i])) / batch;
      trueLoss -= q[i] * Math.log(p[i]);
    }
    const lr = lrAt(s, steps, warmup, peak);
    out.push({step: s, lr, batchLoss, trueLoss});
    for (let i = 0; i < VOCAB; i += 1) z[i] -= lr * (p[i] - counts[i] / batch);
  }
  return out;
}
