export const WORDS = ['gold', 'a', 'treasure', 'an', 'nothing', 'magic', 'his', 'a dragon'] as const;
export const PROBS = [0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.015, 0.005] as const;
export const LOGITS = PROBS.map((p) => Math.log(p));

export type Method = 'greedy' | 'random' | 'top-k' | 'top-p';

export const METHODS: Method[] = ['greedy', 'random', 'top-k', 'top-p'];

export function softmaxT(temperature: number): number[] {
  const z = LOGITS.map((l) => l / temperature);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

export type Decoded = {
  probs: number[];
  keep: boolean[];
  kept: number;
  mass: number;
  renorm: number[];
  cumulative: number[];
};

export function decode(method: Method, k: number, p: number, temperature: number): Decoded {
  const probs = softmaxT(temperature);
  const order = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a] || a - b);
  const cumulative: number[] = [];
  let run = 0;
  for (const i of order) {
    run += probs[i];
    cumulative[i] = run;
  }
  let count = order.length;
  if (method === 'greedy') count = 1;
  else if (method === 'top-k') count = Math.min(k, order.length);
  else if (method === 'top-p') {
    count = order.length;
    for (let j = 0; j < order.length; j++) {
      if (cumulative[order[j]] >= p - 1e-9) {
        count = j + 1;
        break;
      }
    }
  }
  const keep = probs.map(() => false);
  order.slice(0, count).forEach((i) => {
    keep[i] = true;
  });
  const mass = probs.reduce((a, v, i) => a + (keep[i] ? v : 0), 0);
  const renorm = probs.map((v, i) => (keep[i] ? v / mass : 0));
  return {probs, keep, kept: count, mass, renorm, cumulative};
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

export const SEED = 7;

export function drawCounts(renorm: number[], n: number, seed: number = SEED): {counts: number[]; last: number} {
  const rng = mulberry32(seed);
  const counts = renorm.map(() => 0);
  let last = -1;
  for (let d = 0; d < n; d++) {
    const u = rng();
    let acc = 0;
    let pick = renorm.length - 1;
    for (let i = 0; i < renorm.length; i++) {
      acc += renorm[i];
      if (u < acc && renorm[i] > 0) {
        pick = i;
        break;
      }
    }
    while (renorm[pick] === 0 && pick > 0) pick--;
    counts[pick]++;
    last = pick;
  }
  return {counts, last};
}
