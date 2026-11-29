export type NextCounts = [string, number][];

export function distribution(counts: NextCounts, temperature: number): number[] {
  const weights = counts.map(([, c]) => Math.pow(c, 1 / temperature));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / total);
}

export function greedyIndex(probs: number[]): number {
  let best = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[best]) best = i;
  }
  return best;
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

export function sampleIndex(probs: number[], u: number): number {
  let acc = 0;
  for (let i = 0; i < probs.length; i += 1) {
    acc += probs[i];
    if (u < acc) return i;
  }
  return probs.length - 1;
}

export function drawCounts(probs: number[], draws: number, seed: number): number[] {
  const rng = mulberry32(seed);
  const out = probs.map(() => 0);
  for (let i = 0; i < draws; i += 1) out[sampleIndex(probs, rng())] += 1;
  return out;
}

export function generate(
  table: Map<string, NextCounts>,
  mode: 'greedy' | 'sample',
  temperature: number,
  seed: number,
  maxLen = 20,
): string {
  const rng = mulberry32(seed);
  const out: string[] = [];
  let prev = '<s>';
  while (out.length < maxLen) {
    const counts = table.get(prev);
    if (!counts) break;
    const probs = distribution(counts, temperature);
    const i = mode === 'greedy' ? greedyIndex(probs) : sampleIndex(probs, rng());
    prev = counts[i][0];
    if (prev === '</s>') break;
    out.push(prev);
  }
  return out.join(' ');
}
