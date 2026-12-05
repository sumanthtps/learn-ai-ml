export type Jitter = 'none' | 'equal' | 'full';

export const RETRY_CLIENTS = 100;
export const RETRY_SHOWN = 12;
export const RETRY_BUCKET = 0.1;

export function retryDelays(base: number, factor: number, attempts: number, cap: number): number[] {
  const out: number[] = [];
  for (let k = 1; k < attempts; k += 1) {
    out.push(Math.min(cap, base * factor ** (k - 1)));
  }
  return out;
}

export function worstWait(delays: number[]): number {
  return delays.reduce((a, b) => a + b, 0);
}

export function successProbability(pFail: number, attempts: number): number {
  return 1 - pFail ** attempts;
}

export function jitterMean(delay: number, jitter: Jitter): number {
  if (jitter === 'full') return delay / 2;
  if (jitter === 'equal') return (3 * delay) / 4;
  return delay;
}

export function expectedWait(pFail: number, delays: number[], jitter: Jitter): number {
  let total = 0;
  delays.forEach((d, i) => {
    total += pFail ** (i + 1) * jitterMean(d, jitter);
  });
  return total;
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

export function jittered(delay: number, jitter: Jitter, rnd: () => number): number {
  if (jitter === 'full') return rnd() * delay;
  if (jitter === 'equal') return delay / 2 + (rnd() * delay) / 2;
  return delay;
}

export function clientRetryTimes(delays: number[], jitter: Jitter, clients: number, seed: number): number[][] {
  const rnd = mulberry32(seed);
  const out: number[][] = [];
  for (let c = 0; c < clients; c += 1) {
    let t = 0;
    const times: number[] = [];
    delays.forEach((d) => {
      t += jittered(d, jitter, rnd);
      times.push(t);
    });
    out.push(times);
  }
  return out;
}

export function peakFirstRetry(times: number[][]): number {
  const counts = new Map<number, number>();
  let peak = 0;
  times.forEach((row) => {
    if (row.length === 0) return;
    const b = Math.floor(row[0] / RETRY_BUCKET + 1e-9);
    const n = (counts.get(b) ?? 0) + 1;
    counts.set(b, n);
    if (n > peak) peak = n;
  });
  return peak;
}
