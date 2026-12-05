export const VOCAB = ['floor', 'mat', 'rug', 'lawn'] as const;
export const TARGET = [0.5, 0.3, 0.15, 0.05] as const;
export const DRAFT = [0.2, 0.5, 0.3, 0] as const;

export const POS1 = {word: 'the', p: 0.6, q: 0.5};
export const POS3 = {word: 'on', p: 0.9, q: 0.8};

export type Status = 'keep' | 'reject' | 'discarded';

export type Position = {
  word: string;
  p: number;
  q: number;
  rejectProb: number;
  coin: boolean;
  status: Status;
};

export function rejectProbability(p: number, q: number): number {
  return q <= p ? 0 : 1 - p / q;
}

export function residual(p: readonly number[], q: readonly number[]) {
  const diff = p.map((v, i) => Math.max(0, v - q[i]));
  const z = diff.reduce((a, b) => a + b, 0);
  return {diff, z, adjusted: diff.map((v) => v / z)};
}

export function pickFromCdf(dist: readonly number[], v: number): number {
  let acc = 0;
  for (let i = 0; i < dist.length; i++) {
    acc += dist[i];
    if (v < acc - 1e-12) return i;
  }
  return dist.length - 1;
}

export type Iteration = {
  positions: Position[];
  accepted: number;
  rejectedAt: number;
  replacement: string | null;
  emitted: string[];
  bonus: boolean;
  adjusted: number[];
  z: number;
};

export function runIteration(drafted2: number, u: number, v: number): Iteration {
  const p2 = TARGET[drafted2];
  const q2 = DRAFT[drafted2];
  const raw = [
    {word: POS1.word, p: POS1.p, q: POS1.q},
    {word: VOCAB[drafted2] as string, p: p2, q: q2},
    {word: POS3.word, p: POS3.p, q: POS3.q},
  ];
  const positions: Position[] = [];
  const emitted: string[] = [];
  let rejectedAt = -1;
  let replacement: string | null = null;
  const res = residual(TARGET, DRAFT);
  raw.forEach((r, i) => {
    const rp = rejectProbability(r.p, r.q);
    const coin = rp > 0;
    if (rejectedAt >= 0) {
      positions.push({...r, rejectProb: rp, coin, status: 'discarded'});
      return;
    }
    const rejected = coin && u < rp;
    if (rejected) {
      rejectedAt = i;
      replacement = VOCAB[pickFromCdf(res.adjusted, v)];
      emitted.push(replacement);
      positions.push({...r, rejectProb: rp, coin, status: 'reject'});
    } else {
      emitted.push(r.word);
      positions.push({...r, rejectProb: rp, coin, status: 'keep'});
    }
  });
  const bonus = rejectedAt < 0;
  if (bonus) emitted.push('(bonus token from the target)');
  const accepted = rejectedAt < 0 ? raw.length : rejectedAt;
  return {positions, accepted, rejectedAt, replacement, emitted, bonus, adjusted: res.adjusted, z: res.z};
}

export function tokensPerPass(alpha: number, k: number): number {
  return (1 - Math.pow(alpha, k + 1)) / (1 - alpha);
}

export function targetPasses(tokens: number, alpha: number, k: number): number {
  return tokens / tokensPerPass(alpha, k);
}

export function timeSpeedup(alpha: number, k: number, c: number): number {
  return tokensPerPass(alpha, k) / (1 + c * k);
}
