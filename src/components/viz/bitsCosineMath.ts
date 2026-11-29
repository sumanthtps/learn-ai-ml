export type Vec = number[];

export const BITS_WORDS: Record<string, Vec> = {
  king: [0.9, 0.8, 0.1],
  queen: [0.85, 0.75, 0.2],
  banana: [0.05, 0.1, 0.95],
};

export const BITS_ONE_HOT_VOCAB = ['king', 'queen', 'banana'];

export type Partner = 'queen' | 'banana' | 'triple' | 'negative';

export const PARTNER_LABELS: Record<Partner, string> = {
  queen: 'queen',
  banana: 'banana',
  triple: '3 x king',
  negative: '-king',
};

export function dot(a: Vec, b: Vec): number {
  return a.reduce((sum, value, i) => sum + value * b[i], 0);
}

export function norm(a: Vec): number {
  return Math.sqrt(dot(a, a));
}

export function cosine(a: Vec, b: Vec): number {
  return dot(a, b) / (norm(a) * norm(b));
}

export function angleDegrees(cos: number): number {
  return (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
}

export function oneHot(word: string): Vec {
  return BITS_ONE_HOT_VOCAB.map((w) => (w === word ? 1 : 0));
}

export function scale(a: Vec, k: number): Vec {
  return a.map((v) => v * k);
}

export function vectorsFor(partner: Partner, representation: 'dense' | 'onehot'): {a: Vec; b: Vec} {
  const pick = (w: string) => (representation === 'dense' ? BITS_WORDS[w] : oneHot(w));
  const a = pick('king');
  if (partner === 'triple') return {a, b: scale(a, 3)};
  if (partner === 'negative') return {a, b: scale(a, -1)};
  return {a, b: pick(partner)};
}

export function compare(a: Vec, b: Vec) {
  const c = cosine(a, b);
  return {dot: dot(a, b), normA: norm(a), normB: norm(b), cosine: c, angle: angleDegrees(c)};
}
