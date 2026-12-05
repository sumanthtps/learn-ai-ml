export type Pooling = 'cls' | 'mean' | 'max';

export type PoolToken = {text: string; special: boolean; padding: boolean; vector: number[]};

export type Sentence = {id: string; label: string; tokens: PoolToken[]};

const special = (text: string, vector: number[]): PoolToken => ({text, special: true, padding: false, vector});
const word = (text: string, vector: number[]): PoolToken => ({text, special: false, padding: false, vector});

export const DIMS = 4;

export const SENTENCES: Sentence[] = [
  {
    id: 'today',
    label: 'today is saturday',
    tokens: [
      special('[CLS]', [0.5, 0.1, 0.2, 0.3]),
      word('today', [0.2, 0.1, 0.3, 0.4]),
      word('is', [0.1, 0.2, 0.4, 0.1]),
      word('saturday', [0.3, 0.3, 0.1, 0.2]),
      special('[SEP]', [0.1, 0.1, 0.1, 0.1]),
    ],
  },
  {
    id: 'tomorrow',
    label: 'tomorrow is sunday',
    tokens: [
      special('[CLS]', [0.4, 0.2, 0.2, 0.3]),
      word('tomorrow', [0.3, 0.2, 0.3, 0.3]),
      word('is', [0.1, 0.2, 0.4, 0.2]),
      word('sunday', [0.3, 0.2, 0.1, 0.3]),
      special('[SEP]', [0.1, 0.1, 0.1, 0.1]),
    ],
  },
  {
    id: 'invoice',
    label: 'invoice is overdue',
    tokens: [
      special('[CLS]', [0.1, 0.6, 0.1, 0.1]),
      word('invoice', [0.0, 0.5, 0.1, 0.0]),
      word('is', [0.1, 0.2, 0.4, 0.1]),
      word('overdue', [0.0, 0.4, 0.0, 0.1]),
      special('[SEP]', [0.1, 0.1, 0.1, 0.1]),
    ],
  },
];

export const PAD_TOKEN: PoolToken = {text: '[PAD]', special: true, padding: true, vector: [0, 0, 0, 0]};

export type Setup = {sentence: Sentence; includeSpecial: boolean; padCount: number};

export function tokensFor(setup: Setup): PoolToken[] {
  const pads = Array.from({length: setup.padCount}, () => PAD_TOKEN);
  return [...setup.sentence.tokens, ...pads];
}

export function isCounted(token: PoolToken, includeSpecial: boolean, maskPadding: boolean): boolean {
  if (token.padding) return !maskPadding;
  if (token.special) return includeSpecial;
  return true;
}

export function pool(
  tokens: PoolToken[],
  kind: Pooling,
  includeSpecial: boolean,
  maskPadding: boolean,
  upTo: number = tokens.length,
): number[] {
  if (kind === 'cls') return [...tokens[0].vector];
  const counted = tokens.slice(0, upTo).filter((t) => isCounted(t, includeSpecial, maskPadding));
  if (counted.length === 0) return new Array(DIMS).fill(0);
  if (kind === 'mean') {
    return Array.from({length: DIMS}, (_, d) => counted.reduce((sum, t) => sum + t.vector[d], 0) / counted.length);
  }
  return Array.from({length: DIMS}, (_, d) => Math.max(...counted.map((t) => t.vector[d])));
}

export function dot(a: number[], b: number[]): number {
  return a.reduce((sum, v, i) => sum + v * b[i], 0);
}

export function norm(a: number[]): number {
  return Math.sqrt(dot(a, a));
}

export function cosine(a: number[], b: number[]): number {
  const denominator = norm(a) * norm(b);
  return denominator === 0 ? 0 : dot(a, b) / denominator;
}

export function l2(a: number[], b: number[]): number {
  return Math.sqrt(a.reduce((sum, v, i) => sum + (v - b[i]) ** 2, 0));
}

export function countedTokens(tokens: PoolToken[], includeSpecial: boolean, maskPadding: boolean, upTo: number): number {
  return tokens.slice(0, upTo).filter((t) => isCounted(t, includeSpecial, maskPadding)).length;
}
