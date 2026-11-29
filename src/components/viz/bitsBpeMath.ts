export type Word = {symbols: string[]; count: number};
export type PairCount = {a: string; b: string; count: number};
export type MergeStep = {ranked: PairCount[]; merged: PairCount; words: Word[]; vocab: string[]};

export const BPE_CORPUS: [string, number][] = [
  ['hug', 10],
  ['pug', 5],
  ['pun', 12],
  ['bun', 4],
  ['hugs', 5],
];

export const TEST_WORDS = ['bug', 'hugs', 'mug'];

export function startWords(): Word[] {
  return BPE_CORPUS.map(([w, n]) => ({symbols: w.split(''), count: n}));
}

export function startVocab(): string[] {
  const set = new Set<string>();
  BPE_CORPUS.forEach(([w]) => w.split('').forEach((ch) => set.add(ch)));
  return Array.from(set).sort();
}

export function countPairs(words: Word[]): PairCount[] {
  const order: string[] = [];
  const counts = new Map<string, PairCount>();
  for (const word of words) {
    for (let i = 0; i + 1 < word.symbols.length; i += 1) {
      const a = word.symbols[i];
      const b = word.symbols[i + 1];
      const key = `${a}\u0000${b}`;
      const found = counts.get(key);
      if (found) {
        found.count += word.count;
      } else {
        counts.set(key, {a, b, count: word.count});
        order.push(key);
      }
    }
  }
  const list = order.map((k) => counts.get(k) as PairCount);
  return list
    .map((p, i) => ({p, i}))
    .sort((x, y) => y.p.count - x.p.count || x.i - y.i)
    .map(({p}) => ({...p}));
}

export function mergeWords(words: Word[], a: string, b: string): Word[] {
  return words.map((word) => {
    const out: string[] = [];
    let i = 0;
    while (i < word.symbols.length) {
      if (i + 1 < word.symbols.length && word.symbols[i] === a && word.symbols[i + 1] === b) {
        out.push(a + b);
        i += 2;
      } else {
        out.push(word.symbols[i]);
        i += 1;
      }
    }
    return {symbols: out, count: word.count};
  });
}

export function trainBpe(minFrequency: number, maxMerges = 50): MergeStep[] {
  let words = startWords();
  const vocab = startVocab();
  const steps: MergeStep[] = [];
  while (steps.length < maxMerges) {
    const ranked = countPairs(words);
    if (ranked.length === 0 || ranked[0].count < minFrequency) break;
    const best = ranked[0];
    words = mergeWords(words, best.a, best.b);
    vocab.push(best.a + best.b);
    steps.push({ranked: ranked.slice(0, 4), merged: best, words, vocab: [...vocab]});
  }
  return steps;
}

export function segment(text: string, rules: PairCount[], vocab: string[]): string[] {
  let pieces = text.split('');
  for (const rule of rules) {
    const next: string[] = [];
    let i = 0;
    while (i < pieces.length) {
      if (i + 1 < pieces.length && pieces[i] === rule.a && pieces[i + 1] === rule.b) {
        next.push(rule.a + rule.b);
        i += 2;
      } else {
        next.push(pieces[i]);
        i += 1;
      }
    }
    pieces = next;
  }
  return pieces.map((p) => (vocab.includes(p) ? p : '[UNK]'));
}
