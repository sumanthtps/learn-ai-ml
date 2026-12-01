export const MARK = '▁';
export const UNK = '[UNK]';

export const TOKENIZER_CORPUS = [
  'the cat sat on the mat',
  'the cat ate the rat',
  'a model reads tokens',
  'models read token ids',
  'the tokenizer splits the text into tokens',
  'tokenizers split text into pieces',
  'the model splits long words into pieces',
  'a cat reads the text',
];

export const TOKENIZER_SENTENCES = [
  'the cat sat on the mat',
  'the tokenizer splits rare words',
  'the model reads unseen tokenization',
  'नमस्ते world',
];

export const MAX_MERGES = 40;

export type Rule = [string, string];
export type Row = {name: string; tokens: string[]; fertility: number; charsPerToken: number; unknown: number};

type Word = {symbols: string[]; count: number};

export function wordCounts(corpus: string[]): Map<string, number> {
  const counts = new Map<string, number>();
  corpus.forEach((line) => line.split(' ').filter(Boolean).forEach((w) => counts.set(w, (counts.get(w) ?? 0) + 1)));
  return counts;
}

export function baseChars(corpus: string[]): Set<string> {
  const set = new Set<string>([MARK]);
  corpus.forEach((line) => Array.from(line).forEach((c) => set.add(c)));
  return set;
}

export function mergeSymbols(symbols: string[], a: string, b: string): string[] {
  const out: string[] = [];
  let i = 0;
  while (i < symbols.length) {
    if (i + 1 < symbols.length && symbols[i] === a && symbols[i + 1] === b) {
      out.push(a + b);
      i += 2;
    } else {
      out.push(symbols[i]);
      i += 1;
    }
  }
  return out;
}

export function trainBpe(corpus: string[], merges: number): Rule[] {
  let words: Word[] = Array.from(wordCounts(corpus)).map(([w, count]) => ({symbols: [MARK, ...Array.from(w)], count}));
  const rules: Rule[] = [];
  for (let step = 0; step < merges; step += 1) {
    const counts = new Map<string, number>();
    const order: Rule[] = [];
    words.forEach((word) => {
      for (let i = 0; i + 1 < word.symbols.length; i += 1) {
        const key = `${word.symbols[i]}\u0000${word.symbols[i + 1]}`;
        if (!counts.has(key)) order.push([word.symbols[i], word.symbols[i + 1]]);
        counts.set(key, (counts.get(key) ?? 0) + word.count);
      }
    });
    if (order.length === 0) break;
    let best = order[0];
    let bestCount = counts.get(`${best[0]}\u0000${best[1]}`) ?? 0;
    order.forEach((p) => {
      const c = counts.get(`${p[0]}\u0000${p[1]}`) ?? 0;
      if (c > bestCount) {
        best = p;
        bestCount = c;
      }
    });
    rules.push(best);
    words = words.map((w) => ({symbols: mergeSymbols(w.symbols, best[0], best[1]), count: w.count}));
  }
  return rules;
}

export function bpeTokens(text: string, rules: Rule[], chars: Set<string>): string[] {
  const out: string[] = [];
  text.split(' ').filter(Boolean).forEach((w) => {
    let symbols = [MARK, ...Array.from(w)].map((c) => (chars.has(c) ? c : UNK));
    rules.forEach(([a, b]) => {
      symbols = mergeSymbols(symbols, a, b);
    });
    out.push(...symbols);
  });
  return out;
}

export function charTokens(text: string, chars: Set<string>): string[] {
  return Array.from(text.split(' ').join(MARK)).map((c) => (chars.has(c) ? c : UNK));
}

export function wordTokens(text: string, vocab: Set<string>): string[] {
  return text.split(' ').filter(Boolean).map((w) => (vocab.has(w) ? w : UNK));
}

export function compare(text: string, merges: number, corpus: string[] = TOKENIZER_CORPUS): Row[] {
  const chars = baseChars(corpus);
  const vocab = new Set(wordCounts(corpus).keys());
  const rules = trainBpe(corpus, merges);
  const nWords = Math.max(1, text.split(' ').filter(Boolean).length);
  const length = Array.from(text).length;
  const make = (name: string, tokens: string[]): Row => ({
    name,
    tokens,
    fertility: tokens.length / nWords,
    charsPerToken: tokens.length === 0 ? 0 : length / tokens.length,
    unknown: tokens.filter((t) => t === UNK).length,
  });
  return [
    make('characters', charTokens(text, chars)),
    make('words', wordTokens(text, vocab)),
    make('bpe', bpeTokens(text, rules, chars)),
  ];
}

export function vocabSizes(merges: number, corpus: string[] = TOKENIZER_CORPUS): {characters: number; words: number; bpe: number} {
  const chars = baseChars(corpus).size;
  return {characters: chars + 1, words: wordCounts(corpus).size + 1, bpe: chars + 1 + trainBpe(corpus, merges).length};
}
