import {TEST, TRAIN, VAL} from './bitsGepaData';

export type Intent = 'billing' | 'technical' | 'account' | 'cancellation' | 'general';
export type SeedId = 'strong' | 'weak';
export type Rule = {word: string; intent: string};

export const SEED_TEXT = 'Classify the customer message into the correct intent.';

const KEYWORDS: Record<string, string[]> = {
  billing: ['charge', 'billed', 'payment', 'money', 'deducted', 'card', 'paid', 'invoice'],
  technical: ['crash', 'error', 'app', 'website', 'screen', 'freez', 'load', 'server', 'timing'],
  account: ['account', 'password', 'log into', 'sign in', 'email', 'credentials', 'profile'],
  cancellation: ['cancel', 'terminate', 'stop', 'close'],
};

const PRIORITY = ['account', 'billing', 'technical', 'cancellation'];

const STOP = new Set(
  'the a an i my me to of for is it do you your can how what when where why with and or on in at after this that not but still have has was are'.split(' '),
);

export const SEEDS: {id: SeedId; label: string; known: string[]}[] = [
  {id: 'strong', label: 'Strong seed (knows all four keyword groups)', known: PRIORITY},
  {id: 'weak', label: 'Weak seed (knows billing and technical only)', known: ['billing', 'technical']},
];

export function baseGuess(text: string, known: string[]): string {
  const low = text.toLowerCase();
  let best = known[0];
  let bestHits = -1;
  let bestRank = 99;
  known.forEach((k) => {
    const hits = KEYWORDS[k].filter((w) => low.includes(w)).length;
    const rank = PRIORITY.indexOf(k);
    if (hits > bestHits || (hits === bestHits && rank < bestRank)) {
      best = k;
      bestHits = hits;
      bestRank = rank;
    }
  });
  return bestHits > 0 ? best : 'general';
}

export function classify(rules: Rule[], text: string, known: string[]): string {
  const low = text.toLowerCase();
  for (const r of rules) {
    if (low.includes(r.word)) return r.intent;
  }
  return baseGuess(text, known);
}

export function ruleText(r: Rule): string {
  return `Rule: if the message contains "${r.word}" answer ${r.intent}.`;
}

export function writeRules(current: Rule[], failures: [string, string][]): Rule[] {
  const added: Rule[] = [];
  failures.forEach(([text, gold]) => {
    const words = (text.toLowerCase().match(/[a-z]+/g) ?? []).filter((w) => !STOP.has(w) && w.length > 3);
    if (words.length === 0) return;
    let longest = words[0];
    words.forEach((w) => {
      if (w.length > longest.length) longest = w;
    });
    const exists = [...current, ...added].some((r) => r.word === longest && r.intent === gold);
    if (!exists) added.push({word: longest, intent: gold});
  });
  return [...current, ...added];
}

function hit(rules: Rule[], row: [string, string], known: string[]): number {
  return classify(rules, row[0], known) === row[1] ? 1 : 0;
}

export function coverage(vals: number[][]): number[] {
  const n = vals[0].length;
  const best = Array.from({length: n}, (_, j) => Math.max(...vals.map((v) => v[j])));
  return vals.map((v) => v.filter((x, j) => x === best[j]).length);
}

function nextState(state: number): number {
  return (Math.imul(state, 1664525) + 1013904223) >>> 0;
}

export type Decision = 'skip' | 'reject' | 'accept';

export type Step = {
  step: number;
  parent: number;
  oldScore: number;
  newScore: number | null;
  decision: Decision;
  child: number | null;
  valScore: number | null;
  callsAfter: number;
  failures: [string, string][];
  added: Rule[];
};

export type Candidate = {rules: Rule[]; val: number[]; born: number};

export type RunResult = {
  pool: Candidate[];
  steps: Step[];
  calls: number;
  size: number;
};

export function runLoop(seedId: SeedId, budget: number, size: number, seed: number): RunResult {
  const known = SEEDS.find((s) => s.id === seedId)!.known;
  const pool: Candidate[] = [{rules: [], val: VAL.map((r) => hit([], r, known)), born: 0}];
  const steps: Step[] = [];
  let calls = VAL.length;
  let state = seed;
  let step = 0;
  while (calls < budget) {
    step += 1;
    state = nextState(state);
    const weights = coverage(pool.map((c) => c.val));
    const total = weights.reduce((a, b) => a + b, 0);
    const target = (state / 2 ** 32) * total;
    let run = 0;
    let parent = weights.length - 1;
    for (let i = 0; i < weights.length; i += 1) {
      run += weights[i];
      if (target < run) {
        parent = i;
        break;
      }
    }
    const batch = Array.from({length: size}, (_, k) => TRAIN[(size * (step - 1) + k) % TRAIN.length]);
    const old = batch.map((r) => hit(pool[parent].rules, r, known));
    calls += size;
    const oldScore = old.reduce((a, b) => a + b, 0);
    if (oldScore === size) {
      steps.push({step, parent, oldScore, newScore: null, decision: 'skip', child: null, valScore: null, callsAfter: calls, failures: [], added: []});
      continue;
    }
    const failures = batch.filter((_, i) => !old[i]) as [string, string][];
    const childRules = writeRules(pool[parent].rules, failures);
    const added = childRules.slice(pool[parent].rules.length);
    const newScore = batch.map((r) => hit(childRules, r, known)).reduce((a, b) => a + b, 0);
    calls += size;
    if (newScore <= oldScore) {
      steps.push({step, parent, oldScore, newScore, decision: 'reject', child: null, valScore: null, callsAfter: calls, failures, added});
      continue;
    }
    const val = VAL.map((r) => hit(childRules, r, known));
    calls += VAL.length;
    pool.push({rules: childRules, val, born: step});
    steps.push({
      step, parent, oldScore, newScore, decision: 'accept', child: pool.length - 1,
      valScore: val.reduce((a, b) => a + b, 0), callsAfter: calls, failures, added,
    });
  }
  return {pool, steps, calls, size};
}

export function bestAt(result: RunResult, t: number): number {
  let best = 0;
  let bestVal = -1;
  result.pool.forEach((c, i) => {
    if (c.born > t) return;
    const v = c.val.reduce((a, b) => a + b, 0);
    if (v > bestVal) {
      best = i;
      bestVal = v;
    }
  });
  return best;
}

export function testScore(rules: Rule[], seedId: SeedId): number {
  const known = SEEDS.find((s) => s.id === seedId)!.known;
  return TEST.filter((r) => hit(rules, r, known) === 1).length;
}

export const VAL_SIZE = VAL.length;
export const TRAIN_SIZE = TRAIN.length;
export const TEST_SIZE = TEST.length;
