export type Review = {
  text: string;
  gold: 'positive' | 'negative' | 'mixed';
  good: number;
  bad: number;
  offGood: number;
  offBad: number;
};

export const BASE_INSTRUCTION = 'Classify the sentiment of this customer review as Positive or Negative.';
export const CLAUSE_MIXED = ' Distinguish positive, negative and mixed sentiment.';
export const CLAUSE_IRRELEVANT = ' Ignore irrelevant details.';
export const CLAUSE_LABEL = ' Return only the label.';

const r = (text: string, gold: Review['gold'], good: number, bad: number, offGood: number, offBad: number): Review => ({
  text,
  gold,
  good,
  bad,
  offGood,
  offBad,
});

export const REVIEWS: Review[] = [
  r('Great battery life and a bright screen.', 'positive', 2, 0, 0, 0),
  r('The zip broke after two days.', 'negative', 0, 1, 0, 0),
  r('Love the camera, but the battery dies by noon.', 'mixed', 1, 1, 0, 0),
  r('Fast delivery, and the blender works perfectly.', 'positive', 1, 0, 1, 0),
  r('Terrible fit, although the courier was friendly.', 'negative', 0, 1, 1, 0),
  r('The box arrived crushed, but the headphones sound superb.', 'positive', 1, 0, 0, 1),
  r('Comfortable and sturdy, though the strap is stiff.', 'mixed', 2, 1, 0, 0),
  r('Works as described, it is fine and does the job without any problems at all.', 'positive', 1, 0, 0, 0),
  r('Awful sound and it overheats while charging every single time I use it.', 'negative', 0, 2, 0, 0),
  r('Shipping was slow and the vacuum arrived broken and dead.', 'negative', 0, 0, 0, 3),
  r('Lovely lamp, quick delivery.', 'positive', 1, 0, 1, 0),
  r('Poor stitching, though shipping was quick.', 'negative', 0, 1, 1, 0),
  r('Great price but the zip failed within a week.', 'mixed', 1, 1, 0, 0),
  r('Loud and slow, a waste of money.', 'negative', 0, 2, 0, 0),
  r('Packaging was ugly, but the keyboard is a joy to type on.', 'positive', 1, 0, 0, 1),
  r('The courier left it outside and now the speaker will not power on at all.', 'negative', 0, 0, 0, 2),
];

export const TRAIN_COUNT = 10;

export type Candidate = {id: number; short: string; instruction: string};

const c = (id: number, short: string, tail: string): Candidate => ({id, short, instruction: BASE_INSTRUCTION + tail});

export const CANDIDATES: Candidate[] = [
  c(0, 'baseline', ''),
  c(1, '+ be careful', ' Be careful.'),
  c(2, '+ mixed', CLAUSE_MIXED),
  c(3, '+ irrelevant', CLAUSE_IRRELEVANT),
  c(4, '+ label only', CLAUSE_LABEL),
  c(5, '+ mixed + irrelevant', CLAUSE_MIXED + CLAUSE_IRRELEVANT),
  c(6, '+ mixed + label only', CLAUSE_MIXED + CLAUSE_LABEL),
  c(7, '+ irrelevant + label only', CLAUSE_IRRELEVANT + CLAUSE_LABEL),
  c(8, '+ mixed + irrelevant + label only', CLAUSE_MIXED + CLAUSE_IRRELEVANT + CLAUSE_LABEL),
];

export function standIn(instruction: string, review: Review): string {
  const rules = instruction.toLowerCase();
  let {good, bad} = review;
  if (!rules.includes('irrelevant')) {
    good += review.offGood;
    bad += review.offBad;
  }
  let label: string;
  if (rules.includes('mixed') && good > 0 && bad > 0) label = 'mixed';
  else label = good >= bad ? 'positive' : 'negative';
  if (!rules.includes('only the label') && review.text.split(/\s+/).length >= 10) return `The sentiment is ${label}.`;
  return label;
}

export function isRight(instruction: string, review: Review): boolean {
  return standIn(instruction, review).trim().toLowerCase() === review.gold;
}

export type DataSet = 'train' | 'val' | 'all';

export function reviewsFor(set: DataSet): Review[] {
  if (set === 'train') return REVIEWS.slice(0, TRAIN_COUNT);
  if (set === 'val') return REVIEWS.slice(TRAIN_COUNT);
  return REVIEWS;
}

export function scoreOn(instruction: string, set: DataSet): number {
  return reviewsFor(set).filter((review) => isRight(instruction, review)).length;
}

export type SearchRow = {id: number; short: string; words: number; score: number; other: number};

export type SearchResult = {rows: SearchRow[]; best: number; total: number; otherTotal: number; otherSet: DataSet};

export function bestIndex(rows: SearchRow[]): number {
  let best = 0;
  rows.forEach((row, i) => {
    const current = rows[best];
    if (row.score > current.score || (row.score === current.score && row.words < current.words)) best = i;
  });
  return best;
}

export function search(set: DataSet, tried: number): SearchResult {
  const otherSet: DataSet = set === 'train' ? 'val' : set === 'val' ? 'train' : 'all';
  const rows = CANDIDATES.slice(0, tried).map((cand) => ({
    id: cand.id,
    short: cand.short,
    words: cand.instruction.split(/\s+/).length,
    score: scoreOn(cand.instruction, set),
    other: scoreOn(cand.instruction, otherSet),
  }));
  return {
    rows,
    best: rows.length ? bestIndex(rows) : -1,
    total: reviewsFor(set).length,
    otherTotal: reviewsFor(otherSet).length,
    otherSet,
  };
}
