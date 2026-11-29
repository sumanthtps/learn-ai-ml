export const QUALITY_AGE = [34, 29, 41, 36, 33, 38, 31, 37, 35, 36];
export const QUALITY_ARRIVAL = 460;
export const QUALITY_DEADLINE = 480;
export const QUALITY_CHECKS = [
  'schema',
  'freshness',
  'volume',
  'reconciliation',
  'completeness',
  'validity',
  'uniqueness',
  'distribution',
] as const;

export type QualityCheck = (typeof QUALITY_CHECKS)[number];
export type QualityState = 'pass' | 'FAIL' | 'skipped';

export type QualityFaults = {
  delay: number;
  srcMissing: number;
  loadLoss: number;
  ageText: boolean;
  nulls: boolean;
  negAge: boolean;
  dupKey: boolean;
  drift: boolean;
  failFast: boolean;
};

export const NO_FAULTS: QualityFaults = {
  delay: 0,
  srcMissing: 0,
  loadLoss: 0,
  ageText: false,
  nulls: false,
  negAge: false,
  dupKey: false,
  drift: false,
  failFast: false,
};

export type QualityRow = {orderId: number; customerId: number | null; age: number; amount: number};

const AMOUNT = [250, 90, 40, 310, 75, 60, 180, 95, 220, 130];

export function buildTable(f: QualityFaults): {nSrc: number; rows: QualityRow[]} {
  const nSrc = 10 - f.srcMissing;
  const n = nSrc - f.loadLoss;
  const rows: QualityRow[] = [];
  for (let i = 0; i < n; i++) {
    rows.push({orderId: i + 1, customerId: 101 + i, age: QUALITY_AGE[i], amount: AMOUNT[i]});
  }
  if (f.nulls) {
    [1, 4].forEach((i) => {
      if (i < n) rows[i].customerId = null;
    });
  }
  if (f.negAge && n > 2) rows[2].age = -1;
  if (f.dupKey && n > 9) rows[9].orderId = 9;
  if (f.drift) {
    [7, 8, 9].forEach((i) => {
      if (i < n) rows[i].age = 100;
    });
  }
  return {nSrc, rows};
}

export type QualityReport = {
  states: QualityState[];
  details: string[];
  rows: number;
  source: number;
  meanAge: number;
  quarantined: number;
  clean: number;
  verdict: 'PASS' | 'FAIL';
};

export function runQuality(f: QualityFaults): QualityReport {
  const {nSrc, rows} = buildTable(f);
  const n = rows.length;
  const ages = rows.map((r) => r.age);
  const meanAge = n === 0 ? 0 : ages.reduce((a, b) => a + b, 0) / n;
  const seen = new Set<number>();
  let dups = 0;
  let nullIds = 0;
  let outOfRange = 0;
  let quarantined = 0;
  rows.forEach((r) => {
    const dup = seen.has(r.orderId);
    seen.add(r.orderId);
    const nul = r.customerId === null;
    const rng = r.age < 0 || r.age > 120;
    if (dup) dups += 1;
    if (nul) nullIds += 1;
    if (rng) outOfRange += 1;
    if (dup || nul || rng) quarantined += 1;
  });
  const arrival = QUALITY_ARRIVAL + f.delay;
  const ok: Record<QualityCheck, boolean> = {
    schema: !f.ageText,
    freshness: arrival <= QUALITY_DEADLINE,
    volume: n >= 9 && n <= 11,
    reconciliation: n === nSrc,
    completeness: nullIds === 0,
    validity: outOfRange === 0,
    uniqueness: dups === 0,
    distribution: Math.abs(meanAge - 35) <= 10,
  };
  const detail: Record<QualityCheck, string> = {
    schema: f.ageText ? 'age is text, expected int' : 'all 4 columns as expected',
    freshness: `arrived ${arrival} min after midnight, due by ${QUALITY_DEADLINE}`,
    volume: `${n} rows, allowed 9 to 11`,
    reconciliation: `source ${nSrc}, target ${n}`,
    completeness: `${nullIds} null customer ids`,
    validity: `${outOfRange} ages outside 0 to 120`,
    uniqueness: `${dups} repeated order ids`,
    distribution: `mean age ${meanAge.toFixed(1)}, allowed 25 to 45`,
  };
  const states: QualityState[] = [];
  const details: string[] = [];
  let stopped = false;
  QUALITY_CHECKS.forEach((c) => {
    if (stopped) {
      states.push('skipped');
      details.push('not run: an earlier check failed');
      return;
    }
    states.push(ok[c] ? 'pass' : 'FAIL');
    details.push(detail[c]);
    if (f.failFast && !ok[c]) stopped = true;
  });
  const verdict = states.some((s) => s === 'FAIL') ? 'FAIL' : 'PASS';
  return {states, details, rows: n, source: nSrc, meanAge, quarantined, clean: n - quarantined, verdict};
}
