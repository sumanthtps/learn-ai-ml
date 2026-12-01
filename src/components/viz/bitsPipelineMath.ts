import {AGE, COMORBIDITY, DAYS, GENDER, ROWS, SEVERITY} from './bitsPipelineData';

export const STAGES = [
  'BasicStats',
  'Encoding',
  'Normalization',
  'Binning',
  'ChiSquare',
  'Correlation',
  'PearsonCorrelation',
  'Visualization',
  'FeatureImportance',
] as const;

export const FULL_ROWS = ROWS;

export const MODEL_RESULTS = {
  treeAccuracy: 0.676,
  forestAccuracy: 0.656,
  treeImportance: [
    ['Covid_Severity', 0.6456],
    ['DaysOfStay', 0.2139],
    ['Age', 0.11],
    ['Remdesivir', 0.0196],
    ['Comorbidities', 0.0059],
    ['Gender', 0.0049],
  ] as [string, number][],
  forestImportance: [
    ['Covid_Severity', 0.3504],
    ['DaysOfStay', 0.2807],
    ['Age', 0.2072],
    ['Comorbidities', 0.0838],
    ['Remdesivir', 0.0486],
    ['Gender', 0.0294],
  ] as [string, number][],
};

export type Bins = {edges: number[]; counts: number[]};

export type Chi = {
  table: number[][];
  expected: number[][];
  chi2: number;
  dof: number;
  p: number;
  critical: number;
  reject: boolean;
};

export type PipelineResult = {
  rows: number;
  missing: number;
  ageMin: number;
  ageMax: number;
  oneHotColumns: number;
  scaled51: number;
  width: Bins;
  depth: Bins;
  chi: Chi;
  r: number;
  strength: string;
  shapes: string[];
  stats: string[];
};

export function ageSlice(n: number): number[] {
  return AGE.slice(0, n);
}

export function daysSlice(n: number): number[] {
  return DAYS.slice(0, n);
}

function linspace(lo: number, hi: number, k: number): number[] {
  const step = (hi - lo) / k;
  const out: number[] = [];
  for (let i = 0; i < k; i += 1) out.push(i * step + lo);
  out.push(hi);
  return out;
}

function countIn(values: number[], edges: number[], includeLowest: boolean): number[] {
  const counts = new Array(edges.length - 1).fill(0);
  values.forEach((v) => {
    for (let i = 0; i < counts.length; i += 1) {
      const above = v > edges[i] || (includeLowest && i === 0 && v === edges[0]);
      if (above && v <= edges[i + 1]) {
        counts[i] += 1;
        break;
      }
    }
  });
  return counts;
}

export function quantile(sorted: number[], q: number): number {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export function equalWidth(values: number[], k: number): Bins {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const edges = linspace(lo, hi, k);
  edges[0] -= (hi - lo) * 0.001;
  return {edges, counts: countIn(values, edges, false)};
}

export function equalDepth(values: number[], k: number): Bins {
  const sorted = [...values].sort((a, b) => a - b);
  const raw: number[] = [];
  for (let i = 0; i <= k; i += 1) raw.push(quantile(sorted, i / k));
  const edges = raw.filter((e, i) => i === 0 || e !== raw[i - 1]);
  return {edges, counts: countIn(values, edges, true)};
}

export function chiSquare(n: number, alpha: number): Chi {
  const table = [
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < n; i += 1) {
    table[Number(GENDER[i])][Number(SEVERITY[i])] += 1;
  }
  const rowTotals = table.map((row) => row.reduce((a, b) => a + b, 0));
  const colTotals = [0, 1, 2].map((c) => table[0][c] + table[1][c]);
  const expected = table.map((row, r) => row.map((_, c) => (rowTotals[r] * colTotals[c]) / n));
  let chi2 = 0;
  table.forEach((row, r) => row.forEach((obs, c) => {
    chi2 += (obs - expected[r][c]) ** 2 / expected[r][c];
  }));
  const p = Math.exp(-chi2 / 2);
  const critical = -2 * Math.log(alpha);
  return {table, expected, chi2, dof: 2, p, critical, reject: p < alpha};
}

export function pearson(x: number[], y: number[]): number {
  const n = x.length;
  const mx = x.reduce((a, b) => a + b, 0) / n;
  const my = y.reduce((a, b) => a + b, 0) / n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i += 1) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
    syy += (y[i] - my) ** 2;
  }
  return sxy / Math.sqrt(sxx * syy);
}

export function strengthLabel(r: number): string {
  const m = Math.abs(r);
  let s = 'strong';
  if (m < 0.1) s = 'negligible';
  else if (m < 0.3) s = 'weak';
  else if (m < 0.5) s = 'weak-to-moderate';
  else if (m < 0.7) s = 'moderate';
  return `${s} ${r >= 0 ? 'positive' : 'negative'}`;
}

export function distinct(text: string, n: number): number {
  return new Set(text.slice(0, n).split('')).size;
}

export function runPipeline(n: number, bins: number, alpha: number): PipelineResult {
  const ages = ageSlice(n);
  const days = daysSlice(n);
  const ageMin = Math.min(...ages);
  const ageMax = Math.max(...ages);
  const oneHot = distinct(COMORBIDITY, n);
  const missing = 0;
  const width = equalWidth(ages, bins);
  const depth = equalDepth(ages, bins);
  const chi = chiSquare(n, alpha);
  const r = pearson(ages, days);
  const strength = strengthLabel(r);
  const scaled51 = (51 - ageMin) / (ageMax - ageMin);
  const maxW = Math.max(...width.counts);
  const minW = Math.min(...width.counts);
  const maxD = Math.max(...depth.counts);
  const minD = Math.min(...depth.counts);
  const shapes = [
    `${n} x 8`,
    `${n} x ${8 + oneHot + 3}`,
    `${n} x 9`,
    `${n} x 10`,
    '2 x 3',
    '2 x 2',
    '1 number',
    '4 image files',
    `${n} x 6`,
  ];
  const stats = [
    `missing values ${missing}`,
    `${oneHot} one-hot columns added`,
    `Age ${ageMin} to ${ageMax} becomes 0 to 1; age 51 becomes ${scaled51.toFixed(4)}`,
    `equal-width bins hold ${minW} to ${maxW}; equal-depth bins hold ${minD} to ${maxD}`,
    `chi-square ${chi.chi2.toFixed(4)}, p ${chi.p.toFixed(4)}, ${chi.reject ? 'reject' : 'fail to reject'} independence at ${alpha}`,
    `Age and DaysOfStay correlation ${r.toFixed(4)}`,
    `r ${r.toFixed(4)}, ${strength}`,
    'boxplot, scatter, facet grid, scatter with trend line',
    `forest top feature Covid_Severity, accuracy ${MODEL_RESULTS.forestAccuracy} (full data only)`,
  ];
  return {rows: n, missing, ageMin, ageMax, oneHotColumns: oneHot, scaled51, width, depth, chi, r, strength, shapes, stats};
}

export function fmtEdge(e: number): string {
  return Number.isInteger(e) ? String(e) : e.toFixed(1);
}
