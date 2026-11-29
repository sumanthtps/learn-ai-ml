export function warmupCosineAt(step: number, steps: number, peak: number, warmup: number): number {
  if (step < warmup) {
    return (peak * (step + 1)) / warmup;
  }
  const progress = Math.min(1, Math.max(0, (step - warmup) / (steps - warmup)));
  return peak * 0.5 * (1 + Math.cos(Math.PI * progress));
}

export type CptSettings = {
  preSteps: number;
  cptSteps: number;
  peak: number;
  preWarmup: number;
  cptWarmup: number;
  cptPeak: number;
  rewarm: boolean;
};

export const CPT_DEFAULTS: CptSettings = {
  preSteps: 1000,
  cptSteps: 500,
  peak: 3e-4,
  preWarmup: 100,
  cptWarmup: 50,
  cptPeak: 3e-4,
  rewarm: true,
};

export function cptSchedule(s: CptSettings): number[] {
  const out: number[] = [];
  for (let t = 0; t < s.preSteps; t += 1) {
    out.push(warmupCosineAt(t, s.preSteps, s.peak, s.preWarmup));
  }
  const last = out[out.length - 1];
  for (let t = 0; t < s.cptSteps; t += 1) {
    out.push(s.rewarm ? warmupCosineAt(t, s.cptSteps, s.cptPeak, s.cptWarmup) : last);
  }
  return out;
}

export function cptMean(s: CptSettings): number {
  const all = cptSchedule(s).slice(s.preSteps);
  return all.reduce((a, b) => a + b, 0) / all.length;
}

export function sci(v: number): string {
  if (v === 0) {
    return '0.00e+00';
  }
  const exp = Math.floor(Math.log10(Math.abs(v)));
  let mant = v / 10 ** exp;
  let e = exp;
  if (Number(mant.toFixed(2)) >= 10) {
    mant /= 10;
    e += 1;
  }
  const sign = e < 0 ? '-' : '+';
  return `${mant.toFixed(2)}e${sign}${String(Math.abs(e)).padStart(2, '0')}`;
}
