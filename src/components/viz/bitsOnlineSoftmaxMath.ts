export type Preset = {name: string; scores: number[]; values: number[]};

export const PRESETS: Preset[] = [
  {name: 'hand example', scores: [1, 2, 4, 0, 3, 1], values: [10, 20, 30, 40, 50, 60]},
  {name: 'maximum arrives last', scores: [0, 1, 2, 3, 4, 5], values: [10, 20, 30, 40, 50, 60]},
  {name: 'maximum arrives first', scores: [5, 4, 3, 2, 1, 0], values: [10, 20, 30, 40, 50, 60]},
  {name: 'huge scores', scores: [1000, 999, 998, 997, 996, 995], values: [10, 20, 30, 40, 50, 60]},
];

export type Step = {
  block: number;
  start: number;
  end: number;
  blockMax: number;
  mOld: number;
  mNew: number;
  correction: number;
  l: number;
  o: number;
  raised: boolean;
};

export function standardResult(scores: number[], values: number[]) {
  const mx = Math.max(...scores);
  const exps = scores.map((x) => Math.exp(x - mx));
  const z = exps.reduce((a, b) => a + b, 0);
  const out = exps.reduce((a, e, i) => a + e * values[i], 0) / z;
  return {out, naiveOverflows: !Number.isFinite(Math.exp(mx))};
}

export function onlineSteps(scores: number[], values: number[], block: number): Step[] {
  const steps: Step[] = [];
  let m = -Infinity;
  let l = 0;
  let o = 0;
  for (let start = 0, b = 1; start < scores.length; start += block, b++) {
    const end = Math.min(scores.length, start + block);
    const sb = scores.slice(start, end);
    const blockMax = Math.max(...sb);
    const mNew = Math.max(m, blockMax);
    const correction = m === -Infinity ? 0 : Math.exp(m - mNew);
    let psum = 0;
    let pv = 0;
    sb.forEach((x, i) => {
      const p = Math.exp(x - mNew);
      psum += p;
      pv += p * values[start + i];
    });
    l = l * correction + psum;
    o = o * correction + pv;
    steps.push({block: b, start, end, blockMax, mOld: m, mNew, correction, l, o, raised: m !== -Infinity && mNew > m});
    m = mNew;
  }
  return steps;
}

export function finalOut(steps: Step[]): number {
  const last = steps[steps.length - 1];
  return last.o / last.l;
}
