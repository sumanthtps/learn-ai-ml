export const AMDAHL_DEFAULT = {serial: 15, parallel: 285, c: 2};

export function stepTime(n: number, serial: number, parallel: number, c: number): number {
  return serial + parallel / n + c * (n - 1);
}

export function optimalN(parallel: number, c: number): number {
  return Math.sqrt(parallel / c);
}

export type Placed = {task: number; gpu: number; start: number; dur: number};

export function schedule(tasks: number[], gpus: number, rule: 'rr' | 'lpt'): Placed[] {
  const loads = new Array(gpus).fill(0);
  const order = tasks.map((d, i) => ({d, i}));
  if (rule === 'lpt') order.sort((a, b) => b.d - a.d || a.i - b.i);
  return order.map(({d, i}, k) => {
    const g = rule === 'rr' ? k % gpus : loads.indexOf(Math.min(...loads));
    const placed = {task: i, gpu: g, start: loads[g], dur: d};
    loads[g] += d;
    return placed;
  });
}

export function makespan(placed: Placed[], gpus: number): number {
  const loads = new Array(gpus).fill(0);
  placed.forEach((p) => {
    loads[p.gpu] = Math.max(loads[p.gpu], p.start + p.dur);
  });
  return Math.max(...loads);
}

export function pipelineCycles(n: number, k: number): number {
  return k + n - 1;
}

export const SORT_INPUT = [38, 27, 43, 3, 9, 82, 10, 5];

export function mergeTrace(a: number[], b: number[]): number[] {
  const out: number[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    if (j >= b.length || (i < a.length && a[i] <= b[j])) out.push(a[i++]);
    else out.push(b[j++]);
  }
  return out;
}

export function systolicPartials(w: number[][], x: number[]): number[][] {
  const rows = w.length;
  const cols = w[0].length;
  const p = Array.from({length: rows}, () => new Array(cols).fill(0));
  for (let j = 0; j < cols; j++) {
    let acc = 0;
    for (let i = 0; i < rows; i++) {
      acc += w[i][j] * x[i];
      p[i][j] = acc;
    }
  }
  return p;
}

export function strongTime(n: number, t1: number, c: number): number {
  return t1 / n + c * Math.log2(n);
}
