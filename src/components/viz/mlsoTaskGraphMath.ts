export type GraphTask = {id: string; cost: number; col: number; row: number};

export const GRAPH_TASKS: GraphTask[] = [
  {id: 'A', cost: 2, col: 0, row: 0},
  {id: 'B', cost: 3, col: 0, row: 1},
  {id: 'C', cost: 2, col: 0, row: 2},
  {id: 'D', cost: 4, col: 1, row: 0.5},
  {id: 'E', cost: 1, col: 1, row: 1.5},
  {id: 'F', cost: 3, col: 2, row: 0.5},
  {id: 'G', cost: 2, col: 2, row: 1.5},
  {id: 'H', cost: 1, col: 3, row: 1},
];

export const GRAPH_EDGES: [string, string][] = [
  ['A', 'D'],
  ['B', 'D'],
  ['B', 'E'],
  ['C', 'E'],
  ['D', 'F'],
  ['E', 'F'],
  ['E', 'G'],
  ['F', 'H'],
  ['G', 'H'],
];

export const MAX_WORKERS = 5;

export function costOf(id: string): number {
  return GRAPH_TASKS.find((t) => t.id === id)!.cost;
}

export function depsOf(id: string): string[] {
  return GRAPH_EDGES.filter(([, to]) => to === id).map(([from]) => from);
}

export function totalWork(): number {
  return GRAPH_TASKS.reduce((a, t) => a + t.cost, 0);
}

export function earliestFinish(): Record<string, number> {
  const done: Record<string, number> = {};
  [...GRAPH_TASKS]
    .map((t) => t.id)
    .sort()
    .forEach((id) => {
      done[id] = Math.max(0, ...depsOf(id).map((d) => done[d])) + costOf(id);
    });
  return done;
}

export function criticalPath(): number {
  return Math.max(...Object.values(earliestFinish()));
}

export function criticalChain(): string[] {
  const finish = earliestFinish();
  let current = Object.keys(finish).reduce((a, b) => (finish[b] > finish[a] ? b : a));
  const chain = [current];
  while (depsOf(current).length > 0) {
    const ds = depsOf(current);
    current = ds.reduce((a, b) => (finish[b] > finish[a] ? b : a));
    chain.push(current);
  }
  return chain.reverse();
}

export type Run = {start: Record<string, number>; end: Record<string, number>; owner: Record<string, number>};

export function simulate(workers: number): Run {
  const ids = GRAPH_TASKS.map((t) => t.id).sort();
  const run: Run = {start: {}, end: {}, owner: {}};
  const busyUntil: number[] = new Array(workers).fill(0);
  let t = 0;
  while (Object.keys(run.end).length < ids.length) {
    for (let w = 0; w < workers; w += 1) {
      if (busyUntil[w] <= t) {
        const ready = ids.filter((x) => !(x in run.start) && depsOf(x).every((d) => d in run.end && run.end[d] <= t));
        if (ready.length > 0) {
          const x = ready[0];
          run.start[x] = t;
          run.end[x] = t + costOf(x);
          run.owner[x] = w;
          busyUntil[w] = run.end[x];
        }
      }
    }
    t += 1;
  }
  return run;
}

export function makespanOf(run: Run): number {
  return Math.max(...Object.values(run.end));
}

export function summary(workers: number) {
  const m = makespanOf(simulate(workers));
  const w = totalWork();
  return {makespan: m, speedup: w / m, efficiency: w / m / workers};
}

export type TaskState = 'waiting' | 'ready' | 'running' | 'done';

export function stateAt(run: Run, id: string, t: number): TaskState {
  if (id in run.start && run.end[id] <= t) return 'done';
  if (id in run.start && run.start[id] <= t) return 'running';
  if (depsOf(id).every((d) => run.end[d] <= t)) return 'ready';
  return 'waiting';
}
