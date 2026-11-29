export const FLOW_TASKS = ['load_data', 'clean_data', 'train_model', 'generate_report'];
export const FLOW_SECONDS = [2, 3, 5, 1];

export type FlowKind = 'run' | 'fail' | 'wait' | 'cached' | 'skipped';

export type FlowSegment = {
  task: number;
  kind: FlowKind;
  start: number;
  end: number;
};

export type FlowResult = {
  segments: FlowSegment[];
  states: string[];
  total: number;
  attempts: number[];
};

export function simulateFlow(
  failing: number,
  failures: number,
  retries: number,
  delay: number,
  cachedTasks: boolean[],
): FlowResult {
  const segments: FlowSegment[] = [];
  const states: string[] = [];
  const attempts: number[] = [];
  let clock = 0;
  let dead = false;
  FLOW_TASKS.forEach((_, i) => {
    if (dead) {
      segments.push({task: i, kind: 'skipped', start: clock, end: clock});
      states.push('NotReached');
      attempts.push(0);
      return;
    }
    if (cachedTasks[i]) {
      segments.push({task: i, kind: 'cached', start: clock, end: clock});
      states.push('Cached');
      attempts.push(0);
      return;
    }
    const need = i === failing ? failures : 0;
    const allowed = retries + 1;
    let n = 0;
    let ok = false;
    while (n < allowed) {
      n += 1;
      if (n <= need) {
        segments.push({task: i, kind: 'fail', start: clock, end: clock + FLOW_SECONDS[i]});
        clock += FLOW_SECONDS[i];
        if (n < allowed && delay > 0) {
          segments.push({task: i, kind: 'wait', start: clock, end: clock + delay});
          clock += delay;
        }
      } else {
        segments.push({task: i, kind: 'run', start: clock, end: clock + FLOW_SECONDS[i]});
        clock += FLOW_SECONDS[i];
        ok = true;
        break;
      }
    }
    attempts.push(n);
    states.push(ok ? 'Completed' : 'Failed');
    if (!ok) dead = true;
  });
  return {segments, states, total: clock, attempts};
}

export function completedTasks(r: FlowResult): boolean[] {
  return r.states.map((s) => s === 'Completed' || s === 'Cached');
}
