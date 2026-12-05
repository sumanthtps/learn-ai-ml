export const DAY_COUNT = 15;

export type WriteMode = 'overwrite' | 'append';
export type CheckpointMode = 'after' | 'before';
export type DayStatus = 'pending' | 'ok' | 'partial' | 'duplicate';

export type BackfillConfig = {
  failDay: number;
  mode: WriteMode;
  checkpoint: CheckpointMode;
  from: number;
  to: number;
};

export type BackfillState = {
  stored: number[];
  published: boolean[];
  attempted: boolean[];
  watermark: number;
  reprocessed: number;
};

export function rowsFor(day: number): number {
  return 100 + 10 * ((3 * day) % 7);
}

export function expectedTotal(): number {
  let total = 0;
  for (let d = 1; d <= DAY_COUNT; d += 1) total += rowsFor(d);
  return total;
}

export function rangeRows(from: number, to: number): number {
  let total = 0;
  for (let d = from; d <= to; d += 1) total += rowsFor(d);
  return total;
}

export function backfillDays(c: BackfillConfig): number {
  return c.to - c.from + 1;
}

export function totalSteps(c: BackfillConfig): number {
  return DAY_COUNT + backfillDays(c);
}

function writeDay(state: BackfillState, day: number, mode: WriteMode, fail: boolean): void {
  const n = fail ? Math.floor(rowsFor(day) / 2) : rowsFor(day);
  const i = day - 1;
  state.stored[i] = mode === 'append' ? state.stored[i] + n : n;
  state.attempted[i] = true;
  state.published[i] = !fail;
}

function contiguousPublished(published: boolean[]): number {
  let wm = 0;
  while (wm < published.length && published[wm]) wm += 1;
  return wm;
}

export function stateAt(c: BackfillConfig, step: number): BackfillState {
  const state: BackfillState = {
    stored: new Array(DAY_COUNT).fill(0),
    published: new Array(DAY_COUNT).fill(false),
    attempted: new Array(DAY_COUNT).fill(false),
    watermark: 0,
    reprocessed: 0,
  };
  const firstRun = Math.min(step, DAY_COUNT);
  for (let d = 1; d <= firstRun; d += 1) {
    writeDay(state, d, c.mode, d === c.failDay);
    state.watermark = c.checkpoint === 'before' ? d : contiguousPublished(state.published);
  }
  const redo = Math.min(Math.max(step - DAY_COUNT, 0), backfillDays(c));
  for (let k = 0; k < redo; k += 1) {
    const day = c.from + k;
    writeDay(state, day, c.mode, false);
    state.reprocessed += rowsFor(day);
    if (c.checkpoint === 'after') state.watermark = contiguousPublished(state.published);
  }
  return state;
}

export function storedTotal(state: BackfillState): number {
  return state.stored.reduce((a, b) => a + b, 0);
}

export function dayStatus(state: BackfillState, day: number): DayStatus {
  const stored = state.stored[day - 1];
  const expected = rowsFor(day);
  if (!state.attempted[day - 1]) return 'pending';
  if (stored > expected) return 'duplicate';
  if (stored < expected) return 'partial';
  return 'ok';
}

export function nextRunStart(state: BackfillState): number {
  return state.watermark + 1;
}
