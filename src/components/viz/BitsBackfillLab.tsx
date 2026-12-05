import {useState} from 'react';

import {
  DAY_COUNT,
  type CheckpointMode,
  type WriteMode,
  backfillDays,
  dayStatus,
  expectedTotal,
  nextRunStart,
  rangeRows,
  rowsFor,
  stateAt,
  storedTotal,
  totalSteps,
} from './bitsBackfillMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const LEFT = 30;
const COL = 38;
const BASE = 150;
const SCALE = 0.7;

export default function BitsBackfillLab() {
  const dark = useDarkViz();
  const [failDay, setFailDay] = useState(6);
  const [mode, setMode] = useState<WriteMode>('overwrite');
  const [checkpoint, setCheckpoint] = useState<CheckpointMode>('after');
  const [from, setFrom] = useState(5);
  const [to, setTo] = useState(7);

  const config = {failDay, mode, checkpoint, from, to};
  const steps = totalSteps(config);
  const tick = useTicker(steps, 700);
  const step = Math.min(tick.t, steps);
  const state = stateAt(config, step);
  const expected = expectedTotal();
  const stored = storedTotal(state);
  const redoRows = rangeRows(from, to);

  const colours = {
    ok: seriesColor(2, dark),
    partial: seriesColor(1, dark),
    duplicate: seriesColor(3, dark),
    pending: 'transparent',
  };

  const phase = step === 0
    ? 'ready'
    : step <= DAY_COUNT
      ? `first run: day ${step}${step === failDay ? ' fails halfway' : ''}`
      : `backfill: day ${from + step - DAY_COUNT - 1}`;

  const setRange = (a: number, b: number) => {
    setFrom(a);
    setTo(b);
    tick.reset();
  };
  const days = Array.from({length: DAY_COUNT}, (_, i) => i + 1);

  return (
    <VizPanel
      title="Partitioned daily loads, a failure, and a backfill of three days"
      hint="Press Play. Fifteen daily partitions load, day 6 fails halfway, then days 5 to 7 are re-run. With overwrite the total ends at 1950 rows, with append it ends at 2230."
      legend={[
        {label: 'complete partition', color: colours.ok},
        {label: 'partial partition', color: colours.partial},
        {label: 'duplicated rows', color: colours.duplicate},
      ]}
      table={{
        columns: ['day', 'expected rows', 'stored rows', 'status'],
        rows: days.map((d) => [d, rowsFor(d), state.stored[d - 1], dayStatus(state, d)]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            failing day
            <select className={s.select} value={failDay} aria-label="Day whose load fails halfway"
              onChange={(e) => { setFailDay(Number(e.target.value)); tick.reset(); }}>
              <option value={0}>none</option>
              {days.map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </label>
          <label className={s.control}>
            write mode
            <select className={s.select} value={mode} aria-label="How a partition is written"
              onChange={(e) => { setMode(e.target.value as WriteMode); tick.reset(); }}>
              <option value="overwrite">overwrite by key</option>
              <option value="append">append</option>
            </select>
          </label>
          <label className={s.control}>
            checkpoint
            <select className={s.select} value={checkpoint} aria-label="When the checkpoint is updated"
              onChange={(e) => { setCheckpoint(e.target.value as CheckpointMode); tick.reset(); }}>
              <option value="after">after publish</option>
              <option value="before">before write</option>
            </select>
          </label>
          <label className={s.control}>
            backfill from
            <select className={s.select} value={from} aria-label="First day to backfill"
              onChange={(e) => { const v = Number(e.target.value); setRange(v, Math.max(v, to)); }}>
              {days.map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </label>
          <label className={s.control}>
            backfill to
            <select className={s.select} value={to} aria-label="Last day to backfill"
              onChange={(e) => { const v = Number(e.target.value); setRange(Math.min(from, v), v); }}>
              {days.map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} 296`} role="img"
        aria-label={`${phase}. Stored ${stored} rows against ${expected} expected. Watermark at day ${state.watermark}.`}>
        {days.map((d) => {
          const x = LEFT + (d - 1) * COL;
          const status = dayStatus(state, d);
          const h = state.stored[d - 1] * SCALE * 0.8;
          const hExp = rowsFor(d) * SCALE * 0.8;
          const inRange = d >= from && d <= to;
          return (
            <g key={d}>
              <rect x={x + 3} y={BASE - hExp} width={COL - 6} height={hExp} rx={3} fill="none"
                stroke="currentColor" strokeOpacity={0.35} strokeDasharray="3 3" />
              <rect x={x + 3} y={BASE - h} width={COL - 6} height={h} rx={3} fill={colours[status]} opacity={0.9} />
              <text x={x + COL / 2} y={BASE + 15} fontSize={11} textAnchor="middle" fill="currentColor"
                fontWeight={d === failDay ? 700 : 400}>
                {d}
              </text>
              {state.stored[d - 1] > 0 && (
                <text x={x + COL / 2} y={BASE - h - 4} fontSize={9} textAnchor="middle" fill="currentColor">
                  {state.stored[d - 1]}
                </text>
              )}
              {inRange && (
                <rect x={x + 3} y={BASE + 22} width={COL - 6} height={5} rx={2} fill={seriesColor(0, dark)} opacity={0.8} />
              )}
            </g>
          );
        })}
        {state.watermark > 0 && (
          <g>
            <line x1={LEFT + state.watermark * COL} x2={LEFT + state.watermark * COL} y1={20} y2={BASE + 4}
              stroke="currentColor" strokeWidth={2} />
            <text x={LEFT + state.watermark * COL + 4} y={16} fontSize={11} fill="currentColor">
              {`watermark: day ${state.watermark}`}
            </text>
          </g>
        )}
        <text x={LEFT} y={BASE + 44} fontSize={11} fill="currentColor">
          {`bar under a day = in the backfill range (days ${from} to ${to}); dashed box = expected rows`}
        </text>
        <text x={0} y={BASE + 68} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${phase}`}
        </text>
        <text x={0} y={BASE + 88} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`stored ${stored} rows, expected ${expected}, difference ${stored - expected}`}
        </text>
        <text x={0} y={BASE + 108} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`backfill re-reads ${state.reprocessed} of ${redoRows} rows (${backfillDays(config)} days); no partitions would mean ${expected}`}
        </text>
        <text x={0} y={BASE + 128} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`next incremental run starts at day ${nextRunStart(state)}`}
        </text>
      </svg>
    </VizPanel>
  );
}
