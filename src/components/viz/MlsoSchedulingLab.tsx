import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {makespan, schedule} from './mlsoMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const GPUS = 3;
const TASKS = [4, 4, 3, 3, 2];
const PAD_L = 60;
const SCALE = 70;
const ROW = 46;

export default function MlsoSchedulingLab() {
  const dark = useDarkViz();
  const [rule, setRule] = useState<'rr' | 'lpt'>('lpt');
  const placed = schedule(TASKS, GPUS, rule);
  const tick = useTicker(placed.length, 900);
  const shown = placed.slice(0, tick.t);
  const current = makespan(shown.length ? shown : [{task: 0, gpu: 0, start: 0, dur: 0}], GPUS);
  const finalSpan = makespan(placed, GPUS);
  const H = 40 + GPUS * ROW + 40;
  const loads = [0, 1, 2].map((g) => shown.filter((p) => p.gpu === g).reduce((a, p) => a + p.dur, 0));

  return (
    <VizPanel
      title="Scheduling more tasks than GPUs"
      hint="Five trials of 4, 4, 3, 3 and 2 hours on three GPUs. Press Play to place one task per step, then switch the rule."
      legend={TASKS.map((d, i) => ({label: `trial ${i + 1}: ${d} h`, color: seriesColor(i, dark)}))}
      table={{
        columns: ['rule', 'GPU1 load', 'GPU2 load', 'GPU3 load', 'makespan (h)'],
        rows: (['rr', 'lpt'] as const).map((r) => {
          const p = schedule(TASKS, GPUS, r);
          const l = [0, 1, 2].map((g) => p.filter((q) => q.gpu === g).reduce((a, q) => a + q.dur, 0));
          return [r === 'rr' ? 'round-robin' : 'LPT', l[0], l[1], l[2], makespan(p, GPUS)];
        }),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            rule
            <select className={s.select} value={rule} aria-label="Scheduling rule" onChange={(e) => { setRule(e.target.value as 'rr' | 'lpt'); tick.reset(); }}>
              <option value="rr">round-robin</option>
              <option value="lpt">longest first (LPT)</option>
            </select>
          </label>
          <span className={s.value} aria-live="polite">
            placed {shown.length} of {placed.length} · loads ({loads.join(', ')}) h · makespan so far {current} h · final {finalSpan} h
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Makespan ${finalSpan} hours with ${rule === 'rr' ? 'round-robin' : 'LPT'}`}>
        {[0, 1, 2].map((g) => (
          <text key={g} className={s.tick} x={PAD_L - 8} y={30 + g * ROW + 22} textAnchor="end">
            GPU{g + 1}
          </text>
        ))}
        {[0, 1, 2, 3, 4, 5, 6, 7].map((h) => (
          <g key={h}>
            <line x1={PAD_L + h * SCALE} y1={24} x2={PAD_L + h * SCALE} y2={30 + GPUS * ROW} className={s.grid} />
            <text className={s.tick} x={PAD_L + h * SCALE} y={H - 14} textAnchor="middle">
              {h}
            </text>
          </g>
        ))}
        {shown.map((p) => (
          <g key={p.task}>
            <rect x={PAD_L + p.start * SCALE + 1} y={30 + p.gpu * ROW} width={p.dur * SCALE - 2} height={ROW - 8} rx={4} fill={seriesColor(p.task, dark)} />
            <text x={PAD_L + p.start * SCALE + (p.dur * SCALE) / 2} y={30 + p.gpu * ROW + 24} textAnchor="middle" fill="#fff" fontSize={13}>
              {p.dur} h
            </text>
          </g>
        ))}
        {shown.length === placed.length && (
          <line x1={PAD_L + finalSpan * SCALE} y1={24} x2={PAD_L + finalSpan * SCALE} y2={30 + GPUS * ROW} stroke={seriesColor(1, dark)} strokeWidth={2.5} strokeDasharray="5 4" />
        )}
      </svg>
    </VizPanel>
  );
}
