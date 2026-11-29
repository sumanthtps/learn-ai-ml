import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {pipelineCycles} from './mlsoMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const STAGES = ['IF', 'ID', 'EX', 'MEM', 'WB'];
const W = 640;
const PAD_L = 44;
const PAD_T = 28;
const CELL_H = 30;

export default function MlsoPipelineLab() {
  const dark = useDarkViz();
  const [n, setN] = useState(5);
  const k = STAGES.length;
  const total = pipelineCycles(n, k);
  const tick = useTicker(total, 700);
  const cw = Math.min(56, (W - PAD_L - 10) / total);
  const H = PAD_T + n * CELL_H + 44;
  const done = Math.max(0, Math.min(n, tick.t - k + 1));

  return (
    <VizPanel
      title="A five-stage pipeline, cycle by cycle"
      hint="Press Play. Each row is an instruction, each column a clock cycle. Cycle 5 is the first time all five stages are busy."
      legend={STAGES.map((st, i) => ({label: st, color: seriesColor(i, dark)}))}
      table={{
        columns: ['instructions n', 'with pipeline (k+n-1)', 'without (n*k)', 'speedup'],
        rows: [1, 5, 10, 100].map((m) => [m, pipelineCycles(m, k), m * k, ((m * k) / pipelineCycles(m, k)).toFixed(2)]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            instructions n
            <input type="range" min={1} max={8} value={n} aria-label="Number of instructions" onChange={(e) => { setN(Number(e.target.value)); tick.reset(); }} />
            <span className={s.value}>{n}</span>
          </label>
          <span className={s.value} aria-live="polite">
            cycle {tick.t} of {total} · finished {done} · pipelined {total} cycles against {n * k} without · speedup {((n * k) / total).toFixed(2)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${n} instructions finish in ${total} cycles`}>
        {Array.from({length: total}, (_, c) => (
          <g key={c}>
            {c + 1 === tick.t && <rect x={PAD_L + c * cw} y={PAD_T - 4} width={cw} height={n * CELL_H + 8} fill="none" stroke={seriesColor(1, dark)} strokeWidth={2} />}
            <text className={s.tick} x={PAD_L + c * cw + cw / 2} y={PAD_T - 10} textAnchor="middle">
              {c + 1}
            </text>
          </g>
        ))}
        {Array.from({length: n}, (_, i) => (
          <g key={i}>
            <text className={s.tick} x={PAD_L - 8} y={PAD_T + i * CELL_H + 19} textAnchor="end">
              I{i + 1}
            </text>
            {STAGES.map((st, j) => {
              const cycle = i + j + 1;
              return cycle <= tick.t ? (
                <g key={st}>
                  <rect x={PAD_L + (cycle - 1) * cw + 1} y={PAD_T + i * CELL_H + 2} width={cw - 2} height={CELL_H - 4} rx={4} fill={seriesColor(j, dark)} />
                  <text x={PAD_L + (cycle - 1) * cw + cw / 2} y={PAD_T + i * CELL_H + 20} textAnchor="middle" fill="#fff" fontSize={12}>
                    {st}
                  </text>
                </g>
              ) : null;
            })}
          </g>
        ))}
      </svg>
    </VizPanel>
  );
}
