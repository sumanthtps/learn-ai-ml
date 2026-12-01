import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {amdahl, ceiling, efficiency} from './mlsomMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 280;
const PAD_L = 48;
const PAD_R = 20;
const PAD_T = 16;
const PAD_B = 40;
const MAX_N = 64;

export default function MlsomAmdahlCeilingLab() {
  const dark = useDarkViz();
  const [pPct, setPPct] = useState(80);
  const p = pPct / 100;
  const tick = useTicker(MAX_N - 1, 150);
  const n = tick.t + 1;
  const colS = seriesColor(0, dark);
  const colI = seriesColor(3, dark);
  const colE = seriesColor(1, dark);
  const yMax = 24;
  const x = (v: number) => PAD_L + ((W - PAD_L - PAD_R) * (v - 1)) / (MAX_N - 1);
  const y = (v: number) => PAD_T + (H - PAD_T - PAD_B) * (1 - Math.min(v, yMax) / yMax);
  const pts = Array.from({length: MAX_N}, (_, i) => `${x(i + 1).toFixed(1)},${y(amdahl(p, i + 1)).toFixed(1)}`).join(' ');
  const cap = ceiling(p);

  return (
    <VizPanel
      title="Speedup, ceiling and efficiency"
      hint="Press Play: processors grow from 1 to 64. The speedup curve bends away from the ideal line and flattens at the ceiling."
      legend={[
        {label: 'speedup S(N)', color: colS},
        {label: 'ideal S = N', color: colI},
        {label: 'efficiency marker', color: colE},
      ]}
      table={{
        columns: ['N', 'speedup', 'efficiency %'],
        rows: [1, 2, 4, 8, 16, 64].map((v) => [v, amdahl(p, v).toFixed(3), (efficiency(p, v) * 100).toFixed(1)]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            processors N
            <input type="range" min={1} max={MAX_N} value={n} aria-label="Number of processors" onChange={(e) => tick.setT(Number(e.target.value) - 1)} />
            <span className={s.value}>{n}</span>
          </label>
          <label className={s.control}>
            parallel share P (percent)
            <input type="range" min={0} max={99} step={1} value={pPct} aria-label="Parallel fraction in percent" onChange={(e) => setPPct(Number(e.target.value))} />
            <span className={s.value}>{pPct}</span>
          </label>
          <span className={s.value} aria-live="polite">
            N = {n}: speedup {amdahl(p, n).toFixed(3)} · efficiency {(efficiency(p, n) * 100).toFixed(1)} percent · ceiling {cap.toFixed(2)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Speedup at ${n} processors is ${amdahl(p, n).toFixed(2)}`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {[0, 8, 16, 24].map((v) => (
          <text key={v} className={s.tick} x={PAD_L - 6} y={y(v) + 4} textAnchor="end">
            {v}
          </text>
        ))}
        {[1, 16, 32, 48, 64].map((v) => (
          <text key={v} className={s.tick} x={x(v)} y={H - PAD_B + 16} textAnchor="middle">
            {v}
          </text>
        ))}
        <line x1={x(1)} y1={y(1)} x2={x(MAX_N)} y2={y(MAX_N)} stroke={colI} strokeDasharray="4 4" />
        <line x1={PAD_L} y1={y(cap)} x2={W - PAD_R} y2={y(cap)} className={s.grid} />
        <polyline points={pts} fill="none" stroke={colS} strokeWidth={2.2} />
        <line x1={x(n)} y1={PAD_T} x2={x(n)} y2={H - PAD_B} className={s.grid} />
        <circle cx={x(n)} cy={y(amdahl(p, n))} r={6} fill={colE} />
      </svg>
    </VizPanel>
  );
}
