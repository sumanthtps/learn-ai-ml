import {useState} from 'react';

import {mirageRows, mirageSteps} from './bitsMirageMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 280;
const PAD_L = 56;
const PAD_R = 20;
const PAD_T = 16;
const PAD_B = 44;
const LOG_MIN = -10;

function label(params: number): string {
  const e = Math.floor(Math.log10(params) + 1e-9);
  const m = Math.round(params / 10 ** e);
  return `${m}e${e}`;
}

export default function BitsMirageLab() {
  const dark = useDarkViz();
  const [length, setLength] = useState(10);
  const [scale, setScale] = useState<'linear' | 'log'>('linear');

  const rows = mirageRows(length);
  const steps = mirageSteps(length);
  const x = (i: number) => PAD_L + ((W - PAD_L - PAD_R) * i) / (rows.length - 1);
  const inner = H - PAD_T - PAD_B;
  const y = (v: number) =>
    scale === 'linear' ? PAD_T + inner * (1 - v) : PAD_T + inner * (Math.max(LOG_MIN, Math.log10(Math.max(v, 1e-12))) / LOG_MIN);
  const colToken = seriesColor(0, dark);
  const colExact = seriesColor(1, dark);
  const path = (key: 'perToken' | 'exact') => rows.map((r, i) => `${x(i).toFixed(1)},${y(r[key]).toFixed(1)}`).join(' ');
  const ticks = scale === 'linear' ? [0, 0.25, 0.5, 0.75, 1] : [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1];

  return (
    <VizPanel
      title="A smooth skill scored all-or-nothing"
      hint="Per-token accuracy rises by the same amount at every model size. Exact match needs every token of the answer right, so it multiplies the chances. Switch to a log scale to see that the exact-match curve is smooth too."
      legend={[
        {label: 'per-token accuracy', color: colToken},
        {label: `exact match on a ${length}-token answer`, color: colExact},
      ]}
      table={{
        columns: ['parameters', 'per-token', 'exact match'],
        rows: rows.map((r) => [label(r.params), r.perToken.toFixed(3), r.exact.toFixed(4)]),
      }}
      controls={
        <>
          <label className={s.control}>
            answer length
            <input type="range" min={1} max={30} step={1} value={length} aria-label="Answer length in tokens" onChange={(e) => setLength(Number(e.target.value))} />
            <span className={s.value}>{length} tokens</span>
          </label>
          <label className={s.control}>
            y axis
            <select className={s.select} value={scale} aria-label="Scale of the score axis" onChange={(e) => setScale(e.target.value as 'linear' | 'log')}>
              <option value="linear">linear</option>
              <option value="log">log</option>
            </select>
          </label>
          <span className={s.value} aria-live="polite">
            per-token rises by at least {steps.minTokenStep.toFixed(3)} per step · exact match rises by {steps.firstExactStep.toFixed(4)} at the first step and {steps.lastExactStep.toFixed(4)} at the last
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Per-token accuracy and exact match over nine model sizes for a ${length}-token answer; exact match rises by ${steps.firstExactStep.toFixed(4)} at the first step and ${steps.lastExactStep.toFixed(4)} at the last`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {ticks.map((v) => (
          <g key={v}>
            <line className={s.grid} x1={PAD_L} y1={y(v)} x2={W - PAD_R} y2={y(v)} />
            <text className={s.tick} x={PAD_L - 6} y={y(v) + 4} textAnchor="end">
              {scale === 'linear' ? v.toFixed(2) : `1e${Math.round(Math.log10(v))}`}
            </text>
          </g>
        ))}
        <polyline points={path('perToken')} fill="none" stroke={colToken} strokeWidth={2.2} />
        <polyline points={path('exact')} fill="none" stroke={colExact} strokeWidth={2.2} />
        {rows.map((r, i) => (
          <g key={r.params}>
            <circle cx={x(i)} cy={y(r.perToken)} r={3.5} fill={colToken} />
            <circle cx={x(i)} cy={y(r.exact)} r={3.5} fill={colExact} />
            <text className={s.tick} x={x(i)} y={H - PAD_B + 16} textAnchor="middle">
              {label(r.params)}
            </text>
          </g>
        ))}
        <text className={s.axisLabel} x={(PAD_L + W - PAD_R) / 2} y={H - 6} textAnchor="middle">
          model parameters
        </text>
      </svg>
    </VizPanel>
  );
}
