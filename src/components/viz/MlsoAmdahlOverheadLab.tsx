import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {optimalN, stepTime} from './mlsoMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const PAD_L = 48;
const PAD_R = 20;
const PAD_T = 16;
const PAD_B = 70;
const MAX_N = 32;

export default function MlsoAmdahlOverheadLab() {
  const dark = useDarkViz();
  const [parallel, setParallel] = useState(285);
  const [c, setC] = useState(2);
  const serial = 300 - parallel;
  const tick = useTicker(MAX_N - 1, 350);
  const n = tick.t + 1;
  const colSerial = seriesColor(3, dark);
  const colComp = seriesColor(0, dark);
  const colOver = seriesColor(1, dark);
  const yMax = 320;
  const x = (v: number) => PAD_L + ((W - PAD_L - PAD_R) * (v - 1)) / (MAX_N - 1);
  const y = (v: number) => PAD_T + (H - PAD_T - PAD_B) * (1 - v / yMax);
  const pts = Array.from({length: MAX_N}, (_, i) => `${x(i + 1).toFixed(1)},${y(stepTime(i + 1, serial, parallel, c)).toFixed(1)}`).join(' ');
  const total = stepTime(n, serial, parallel, c);
  const best = Array.from({length: MAX_N}, (_, i) => i + 1).reduce((a, b) => (stepTime(b, serial, parallel, c) < stepTime(a, serial, parallel, c) ? b : a), 1);
  const barW = W - PAD_L - PAD_R;
  const part = (v: number) => (barW * v) / 320;
  const comp = parallel / n;
  const over = c * (n - 1);

  return (
    <VizPanel
      title="Why more processors can make a step slower"
      hint="Press Play: the marker adds one GPU at a time. The step time falls while the compute saved beats the overhead added, then rises."
      legend={[
        {label: 'sequential part', color: colSerial},
        {label: 'parallel compute / N', color: colComp},
        {label: 'all-reduce overhead c(N-1)', color: colOver},
      ]}
      table={{
        columns: ['GPUs N', 'step time (ms)', 'speedup'],
        rows: [1, 2, 4, 8, 11, 12, 13, 16, 32].map((v) => [v, stepTime(v, serial, parallel, c).toFixed(2), (300 / stepTime(v, serial, parallel, c)).toFixed(2)]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            GPUs N
            <input type="range" min={1} max={MAX_N} value={n} aria-label="Number of GPUs" onChange={(e) => tick.setT(Number(e.target.value) - 1)} />
            <span className={s.value}>{n}</span>
          </label>
          <label className={s.control}>
            parallel share (ms of 300)
            <input type="range" min={150} max={300} step={15} value={parallel} aria-label="Parallelisable milliseconds out of 300" onChange={(e) => setParallel(Number(e.target.value))} />
            <span className={s.value}>{parallel}</span>
          </label>
          <label className={s.control}>
            overhead c (ms)
            <input type="range" min={0.5} max={6} step={0.5} value={c} aria-label="All-reduce overhead per extra GPU in milliseconds" onChange={(e) => setC(Number(e.target.value))} />
            <span className={s.value}>{c}</span>
          </label>
          <span className={s.value} aria-live="polite">
            N = {n}: T = {total.toFixed(2)} ms, speedup {(300 / total).toFixed(2)} · best N = {best} · N* = {optimalN(parallel, c).toFixed(1)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Step time at ${n} GPUs is ${total.toFixed(1)} milliseconds`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {[0, 100, 200, 300].map((v) => (
          <text key={v} className={s.tick} x={PAD_L - 6} y={y(v) + 4} textAnchor="end">
            {v}
          </text>
        ))}
        {[1, 8, 16, 24, 32].map((v) => (
          <text key={v} className={s.tick} x={x(v)} y={H - PAD_B + 14} textAnchor="middle">
            {v}
          </text>
        ))}
        <polyline points={pts} fill="none" stroke={colComp} strokeWidth={2.2} />
        <line x1={x(n)} y1={PAD_T} x2={x(n)} y2={H - PAD_B} className={s.grid} />
        <circle cx={x(n)} cy={y(total)} r={6} fill={colOver} />
        <rect x={PAD_L} y={H - 44} width={part(serial)} height={20} fill={colSerial} />
        <rect x={PAD_L + part(serial)} y={H - 44} width={part(comp)} height={20} fill={colComp} />
        <rect x={PAD_L + part(serial) + part(comp)} y={H - 44} width={part(over)} height={20} fill={colOver} />
        <text className={s.tick} x={PAD_L} y={H - 8}>
          one step: {serial.toFixed(0)} + {comp.toFixed(1)} + {over.toFixed(1)} = {total.toFixed(1)} ms
        </text>
      </svg>
    </VizPanel>
  );
}
