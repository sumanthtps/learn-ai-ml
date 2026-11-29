import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {strongTime} from './mlsoMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const PAD_L = 48;
const PAD_R = 20;
const PAD_T = 16;
const PAD_B = 40;
const MAX_N = 64;

export default function MlsoStrongScalingLab() {
  const dark = useDarkViz();
  const [t1, setT1] = useState(100);
  const [c, setC] = useState(2);
  const tick = useTicker(MAX_N - 1, 250);
  const n = tick.t + 1;
  const x = (v: number) => PAD_L + ((W - PAD_L - PAD_R) * (v - 1)) / (MAX_N - 1);
  const yMax = t1;
  const y = (v: number) => PAD_T + (H - PAD_T - PAD_B) * (1 - Math.min(v, yMax) / yMax);
  const model = Array.from({length: MAX_N}, (_, i) => `${x(i + 1).toFixed(1)},${y(strongTime(i + 1, t1, c)).toFixed(1)}`).join(' ');
  const ideal = Array.from({length: MAX_N}, (_, i) => `${x(i + 1).toFixed(1)},${y(t1 / (i + 1)).toFixed(1)}`).join(' ');
  const total = strongTime(n, t1, c);
  const nStar = (t1 * Math.LN2) / c;
  const colA = seriesColor(0, dark);
  const colB = seriesColor(1, dark);
  const colC = seriesColor(2, dark);

  return (
    <VizPanel
      title="Strong scaling: a fixed problem on more nodes"
      hint="Press Play to add nodes. Compute shrinks as 1/N, communication grows as log2 N, so there is a best node count."
      legend={[
        {label: 'ideal T(1)/N', color: colC},
        {label: 'with communication', color: colA},
      ]}
      table={{
        columns: ['nodes N', 'time (s)', 'speedup'],
        rows: [1, 2, 8, 16, 32, 35, 64].map((v) => [v, strongTime(v, t1, c).toFixed(2), (t1 / strongTime(v, t1, c)).toFixed(2)]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            nodes N
            <input type="range" min={1} max={MAX_N} value={n} aria-label="Number of nodes" onChange={(e) => tick.setT(Number(e.target.value) - 1)} />
            <span className={s.value}>{n}</span>
          </label>
          <label className={s.control}>
            single-node time (s)
            <input type="range" min={50} max={200} step={10} value={t1} aria-label="Single node time in seconds" onChange={(e) => setT1(Number(e.target.value))} />
            <span className={s.value}>{t1}</span>
          </label>
          <label className={s.control}>
            comm cost c (s per log2 N)
            <input type="range" min={0.5} max={6} step={0.5} value={c} aria-label="Communication cost coefficient" onChange={(e) => setC(Number(e.target.value))} />
            <span className={s.value}>{c}</span>
          </label>
          <span className={s.value} aria-live="polite">
            N = {n}: T = {total.toFixed(2)} s, speedup {(t1 / total).toFixed(2)}, efficiency {((t1 / total / n) * 100).toFixed(0)}% · best N about {nStar.toFixed(1)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`At ${n} nodes the time is ${total.toFixed(1)} seconds`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {[1, 16, 32, 48, 64].map((v) => (
          <text key={v} className={s.tick} x={x(v)} y={H - PAD_B + 16} textAnchor="middle">
            {v}
          </text>
        ))}
        <polyline points={ideal} fill="none" stroke={colC} strokeWidth={2} strokeDasharray="5 4" />
        <polyline points={model} fill="none" stroke={colA} strokeWidth={2.4} />
        <line x1={x(n)} y1={PAD_T} x2={x(n)} y2={H - PAD_B} className={s.grid} />
        <circle cx={x(n)} cy={y(total)} r={6} fill={colB} />
      </svg>
    </VizPanel>
  );
}
