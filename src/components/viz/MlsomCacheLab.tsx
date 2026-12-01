import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {emat, hitFromStep, missShare} from './mlsomCacheMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const PAD_L = 52;
const PAD_R = 20;
const PAD_T = 16;
const PAD_B = 40;
const MAX_STEP = 50;

export default function MlsomCacheLab() {
  const dark = useDarkViz();
  const [tCache, setTCache] = useState(2);
  const [tMemory, setTMemory] = useState(100);
  const tick = useTicker(MAX_STEP, 200);
  const hit = hitFromStep(tick.t);
  const value = emat(hit, tCache, tMemory);
  const floor = emat(1, tCache, tMemory);
  const yMax = emat(1 - MAX_STEP / 100, tCache, tMemory);
  const x = (h: number) => PAD_L + ((W - PAD_L - PAD_R) * (1 - h)) / (MAX_STEP / 100);
  const y = (v: number) => PAD_T + (H - PAD_T - PAD_B) * (1 - v / yMax);
  const line = Array.from({length: MAX_STEP + 1}, (_, i) => {
    const h = hitFromStep(i);
    return `${x(h).toFixed(1)},${y(emat(h, tCache, tMemory)).toFixed(1)}`;
  }).join(' ');
  const colA = seriesColor(0, dark);
  const colB = seriesColor(1, dark);
  const colC = seriesColor(2, dark);

  return (
    <VizPanel
      title="Effective memory access time as the hit rate falls"
      hint="Press Play to lower the hit rate one point at a time. Every missing point of hit rate adds about one memory access time divided by one hundred."
      legend={[
        {label: 'EMAT', color: colA},
        {label: 'all-hits floor', color: colC},
      ]}
      table={{
        columns: ['hit rate', 'EMAT (ns)', 'share of time spent on misses'],
        rows: [1, 0.99, 0.95, 0.9, 0.8, 0.5].map((h) => [h.toFixed(2), emat(h, tCache, tMemory).toFixed(2), `${(missShare(h, tCache, tMemory) * 100).toFixed(0)}%`]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            hit rate (%)
            <input type="range" min={50} max={100} value={Math.round(hit * 100)} aria-label="Cache hit rate in percent" onChange={(e) => tick.setT(100 - Number(e.target.value))} />
            <span className={s.value}>{Math.round(hit * 100)}</span>
          </label>
          <label className={s.control}>
            cache time (ns)
            <input type="range" min={1} max={5} step={0.5} value={tCache} aria-label="Cache access time in nanoseconds" onChange={(e) => setTCache(Number(e.target.value))} />
            <span className={s.value}>{tCache}</span>
          </label>
          <label className={s.control}>
            memory time (ns)
            <input type="range" min={50} max={300} step={10} value={tMemory} aria-label="Memory access time in nanoseconds" onChange={(e) => setTMemory(Number(e.target.value))} />
            <span className={s.value}>{tMemory}</span>
          </label>
          <span className={s.value} aria-live="polite">
            hit rate {hit.toFixed(2)}: EMAT {value.toFixed(2)} ns, {(value / floor).toFixed(1)} times the all-hits floor, {(missShare(hit, tCache, tMemory) * 100).toFixed(0)}% of the time is spent on misses
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`At hit rate ${hit.toFixed(2)} the effective memory access time is ${value.toFixed(1)} nanoseconds`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {[1, 0.9, 0.8, 0.7, 0.6, 0.5].map((h) => (
          <text key={h} className={s.tick} x={x(h)} y={H - PAD_B + 16} textAnchor="middle">
            {h.toFixed(1)}
          </text>
        ))}
        <text className={s.tick} x={PAD_L - 6} y={y(0) + 4} textAnchor="end">
          0
        </text>
        <text className={s.tick} x={PAD_L - 6} y={y(yMax) + 4} textAnchor="end">
          {yMax.toFixed(0)}
        </text>
        <line x1={PAD_L} y1={y(floor)} x2={W - PAD_R} y2={y(floor)} stroke={colC} strokeWidth={2} strokeDasharray="5 4" />
        <polyline points={line} fill="none" stroke={colA} strokeWidth={2.4} />
        <line x1={x(hit)} y1={PAD_T} x2={x(hit)} y2={H - PAD_B} className={s.grid} />
        <circle cx={x(hit)} cy={y(value)} r={6} fill={colB} />
      </svg>
    </VizPanel>
  );
}
