import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {gpusFor, kvTotalGb, weightsGb} from './mlsomMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 260;
const STEPS = 20;

export default function MlsomMemoryFitLab() {
  const dark = useDarkViz();
  const [params, setParams] = useState(3000);
  const [bytes, setBytes] = useState(1);
  const [gpuGb, setGpuGb] = useState(100);
  const [kvGb, setKvGb] = useState(2);
  const tick = useTicker(STEPS, 300);
  const users = tick.t * 5000;
  const w = weightsGb(params, bytes);
  const kv = kvTotalGb(users, kvGb);
  const gw = gpusFor(w, gpuGb);
  const gk = gpusFor(kv, gpuGb);
  const total = w + kv;
  const scale = (v: number) => (v / Math.max(total, 1)) * (W - 80);
  const colW = seriesColor(0, dark);
  const colK = seriesColor(1, dark);

  return (
    <VizPanel
      title="How many GPUs just to hold a model and its users"
      hint="Press Play: the number of users grows by 5000 per step. The weights bar stays fixed and the cache bar grows."
      legend={[
        {label: 'model weights', color: colW},
        {label: 'KV cache for all users', color: colK},
      ]}
      table={{
        columns: ['users', 'weights GB', 'cache GB', 'GPUs for weights', 'GPUs for cache'],
        rows: [0, 25000, 50000, 100000].map((u) => [u, w, kvTotalGb(u, kvGb), gw, gpusFor(kvTotalGb(u, kvGb), gpuGb)]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            parameters (billions)
            <input type="range" min={30} max={3000} step={30} value={params} aria-label="Parameters in billions" onChange={(e) => setParams(Number(e.target.value))} />
            <span className={s.value}>{params}</span>
          </label>
          <label className={s.control}>
            bytes per parameter
            <input type="range" min={0.5} max={4} step={0.5} value={bytes} aria-label="Bytes per parameter" onChange={(e) => setBytes(Number(e.target.value))} />
            <span className={s.value}>{bytes}</span>
          </label>
          <label className={s.control}>
            GPU memory (GB)
            <input type="range" min={40} max={200} step={10} value={gpuGb} aria-label="Memory per GPU in gigabytes" onChange={(e) => setGpuGb(Number(e.target.value))} />
            <span className={s.value}>{gpuGb}</span>
          </label>
          <label className={s.control}>
            cache per user (GB)
            <input type="range" min={0.5} max={4} step={0.5} value={kvGb} aria-label="Cache per user in gigabytes" onChange={(e) => setKvGb(Number(e.target.value))} />
            <span className={s.value}>{kvGb}</span>
          </label>
          <span className={s.value} aria-live="polite">
            weights {w} GB need {gw} GPUs · {users} users need {kv} GB, {gk} GPUs
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Weights ${w} gigabytes and cache ${kv} gigabytes`}>
        <rect x={40} y={60} width={scale(w)} height={40} fill={colW} />
        <rect x={40 + scale(w)} y={60} width={scale(kv)} height={40} fill={colK} />
        <text className={s.tick} x={40} y={50}>
          one bar: {w} GB weights + {kv} GB cache = {total} GB
        </text>
        <text className={s.tick} x={40} y={140}>
          GPUs of {gpuGb} GB for weights: {gw}
        </text>
        <text className={s.tick} x={40} y={165}>
          GPUs of {gpuGb} GB for the cache: {gk}
        </text>
      </svg>
    </VizPanel>
  );
}
