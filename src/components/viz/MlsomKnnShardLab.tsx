import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {knnPoints, knnSpeedup, localTopK, mergeRounds} from './mlsomScaleMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 320;
const N = 20;
const QX = 4.6;
const QY = 4.4;
const SEED = 7;
const PLOT = 280;
const X0 = 30;
const Y0 = 20;

export default function MlsomKnnShardLab() {
  const dark = useDarkViz();
  const [workers, setWorkers] = useState(4);
  const [k, setK] = useState(3);
  const pts = knnPoints(N, SEED, QX, QY);
  const perWorker = Math.ceil(N / workers);
  const rounds = mergeRounds(workers);
  const total = perWorker + rounds;
  const tick = useTicker(total, 700);
  const t = tick.t;
  const local = localTopK(pts, workers, k);
  const globalTop = [...pts.keys()].sort((a, b) => pts[a].d - pts[b].d).slice(0, k);
  const done = (i: number) => Math.floor(i / workers) < Math.min(t, perWorker);
  const inMerge = t > perWorker;
  const finished = t >= total;
  const px = (v: number) => X0 + (PLOT * (v - 1)) / 8;
  const py = (v: number) => Y0 + PLOT - (PLOT * (v - 1)) / 8;
  const votes = globalTop.reduce((a, i) => a + pts[i].label, 0);
  const predicted = votes * 2 > k ? 1 : 0;
  const speed = knnSpeedup(N, workers);

  return (
    <VizPanel
      title="Parallel kNN: shard the distances, then merge the local top-k"
      hint="Default: 20 training points on 4 workers. Each worker computes 5 distances (5 steps), then 2 merge rounds: 7 steps instead of 20, a speedup of about 2.86."
      legend={Array.from({length: workers}, (_, w) => ({label: `worker ${w + 1}`, color: seriesColor(w % 5, dark)}))}
      table={{
        columns: ['worker', 'samples', `local top-${k} (index: squared distance)`],
        rows: local.map((ids, w) => [w + 1, pts.filter((_, i) => i % workers === w).length, ids.map((i) => `${i}: ${pts[i].d.toFixed(2)}`).join(', ')]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            workers P
            <select className={s.select} value={workers} aria-label="Number of workers" onChange={(ev) => { setWorkers(Number(ev.target.value)); tick.reset(); }}>
              {[1, 2, 4, 5].map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            k
            <input type="range" min={1} max={7} step={2} value={k} aria-label="Number of neighbours k" onChange={(ev) => setK(Number(ev.target.value))} />
            <span className={s.value}>{k}</span>
          </label>
          <span className={s.value} aria-live="polite">
            step {t} of {total} ({perWorker} distance steps + {rounds} merge rounds) · speedup {speed.toFixed(2)} on {workers} worker{workers > 1 ? 's' : ''}
            {finished ? ` · vote: class ${predicted === 0 ? 'A' : 'B'}` : ''}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Step ${t} of ${total}`}>
        <rect x={X0} y={Y0} width={PLOT} height={PLOT} fill="none" className={s.grid} />
        {pts.map((p, i) => {
          const col = seriesColor((i % workers) % 5, dark);
          const chosen = finished && globalTop.includes(i);
          return (
            <g key={i}>
              {done(i) && <line x1={px(QX)} y1={py(QY)} x2={px(p.x)} y2={py(p.y)} stroke={col} strokeOpacity={0.35} strokeWidth={1} />}
              <circle cx={px(p.x)} cy={py(p.y)} r={chosen ? 9 : 6} fill={done(i) ? col : 'none'} stroke={col} strokeWidth={2} />
              <text className={s.dataLabel} x={px(p.x) + 9} y={py(p.y) - 6}>
                {p.label === 0 ? 'A' : 'B'}
              </text>
            </g>
          );
        })}
        <rect x={px(QX) - 6} y={py(QY) - 6} width={12} height={12} fill={seriesColor(4, dark)} />
        {Array.from({length: workers}, (_, w) => (
          <g key={w}>
            <rect x={340} y={30 + w * 40} width={Math.min(t, perWorker) * (200 / perWorker)} height={22} fill={seriesColor(w % 5, dark)} opacity={0.8} />
            <text className={s.tick} x={336} y={46 + w * 40} textAnchor="end">
              {`W${w + 1}`}
            </text>
          </g>
        ))}
        <text className={s.tick} x={340} y={30 + workers * 40 + 18}>
          {inMerge ? `merge round ${Math.min(t - perWorker, rounds)} of ${rounds}: ${workers * k} candidates` : 'computing distances in parallel'}
        </text>
        {finished && (
          <text className={s.tick} x={340} y={30 + workers * 40 + 40}>
            {`global top-${k}: ${globalTop.join(', ')}`}
          </text>
        )}
      </svg>
    </VizPanel>
  );
}
