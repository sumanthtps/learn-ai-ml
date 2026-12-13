import {useMemo, useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {initialCentroids, KPoint, lloydStep, makePoints} from './mlsomParallelMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 380;
const ITER = 8;

type Frame = {centroids: KPoint[]; labels: number[]; evaluated: number; skipped: number; inertia: number};

export default function MlsomKmeansLab() {
  const dark = useDarkViz();
  const [k, setK] = useState(8);
  const [prune, setPrune] = useState(false);
  const points = useMemo(() => makePoints(7, 30), []);
  const frames = useMemo(() => {
    const out: Frame[] = [];
    let cents = initialCentroids(points, k, 3);
    let prev: number[] | null = null;
    for (let i = 0; i < ITER; i += 1) {
      const r = lloydStep(points, cents, prune, prev);
      out.push({centroids: cents, labels: r.labels, evaluated: r.evaluated, skipped: r.skipped, inertia: r.inertia});
      cents = r.centroids;
      prev = r.labels;
    }
    return out;
  }, [points, k, prune]);
  const tick = useTicker(ITER - 1, 900);
  const f = frames[tick.t];
  const x = (v: number) => 20 + ((W - 40) * v) / 15;
  const y = (v: number) => H - 20 - ((H - 40) * v) / 15;
  const total = frames.slice(0, tick.t + 1).reduce((a, fr) => a + fr.evaluated, 0);

  return (
    <VizPanel
      title="K-means with delivery hubs: Lloyd and Elkan pruning"
      hint="Press Step. Each customer joins the nearest hub, then each hub moves to the average of its customers. With pruning on, customers far inside their hub's safety radius skip the other distance checks and the labels stay identical."
      legend={[{label: 'customers, coloured by hub', color: seriesColor(0, dark)}]}
      table={{columns: ['iteration', 'distances computed', 'distances skipped', 'inertia'], rows: frames.map((fr, i) => [i + 1, fr.evaluated, fr.skipped, fr.inertia.toFixed(1)])}}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            hubs K
            <input type="range" min={2} max={8} value={k} aria-label="Number of hubs" onChange={(e) => { setK(Number(e.target.value)); tick.reset(); }} />
            <span className={s.value}>{k}</span>
          </label>
          <label className={s.control}>
            Elkan pruning
            <input type="checkbox" checked={prune} aria-label="Switch Elkan pruning on or off" onChange={(e) => setPrune(e.target.checked)} />
          </label>
          <span className={s.value} aria-live="polite">
            iteration {tick.t + 1}: {f.evaluated} distances computed, {f.skipped} skipped, inertia {f.inertia.toFixed(1)} · running total {total}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`K-means iteration ${tick.t + 1} with ${k} hubs`}>
        {points.map((p, i) => (
          <circle key={i} cx={x(p.x)} cy={y(p.y)} r={3.4} fill={seriesColor(f.labels[i] % 5, dark)} opacity={0.75} />
        ))}
        {f.centroids.map((c, j) => (
          <rect key={j} x={x(c.x) - 7} y={y(c.y) - 7} width={14} height={14} fill={seriesColor(j % 5, dark)} stroke="#000" strokeWidth={1.5} />
        ))}
      </svg>
    </VizPanel>
  );
}
