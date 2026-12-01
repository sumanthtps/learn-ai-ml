import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {expectedCollidingPairs, sumSquares} from './mlsomTrees';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 280;
const PAD_L = 56;
const PAD_R = 20;
const PAD_T = 16;
const PAD_B = 50;
const MAX_K = 64;
const BIN_CHOICES = [16, 64, 256, 1024];

export default function MlsomCollisionLab() {
  const dark = useDarkViz();
  const [bins, setBins] = useState(256);
  const [hot, setHot] = useState(70);
  const tick = useTicker(MAX_K - 2, 250);
  const [started, setStarted] = useState(false);
  const k = started || tick.t > 0 ? tick.t + 2 : 32;
  const share = hot / 100;
  const cur = expectedCollidingPairs(k, bins, share);
  const flat = expectedCollidingPairs(k, bins, 0);
  const yMax = Math.max(expectedCollidingPairs(MAX_K, bins, share), 1);
  const x = (v: number) => PAD_L + ((W - PAD_L - PAD_R) * (v - 2)) / (MAX_K - 2);
  const yv = (v: number) => PAD_T + (H - PAD_T - PAD_B) * (1 - v / yMax);
  const line = (sh: number) => Array.from({length: MAX_K - 1}, (_, i) => `${x(i + 2).toFixed(1)},${yv(expectedCollidingPairs(i + 2, bins, sh)).toFixed(1)}`).join(' ');

  return (
    <VizPanel
      title="Atomic collisions on a shared histogram"
      hint="Threads that pick the same histogram bin in the same step must queue. The curve shows the expected number of colliding pairs as the number of threads grows."
      legend={[
        {label: `skewed: ${hot}% of samples in one bin`, color: seriesColor(1, dark)},
        {label: 'uniform bins', color: seriesColor(0, dark)},
      ]}
      table={{
        columns: ['threads', 'bins', 'hot share', 'sum of p squared', 'expected colliding pairs'],
        rows: [
          [32, 256, '0%', sumSquares(256, 0).toFixed(5), expectedCollidingPairs(32, 256, 0).toFixed(4)],
          [32, 256, '70%', sumSquares(256, 0.7).toFixed(5), expectedCollidingPairs(32, 256, 0.7).toFixed(2)],
          [32, 1024, '70%', sumSquares(1024, 0.7).toFixed(5), expectedCollidingPairs(32, 1024, 0.7).toFixed(2)],
          [64, 256, '0%', sumSquares(256, 0).toFixed(5), expectedCollidingPairs(64, 256, 0).toFixed(3)],
        ],
      }}
      controls={
        <>
          <PlayBar {...tick} playing={tick.playing} toggle={() => { setStarted(true); tick.toggle(); }} />
          <label className={s.control}>
            threads k
            <input type="range" min={2} max={MAX_K} value={k} aria-label="Number of threads updating the histogram" onChange={(e) => { setStarted(true); tick.setT(Number(e.target.value) - 2); }} />
            <span className={s.value}>{k}</span>
          </label>
          <label className={s.control}>
            bins B
            <select className={s.select} value={bins} aria-label="Number of histogram bins" onChange={(e) => setBins(Number(e.target.value))}>
              {BIN_CHOICES.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            hot-bin share (%)
            <input type="range" min={0} max={90} step={10} value={hot} aria-label="Percentage of samples falling in one bin" onChange={(e) => setHot(Number(e.target.value))} />
            <span className={s.value}>{hot}</span>
          </label>
          <span className={s.value} aria-live="polite">
            k = {k}, B = {bins}: pairs {(k * (k - 1)) / 2} · skewed {cur.toFixed(2)} · uniform {flat.toFixed(4)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Expected colliding pairs ${cur.toFixed(1)} with ${k} threads and ${bins} bins`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {[0, 0.5, 1].map((f) => (
          <text key={f} className={s.tick} x={PAD_L - 6} y={yv(f * yMax) + 4} textAnchor="end">
            {(f * yMax).toFixed(f === 0 ? 0 : yMax < 10 ? 2 : 0)}
          </text>
        ))}
        {[2, 16, 32, 48, 64].map((v) => (
          <text key={v} className={s.tick} x={x(v)} y={H - PAD_B + 16} textAnchor="middle">
            {v}
          </text>
        ))}
        <polyline points={line(share)} fill="none" stroke={seriesColor(1, dark)} strokeWidth={2.2} />
        <polyline points={line(0)} fill="none" stroke={seriesColor(0, dark)} strokeWidth={2.2} />
        <line x1={x(k)} y1={PAD_T} x2={x(k)} y2={H - PAD_B} className={s.grid} />
        <circle cx={x(k)} cy={yv(cur)} r={6} fill={seriesColor(1, dark)} />
        <circle cx={x(k)} cy={yv(flat)} r={6} fill={seriesColor(0, dark)} />
        <text className={s.tick} x={PAD_L} y={H - 10}>
          threads per step (a warp has 32)
        </text>
      </svg>
    </VizPanel>
  );
}
