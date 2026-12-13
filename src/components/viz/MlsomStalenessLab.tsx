import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {asyncRate, syncRate, workerTimes} from './mlsomParallelMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const PAD_L = 90;
const SPAN = 6;
const FRAMES = 60;

export default function MlsomStalenessLab() {
  const dark = useDarkViz();
  const [workers, setWorkers] = useState(4);
  const [slow, setSlow] = useState(1.5);
  const tick = useTicker(FRAMES, 120);
  const now = (tick.t / FRAMES) * SPAN;
  const times = workerTimes(workers, slow);
  const x = (v: number) => PAD_L + ((W - PAD_L - 20) * v) / SPAN;
  const rowH = Math.min(22, 220 / (2 * workers + 2));
  const barrier = Math.max(...times);
  const H = 40 + 2 * workers * rowH + 70;
  const colA = seriesColor(0, dark);
  const colS = seriesColor(1, dark);
  const doneAsync = times.map((tt) => Math.floor(now / tt));
  const doneSync = Math.floor(now / barrier) * workers;

  return (
    <VizPanel
      title="Synchronous against asynchronous workers"
      hint="Defaults: four workers, three take 1.0 s per update and one takes 1.5 s. Synchronous gives 2.67 updates per second, asynchronous 3.67, which is 37.5 percent more."
      legend={[{label: 'update done', color: colA}, {label: 'slow worker', color: colS}]}
      table={{
        columns: ['mode', 'updates per second'],
        rows: [['synchronous', syncRate(times).toFixed(2)], ['asynchronous', asyncRate(times).toFixed(2)], ['staleness tau, about G - 1', workers - 1]],
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            workers G
            <input type="range" min={2} max={8} value={workers} aria-label="Number of workers" onChange={(e) => setWorkers(Number(e.target.value))} />
            <span className={s.value}>{workers}</span>
          </label>
          <label className={s.control}>
            slow worker time (s)
            <input type="range" min={1} max={3} step={0.25} value={slow} aria-label="Time per update of the slowest worker" onChange={(e) => setSlow(Number(e.target.value))} />
            <span className={s.value}>{slow}</span>
          </label>
          <span className={s.value} aria-live="polite">
            sync {syncRate(times).toFixed(2)} updates/s · async {asyncRate(times).toFixed(2)} updates/s ({((asyncRate(times) / syncRate(times) - 1) * 100).toFixed(1)}% more) · staleness about {workers - 1}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Update ticks of each worker with and without a barrier">
        <text className={s.tick} x={PAD_L - 8} y={20} textAnchor="end">
          sync: wait for slowest
        </text>
        {times.map((tt, i) => (
          <g key={`s${i}`}>
            <text className={s.tick} x={PAD_L - 8} y={34 + i * rowH + rowH * 0.7} textAnchor="end">
              w{i + 1}
            </text>
            {Array.from({length: Math.floor(SPAN / barrier) + 1}, (_, r) => {
              const start = r * barrier;
              const w = Math.min(tt, SPAN - start);
              if (w <= 0) return null;
              return <rect key={r} x={x(start)} y={30 + i * rowH} width={Math.max(0, x(start + w) - x(start) - 1)} height={rowH - 3} fill={i === workers - 1 ? colS : colA} opacity={start + tt <= now ? 1 : 0.25} />;
            })}
          </g>
        ))}
        <text className={s.tick} x={PAD_L - 8} y={44 + workers * rowH} textAnchor="end">
          async: no barrier
        </text>
        {times.map((tt, i) => (
          <g key={`a${i}`}>
            {Array.from({length: Math.ceil(SPAN / tt)}, (_, r) => {
              const start = r * tt;
              const w = Math.min(tt, SPAN - start);
              return <rect key={r} x={x(start)} y={50 + (workers + i) * rowH} width={Math.max(0, x(start + w) - x(start) - 1)} height={rowH - 3} fill={i === workers - 1 ? colS : colA} opacity={start + tt <= now ? 1 : 0.25} />;
            })}
          </g>
        ))}
        <line x1={x(now)} y1={24} x2={x(now)} y2={H - 40} stroke={seriesColor(3, dark)} strokeWidth={2} />
        <text className={s.tick} x={PAD_L} y={H - 14}>
          t = {now.toFixed(1)} s: sync updates {doneSync}, async updates {doneAsync.reduce((a, b) => a + b, 0)}
        </text>
      </svg>
    </VizPanel>
  );
}
