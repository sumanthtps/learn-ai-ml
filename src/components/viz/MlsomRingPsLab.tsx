import {useState} from 'react';

import {psSeconds, ringSeconds} from './mlsomParallelMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 270;
const PAD_L = 130;

export default function MlsomRingPsLab() {
  const dark = useDarkViz();
  const [g, setG] = useState(32);
  const [mb, setMb] = useState(400);
  const [bw, setBw] = useState(10);
  const bytes = mb * 1e6;
  const ring = ringSeconds(g, bytes, bw);
  const shards = [1, 2, 4, 8, 16, 32];
  const rows = [{label: 'ring all-reduce', v: ring, c: seriesColor(2, dark)}, ...shards.map((sh) => ({label: `server, S = ${sh}`, v: psSeconds(g, sh, bytes, bw), c: seriesColor(sh === 1 ? 1 : 0, dark)}))];
  const max = Math.max(...rows.map((r) => r.v));
  const x = (v: number) => PAD_L + ((W - PAD_L - 80) * v) / max;

  return (
    <VizPanel
      title="Parameter server against ring all-reduce"
      hint="Defaults: 32 workers, a 400 MB gradient, 10 GB/s. The ring takes 0.078 s, one server shard 2.56 s: about 33 times slower."
      legend={[{label: 'ring', color: seriesColor(2, dark)}, {label: 'server, one shard', color: seriesColor(1, dark)}, {label: 'server, more shards', color: seriesColor(0, dark)}]}
      table={{columns: ['design', 'seconds'], rows: rows.map((r) => [r.label, r.v.toFixed(4)])}}
      controls={
        <>
          <label className={s.control}>
            workers G
            <input type="range" min={4} max={128} step={4} value={g} aria-label="Number of workers" onChange={(e) => setG(Number(e.target.value))} />
            <span className={s.value}>{g}</span>
          </label>
          <label className={s.control}>
            gradient size (MB)
            <input type="range" min={50} max={2000} step={50} value={mb} aria-label="Gradient size in megabytes" onChange={(e) => setMb(Number(e.target.value))} />
            <span className={s.value}>{mb}</span>
          </label>
          <label className={s.control}>
            bandwidth (GB/s)
            <input type="range" min={5} max={100} step={5} value={bw} aria-label="Link bandwidth in gigabytes per second" onChange={(e) => setBw(Number(e.target.value))} />
            <span className={s.value}>{bw}</span>
          </label>
          <span className={s.value} aria-live="polite">
            ring {ring.toFixed(4)} s · one server shard {psSeconds(g, 1, bytes, bw).toFixed(3)} s ({(psSeconds(g, 1, bytes, bw) / ring).toFixed(0)} times the ring)
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Time to combine one gradient for the ring and for a parameter server with 1 to 32 shards">
        {rows.map((r, i) => (
          <g key={r.label}>
            <text className={s.tick} x={PAD_L - 8} y={30 + i * 33} textAnchor="end">
              {r.label}
            </text>
            <rect x={PAD_L} y={14 + i * 33} width={Math.max(2, x(r.v) - PAD_L)} height={22} fill={r.c} rx={3} />
            <text className={s.tick} x={x(r.v) + 6} y={30 + i * 33}>
              {r.v.toFixed(3)} s
            </text>
          </g>
        ))}
      </svg>
    </VizPanel>
  );
}
