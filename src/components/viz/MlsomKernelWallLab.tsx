import {useState} from 'react';

import {BYTES, formatBytes, gpusForBytes, kernelBytes, partitionBytes, randomFeatureBytes} from './mlsomParallelMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 250;
const PAD_L = 150;
const PAD_R = 24;
const LO = 6;
const HI = 14;

export default function MlsomKernelWallLab() {
  const dark = useDarkViz();
  const [logN, setLogN] = useState(6);
  const [prec, setPrec] = useState('FP32');
  const [parts, setParts] = useState(16);
  const [feat, setFeat] = useState(1000);
  const n = Math.round(10 ** logN);
  const b = BYTES[prec];
  const full = kernelBytes(n, b);
  const part = partitionBytes(n, parts, b);
  const rff = randomFeatureBytes(n, feat, 4);
  const gpu = 80e9;
  const rows = [
    {label: 'full kernel matrix', v: full, c: seriesColor(1, dark)},
    {label: `one of ${parts} cascade parts`, v: part, c: seriesColor(0, dark)},
    {label: `random features D=${feat}`, v: rff, c: seriesColor(2, dark)},
  ];
  const x = (v: number) => PAD_L + ((W - PAD_L - PAD_R) * (Math.log10(Math.max(v, 1e6)) - LO)) / (HI - LO);

  return (
    <VizPanel
      title="The kernel memory wall"
      hint="Defaults: one million samples in FP32. The full matrix is 4 TB, one of 16 cascade parts is 15.6 GB, and the random-feature matrix is 4 GB."
      legend={rows.map((r) => ({label: r.label, color: r.c}))}
      table={{
        columns: ['item', 'bytes', 'size'],
        rows: [...rows.map((r) => [r.label, r.v.toExponential(2), formatBytes(r.v)]), ['80 GB GPUs for the full matrix', gpusForBytes(full, gpu), '']],
      }}
      controls={
        <>
          <label className={s.control}>
            samples n
            <input type="range" min={3} max={6.5} step={0.1} value={logN} aria-label="Log10 of the number of samples" onChange={(e) => setLogN(Number(e.target.value))} />
            <span className={s.value}>{n.toLocaleString()}</span>
          </label>
          <label className={s.control}>
            precision
            <select value={prec} aria-label="Precision of the kernel values" onChange={(e) => setPrec(e.target.value)}>
              {Object.keys(BYTES).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            cascade parts P
            <input type="range" min={2} max={64} step={2} value={parts} aria-label="Number of cascade partitions" onChange={(e) => setParts(Number(e.target.value))} />
            <span className={s.value}>{parts}</span>
          </label>
          <label className={s.control}>
            random features D
            <input type="range" min={100} max={4000} step={100} value={feat} aria-label="Number of random features" onChange={(e) => setFeat(Number(e.target.value))} />
            <span className={s.value}>{feat}</span>
          </label>
          <span className={s.value} aria-live="polite">
            full matrix {formatBytes(full)} needs {gpusForBytes(full, gpu)} GPUs of 80 GB
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Full kernel matrix ${formatBytes(full)}, one cascade part ${formatBytes(part)}, random features ${formatBytes(rff)}`}>
        {[7, 9, 11, 13].map((e) => (
          <g key={e}>
            <line className={s.grid} x1={x(10 ** e)} y1={14} x2={x(10 ** e)} y2={H - 34} />
            <text className={s.tick} x={x(10 ** e)} y={H - 16} textAnchor="middle">
              {e === 7 ? '10 MB' : e === 9 ? '1 GB' : e === 11 ? '100 GB' : '10 TB'}
            </text>
          </g>
        ))}
        <line x1={x(gpu)} y1={14} x2={x(gpu)} y2={H - 34} stroke={seriesColor(3, dark)} strokeWidth={2} strokeDasharray="5 4" />
        <text className={s.tick} x={x(gpu) + 4} y={24}>
          one 80 GB GPU
        </text>
        {rows.map((r, i) => (
          <g key={r.label}>
            <text className={s.tick} x={PAD_L - 8} y={62 + i * 54} textAnchor="end">
              {r.label}
            </text>
            <rect x={PAD_L} y={44 + i * 54} width={Math.max(2, x(r.v) - PAD_L)} height={26} fill={r.c} rx={3} />
            <text className={s.tick} x={x(r.v) + 6} y={62 + i * 54}>
              {formatBytes(r.v)}
            </text>
          </g>
        ))}
      </svg>
    </VizPanel>
  );
}
