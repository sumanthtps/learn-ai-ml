import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {crossoverBytes, messageMicros} from './mlsomScaleMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const PAD_L = 56;
const PAD_R = 20;
const PAD_T = 16;
const PAD_B = 44;
const EXP_MIN = 2;
const EXP_MAX = 9;
const STEPS = 28;

function fmtBytes(b: number): string {
  if (b >= 1e9) return `${(b / 1e9).toFixed(1)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(1)} MB`;
  if (b >= 1e3) return `${(b / 1e3).toFixed(1)} KB`;
  return `${b.toFixed(0)} B`;
}

export default function MlsomMessageSizeLab() {
  const dark = useDarkViz();
  const [alpha, setAlpha] = useState(2);
  const [bw, setBw] = useState(50);
  const tick = useTicker(STEPS, 300);
  const e = EXP_MIN + ((EXP_MAX - EXP_MIN) * tick.t) / STEPS;
  const m = 10 ** e;
  const t = messageMicros(alpha, bw, m);
  const mStar = crossoverBytes(alpha, bw);
  const yLo = -1;
  const yHi = 6;
  const x = (ex: number) => PAD_L + ((W - PAD_L - PAD_R) * (ex - EXP_MIN)) / (EXP_MAX - EXP_MIN);
  const y = (micros: number) => {
    const v = Math.min(yHi, Math.max(yLo, Math.log10(micros)));
    return PAD_T + (H - PAD_T - PAD_B) * (1 - (v - yLo) / (yHi - yLo));
  };
  const curve = Array.from({length: 71}, (_, i) => {
    const ex = EXP_MIN + ((EXP_MAX - EXP_MIN) * i) / 70;
    return `${x(ex).toFixed(1)},${y(messageMicros(alpha, bw, 10 ** ex)).toFixed(1)}`;
  }).join(' ');
  const colA = seriesColor(0, dark);
  const colB = seriesColor(1, dark);
  const colC = seriesColor(2, dark);
  const bound = m < mStar ? 'latency-bound' : 'bandwidth-bound';

  return (
    <VizPanel
      title="The alpha-beta model: time to send one message"
      hint="Defaults: alpha = 2 µs, 50 GB/s. A 1 KB message takes 2.02 µs, a 100 MB message 2,002 µs, and the two terms are equal at m* = 100 KB."
      legend={[
        {label: 'T = alpha + beta m', color: colA},
        {label: 'crossover m* = alpha / beta', color: colC},
        {label: 'current message', color: colB},
      ]}
      table={{
        columns: ['message size', 'time (µs)', 'regime'],
        rows: [1e3, 1e5, 1e7, 1e8].map((b) => [fmtBytes(b), messageMicros(alpha, bw, b).toFixed(2), b < mStar ? 'latency-bound' : 'bandwidth-bound']),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            latency alpha (µs)
            <input type="range" min={0.5} max={20} step={0.5} value={alpha} aria-label="Latency alpha in microseconds" onChange={(ev) => setAlpha(Number(ev.target.value))} />
            <span className={s.value}>{alpha}</span>
          </label>
          <label className={s.control}>
            bandwidth (GB/s)
            <input type="range" min={1} max={400} step={1} value={bw} aria-label="Link bandwidth in gigabytes per second" onChange={(ev) => setBw(Number(ev.target.value))} />
            <span className={s.value}>{bw}</span>
          </label>
          <span className={s.value} aria-live="polite">
            m = {fmtBytes(m)}: T = {t.toFixed(2)} µs, {bound} · m* = {fmtBytes(mStar)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`A ${fmtBytes(m)} message takes ${t.toFixed(1)} microseconds`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {[2, 3, 4, 5, 6, 7, 8, 9].map((ex) => (
          <text key={ex} className={s.tick} x={x(ex)} y={H - PAD_B + 16} textAnchor="middle">
            {`1e${ex}`}
          </text>
        ))}
        {[0, 2, 4, 6].map((ex) => (
          <text key={ex} className={s.tick} x={PAD_L - 8} y={y(10 ** ex) + 4} textAnchor="end">
            {`1e${ex}`}
          </text>
        ))}
        <text className={s.axisLabel} x={(W + PAD_L) / 2} y={H - 6} textAnchor="middle">
          message size m (bytes)
        </text>
        <polyline points={curve} fill="none" stroke={colA} strokeWidth={2.4} />
        {Math.log10(mStar) >= EXP_MIN && Math.log10(mStar) <= EXP_MAX && (
          <line x1={x(Math.log10(mStar))} y1={PAD_T} x2={x(Math.log10(mStar))} y2={H - PAD_B} stroke={colC} strokeDasharray="5 4" strokeWidth={1.6} />
        )}
        <circle cx={x(e)} cy={y(t)} r={6} fill={colB} />
      </svg>
    </VizPanel>
  );
}
