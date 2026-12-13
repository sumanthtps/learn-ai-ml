import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {TPU_GENS, attainableTops, ridgePoint} from './mlsomScaleMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const PAD_L = 60;
const PAD_R = 20;
const PAD_T = 16;
const PAD_B = 44;
const I_MIN = 0;
const I_MAX = 4;
const T_MIN = 0;
const T_MAX = 4.2;
const STEPS = 40;

export default function MlsomRidgeLab() {
  const dark = useDarkViz();
  const [gi, setGi] = useState(0);
  const g = TPU_GENS[gi];
  const tick = useTicker(STEPS, 220);
  const li = I_MIN + ((I_MAX - I_MIN) * tick.t) / STEPS;
  const intensity = 10 ** li;
  const got = attainableTops(g, intensity);
  const ridge = ridgePoint(g);
  const x = (l: number) => PAD_L + ((W - PAD_L - PAD_R) * (l - I_MIN)) / (I_MAX - I_MIN);
  const y = (tops: number) => {
    const v = Math.min(T_MAX, Math.max(T_MIN, Math.log10(tops)));
    return PAD_T + (H - PAD_T - PAD_B) * (1 - (v - T_MIN) / (T_MAX - T_MIN));
  };
  const roof = Array.from({length: 81}, (_, i) => {
    const l = I_MIN + ((I_MAX - I_MIN) * i) / 80;
    return `${x(l).toFixed(1)},${y(attainableTops(g, 10 ** l)).toFixed(1)}`;
  }).join(' ');
  const colA = seriesColor(0, dark);
  const colB = seriesColor(1, dark);
  const colC = seriesColor(2, dark);
  const share = (got / g.peakTops) * 100;

  return (
    <VizPanel
      title="Roofline of one TPU generation: is the chip fed?"
      hint="Default TPU v1: 92 TOPS and 34 GB/s give a ridge point of about 2,706 operations per byte. Below the ridge the chip waits for memory."
      legend={[
        {label: `roofline of ${g.name} (${g.precision})`, color: colA},
        {label: 'ridge point F / B', color: colC},
        {label: 'your kernel', color: colB},
      ]}
      table={{
        columns: ['generation', 'peak (T ops/s)', 'bandwidth (GB/s)', 'ridge (ops/byte)', 'precision'],
        rows: TPU_GENS.map((t) => [t.name, t.peakTops, t.gbPerSec, ridgePoint(t).toFixed(0), t.precision]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            generation
            <select className={s.select} value={gi} aria-label="TPU generation" onChange={(ev) => setGi(Number(ev.target.value))}>
              {TPU_GENS.map((t, i) => (
                <option key={t.name} value={i}>
                  {t.name}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            intensity (ops per byte)
            <input type="range" min={0} max={STEPS} value={tick.t} aria-label="Arithmetic intensity, log scale" onChange={(ev) => tick.setT(Number(ev.target.value))} />
            <span className={s.value}>{intensity.toFixed(0)}</span>
          </label>
          <span className={s.value} aria-live="polite">
            {g.name}: ridge {ridge.toFixed(0)} ops/byte · at {intensity.toFixed(0)} ops/byte you get {got.toFixed(1)} T ops/s ({share.toFixed(0)}% of peak)
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${g.name} reaches ${share.toFixed(0)} percent of peak at ${intensity.toFixed(0)} operations per byte`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {[0, 1, 2, 3, 4].map((l) => (
          <text key={l} className={s.tick} x={x(l)} y={H - PAD_B + 16} textAnchor="middle">
            {10 ** l}
          </text>
        ))}
        {[0, 1, 2, 3, 4].map((l) => (
          <text key={l} className={s.tick} x={PAD_L - 8} y={y(10 ** l) + 4} textAnchor="end">
            {10 ** l}
          </text>
        ))}
        <text className={s.axisLabel} x={(W + PAD_L) / 2} y={H - 6} textAnchor="middle">
          operations per byte moved (log scale)
        </text>
        <polyline points={roof} fill="none" stroke={colA} strokeWidth={2.4} />
        {Math.log10(ridge) <= I_MAX && <line x1={x(Math.log10(ridge))} y1={PAD_T} x2={x(Math.log10(ridge))} y2={H - PAD_B} stroke={colC} strokeDasharray="5 4" strokeWidth={1.6} />}
        <circle cx={x(li)} cy={y(got)} r={6} fill={colB} />
      </svg>
    </VizPanel>
  );
}
