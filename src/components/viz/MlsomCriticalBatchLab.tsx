import {useState} from 'react';

import {samplesRatio, stepsRatio} from './mlsomParallelMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const PAD_L = 52;
const PAD_B = 40;

export default function MlsomCriticalBatchLab() {
  const dark = useDarkViz();
  const [noise, setNoise] = useState(1000);
  const [logB, setLogB] = useState(3);
  const b = Math.round(10 ** logB);
  const x = (lb: number) => PAD_L + ((W - PAD_L - 20) * (lb - 1)) / 4;
  const y = (v: number) => 16 + (H - 16 - PAD_B) * (1 - Math.log10(Math.min(Math.max(v, 1), 100)) / 2);
  const pts = (f: (bb: number) => number) =>
    Array.from({length: 81}, (_, i) => {
      const lb = 1 + (4 * i) / 80;
      return `${x(lb).toFixed(1)},${y(f(10 ** lb)).toFixed(1)}`;
    }).join(' ');
  const colS = seriesColor(0, dark);
  const colE = seriesColor(1, dark);

  return (
    <VizPanel
      title="Steps and samples against batch size"
      hint="Defaults: the noise scale is 1,000 and B = 1,000. Steps are 2 times the minimum and samples are 2 times the minimum: the balanced point."
      legend={[{label: 'steps S / Smin', color: colS}, {label: 'samples E / Emin', color: colE}]}
      table={{columns: ['batch B', 'S / Smin', 'E / Emin'], rows: [100, 1000, 10000].map((bb) => [bb, stepsRatio(bb, noise).toFixed(2), samplesRatio(bb, noise).toFixed(2)])}}
      controls={
        <>
          <label className={s.control}>
            noise scale B_noise
            <input type="range" min={250} max={8000} step={250} value={noise} aria-label="Gradient noise scale" onChange={(e) => setNoise(Number(e.target.value))} />
            <span className={s.value}>{noise}</span>
          </label>
          <label className={s.control}>
            batch size B
            <input type="range" min={1} max={5} step={0.05} value={logB} aria-label="Log10 of the batch size" onChange={(e) => setLogB(Number(e.target.value))} />
            <span className={s.value}>{b.toLocaleString()}</span>
          </label>
          <span className={s.value} aria-live="polite">
            B = {b.toLocaleString()}: steps {stepsRatio(b, noise).toFixed(2)} x minimum, samples {samplesRatio(b, noise).toFixed(2)} x minimum
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`At batch ${b} steps are ${stepsRatio(b, noise).toFixed(2)} times the minimum and samples ${samplesRatio(b, noise).toFixed(2)} times`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - 20} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={16} x2={PAD_L} y2={H - PAD_B} />
        {[1, 2, 3, 4, 5].map((e) => (
          <text key={e} className={s.tick} x={x(e)} y={H - PAD_B + 16} textAnchor="middle">
            {`10^${e}`}
          </text>
        ))}
        <line x1={x(Math.log10(noise))} y1={16} x2={x(Math.log10(noise))} y2={H - PAD_B} stroke={seriesColor(3, dark)} strokeDasharray="5 4" strokeWidth={2} />
        <polyline points={pts((bb) => stepsRatio(bb, noise))} fill="none" stroke={colS} strokeWidth={2.4} />
        <polyline points={pts((bb) => samplesRatio(bb, noise))} fill="none" stroke={colE} strokeWidth={2.4} />
        <circle cx={x(logB)} cy={y(stepsRatio(b, noise))} r={6} fill={colS} />
        <circle cx={x(logB)} cy={y(samplesRatio(b, noise))} r={6} fill={colE} />
      </svg>
    </VizPanel>
  );
}
