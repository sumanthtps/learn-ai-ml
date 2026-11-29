import {useState} from 'react';

import {CPT_DEFAULTS, cptMean, cptSchedule, sci} from './bitsCptMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 260;
const PAD_L = 56;
const PAD_R = 16;
const PAD_T = 16;
const PAD_B = 40;
const PEAKS = [1e-4, 3e-4, 1e-3];
const PRINTED_STEPS = [0, 49, 99, 100, 300, 550, 800, 999, 1000, 1024, 1049, 1200, 1499];

export default function BitsCptScheduleLab() {
  const dark = useDarkViz();
  const [peak, setPeak] = useState(CPT_DEFAULTS.peak);
  const [preWarmup, setPreWarmup] = useState(CPT_DEFAULTS.preWarmup);
  const [cptPeak, setCptPeak] = useState(CPT_DEFAULTS.cptPeak);
  const [cptWarmup, setCptWarmup] = useState(CPT_DEFAULTS.cptWarmup);
  const [rewarm, setRewarm] = useState(CPT_DEFAULTS.rewarm);
  const [step, setStep] = useState(49);

  const settings = {...CPT_DEFAULTS, peak, preWarmup, cptPeak, cptWarmup, rewarm};
  const lr = cptSchedule(settings);
  const total = lr.length;
  const top = rewarm ? Math.max(peak, cptPeak) : peak;
  const x = (t: number) => PAD_L + ((W - PAD_L - PAD_R) * t) / (total - 1);
  const y = (v: number) => PAD_T + (H - PAD_T - PAD_B) * (1 - v / top);
  const points = lr
    .map((v, t) => (t % 3 === 0 || t === CPT_DEFAULTS.preSteps - 1 || t === CPT_DEFAULTS.preSteps ? `${x(t).toFixed(1)},${y(v).toFixed(1)}` : ''))
    .filter(Boolean)
    .join(' ');
  const line = seriesColor(3, dark);
  const marker = seriesColor(1, dark);
  const boundary = seriesColor(2, dark);
  const endOfPre = lr[CPT_DEFAULTS.preSteps - 1];
  const mean = cptMean(settings);
  const stage = step < CPT_DEFAULTS.preSteps ? 'pre-training' : 'continued pre-training';

  return (
    <VizPanel
      title="The learning rate across pre-training and continued pre-training"
      hint="Pre-training runs for 1,000 steps and CPT for 500 more. Untick re-warm to see why CPT without it learns almost nothing: the rate stays where pre-training left it."
      legend={[
        {label: 'learning rate', color: line},
        {label: 'inspected step', color: marker},
        {label: 'start of CPT', color: boundary},
      ]}
      table={{columns: ['step', 'stage', 'learning rate'], rows: PRINTED_STEPS.map((t) => [t, t < CPT_DEFAULTS.preSteps ? 'pre-training' : 'continued pre-training', sci(lr[t])])}}
      controls={
        <>
          <label className={s.control}>
            peak
            <select className={s.select} value={peak} aria-label="Pre-training peak learning rate" onChange={(e) => setPeak(Number(e.target.value))}>
              {PEAKS.map((p) => (
                <option key={p} value={p}>
                  {sci(p)}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            warm-up
            <input type="range" min={10} max={500} step={10} value={preWarmup} aria-label="Pre-training warm-up steps" onChange={(e) => setPreWarmup(Number(e.target.value))} />
            <span className={s.value}>{preWarmup} steps</span>
          </label>
          <label className={s.control}>
            <input type="checkbox" checked={rewarm} aria-label="Re-warm the learning rate at the start of CPT" onChange={(e) => setRewarm(e.target.checked)} />
            re-warm for CPT
          </label>
          <label className={s.control}>
            CPT peak
            <select className={s.select} value={cptPeak} disabled={!rewarm} aria-label="CPT peak learning rate" onChange={(e) => setCptPeak(Number(e.target.value))}>
              {PEAKS.map((p) => (
                <option key={p} value={p}>
                  {sci(p)}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            CPT warm-up
            <input type="range" min={10} max={250} step={10} value={cptWarmup} disabled={!rewarm} aria-label="CPT warm-up steps" onChange={(e) => setCptWarmup(Number(e.target.value))} />
            <span className={s.value}>{cptWarmup} steps</span>
          </label>
          <label className={s.control}>
            inspect step
            <input type="range" min={0} max={total - 1} step={1} value={step} aria-label="Step to inspect" onChange={(e) => setStep(Number(e.target.value))} />
            <span className={s.value}>{step}</span>
          </label>
          <span className={s.value} aria-live="polite">
            step {step} ({stage}): lr = {sci(lr[step])} · end of pre-training {sci(endOfPre)} · mean over CPT {sci(mean)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Learning-rate schedule over ${total} steps; at step ${step} the rate is ${sci(lr[step])}, and the mean over CPT is ${sci(mean)}`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        <text className={s.tick} x={PAD_L - 6} y={y(top) + 4} textAnchor="end">
          {sci(top)}
        </text>
        <text className={s.tick} x={PAD_L - 6} y={y(0) + 4} textAnchor="end">
          0
        </text>
        <line x1={x(CPT_DEFAULTS.preSteps)} y1={PAD_T} x2={x(CPT_DEFAULTS.preSteps)} y2={H - PAD_B} stroke={boundary} strokeDasharray="5 4" />
        <polyline points={points} fill="none" stroke={line} strokeWidth={2.2} />
        <circle cx={x(step)} cy={y(lr[step])} r={5} fill={marker} />
        <text className={s.tick} x={PAD_L} y={H - PAD_B + 16}>
          0
        </text>
        <text className={s.tick} x={x(CPT_DEFAULTS.preSteps)} y={H - PAD_B + 16} textAnchor="middle">
          1000
        </text>
        <text className={s.tick} x={W - PAD_R} y={H - PAD_B + 16} textAnchor="end">
          {total - 1}
        </text>
        <text className={s.axisLabel} x={(PAD_L + W - PAD_R) / 2} y={H - 6} textAnchor="middle">
          step
        </text>
      </svg>
    </VizPanel>
  );
}
