import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {X_TEST, X_TRAIN, Y_TEST, Y_TRAIN, evalPoly, fitPoly, rmse} from './bitsBiasVarianceMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const PAD = 36;
const x = (v: number) => PAD + (W - 2 * PAD) * v;
const y = (v: number) => H / 2 - (v * (H - 2 * PAD)) / 3;

export default function BitsBiasVarianceLab() {
  const dark = useDarkViz();
  const tick = useTicker(9, 700);
  const [showTest, setShowTest] = useState(true);
  const degree = tick.t + 1;
  const coef = fitPoly(degree);
  const tr = rmse(coef, X_TRAIN, Y_TRAIN);
  const te = rmse(coef, X_TEST, Y_TEST);
  const curve = Array.from({length: 120}, (_, i) => {
    const v = i / 119;
    return `${x(v).toFixed(1)},${y(Math.max(-1.6, Math.min(1.6, evalPoly(coef, v)))).toFixed(1)}`;
  }).join(' ');
  const truth = Array.from({length: 120}, (_, i) => `${x(i / 119).toFixed(1)},${y(Math.sin((2 * Math.PI * i) / 119)).toFixed(1)}`).join(' ');
  const colA = seriesColor(0, dark);
  const colB = seriesColor(1, dark);
  const colC = seriesColor(2, dark);

  return (
    <VizPanel
      title="Bias and variance: fit a polynomial to 12 noisy points"
      hint="Degree 1 gives training 0.472 and test 0.432. Degree 3 gives 0.176 and 0.068. Degree 9 gives 0.096 and 0.231."
      legend={[
        {label: 'true pattern', color: colC},
        {label: 'fitted model', color: colA},
        {label: 'training points', color: colB},
      ]}
      table={{
        columns: ['degree', 'training RMSE', 'test RMSE'],
        rows: [1, 3, 5, 9].map((d) => {
          const c = fitPoly(d);
          return [d, rmse(c, X_TRAIN, Y_TRAIN).toFixed(3), rmse(c, X_TEST, Y_TEST).toFixed(3)];
        }),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            polynomial degree
            <input type="range" min={1} max={10} value={degree} aria-label="Polynomial degree" onChange={(e) => tick.setT(Number(e.target.value) - 1)} />
            <span className={s.value}>{degree}</span>
          </label>
          <label className={s.control}>
            <input type="checkbox" checked={showTest} onChange={(e) => setShowTest(e.target.checked)} aria-label="Show test points" /> show test points
          </label>
          <span className={s.value} aria-live="polite">
            degree {degree}: training error {tr.toFixed(3)} · test error {te.toFixed(3)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Degree ${degree}: training error ${tr.toFixed(3)}, test error ${te.toFixed(3)}`}>
        <line className={s.axis} x1={PAD} y1={H / 2} x2={W - PAD} y2={H / 2} />
        <polyline points={truth} fill="none" stroke={colC} strokeWidth={2} strokeDasharray="5 4" />
        <polyline points={curve} fill="none" stroke={colA} strokeWidth={2.6} />
        {X_TRAIN.map((v, i) => (
          <circle key={i} cx={x(v)} cy={y(Y_TRAIN[i])} r={4.5} fill={colB} />
        ))}
        {showTest && X_TEST.map((v, i) => <rect key={i} x={x(v) - 3.5} y={y(Y_TEST[i]) - 3.5} width={7} height={7} fill="none" stroke={colA} strokeWidth={1.5} />)}
      </svg>
    </VizPanel>
  );
}
