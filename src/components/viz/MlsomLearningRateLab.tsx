import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {gdPath} from './mlsomParallelMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const STEPS = 15;

export default function MlsomLearningRateLab() {
  const dark = useDarkViz();
  const [eta, setEta] = useState(0.1);
  const tick = useTicker(STEPS, 450);
  const path = gdPath(eta, STEPS);
  const factor = 1 - 2 * eta;
  const t = tick.t;
  const x = (th: number) => 40 + ((W - 80) * (th + 1.6)) / 3.2;
  const y = (th: number) => 30 + (H - 80) * (1 - Math.min(th * th, 2.56) / 2.56);
  const curve = Array.from({length: 65}, (_, i) => {
    const th = -1.6 + (3.2 * i) / 64;
    return `${x(th).toFixed(1)},${y(th).toFixed(1)}`;
  }).join(' ');
  const verdict = Math.abs(factor) < 1 ? (factor < 0 ? 'oscillates but shrinks' : 'shrinks') : 'diverges';
  const col = Math.abs(factor) < 1 ? seriesColor(0, dark) : seriesColor(1, dark);

  return (
    <VizPanel
      title="Learning rate on J(theta) = theta squared"
      hint="Default eta = 0.1: every step multiplies theta by 0.8, so after 5 steps theta is 0.328. Try 0.45, 0.95 and 1.05."
      legend={[{label: 'iterates', color: col}]}
      table={{columns: ['step', 'theta'], rows: path.slice(0, 8).map((v, i) => [i, v.toFixed(5)])}}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            learning rate eta
            <input type="range" min={0.05} max={1.1} step={0.05} value={eta} aria-label="Learning rate" onChange={(e) => setEta(Number(e.target.value))} />
            <span className={s.value}>{eta.toFixed(2)}</span>
          </label>
          <span className={s.value} aria-live="polite">
            factor 1 - 2 eta = {factor.toFixed(2)}: {verdict}. Step {t}: theta = {path[t].toFixed(4)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Gradient descent with learning rate ${eta}: ${verdict}`}>
        <line className={s.axis} x1={40} y1={H - 50} x2={W - 40} y2={H - 50} />
        <polyline points={curve} fill="none" stroke={seriesColor(2, dark)} strokeWidth={2} />
        {path.slice(0, t + 1).map((th, i) => (
          <circle key={i} cx={x(Math.max(-1.6, Math.min(1.6, th)))} cy={y(Math.max(-1.6, Math.min(1.6, th)))} r={i === t ? 7 : 4} fill={col} opacity={i === t ? 1 : 0.55} />
        ))}
        <text className={s.tick} x={x(0)} y={H - 30} textAnchor="middle">
          minimum at 0
        </text>
      </svg>
    </VizPanel>
  );
}
