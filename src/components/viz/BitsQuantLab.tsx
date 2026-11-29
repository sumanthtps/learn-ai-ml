import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {
  QUANT_BITS,
  QUANT_OUTLIER,
  QUANT_WEIGHTS,
  meanAbsError,
  modelGigabytes,
  quantiseVector,
} from './bitsQuantMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 34;
const TOP = 30;
const MID = 360;
const SPAN = 150;

export default function BitsQuantLab() {
  const dark = useDarkViz();
  const tick = useTicker(QUANT_BITS.length - 1, 1200);
  const [outlier, setOutlier] = useState(false);
  const [group, setGroup] = useState(8);

  const bits = QUANT_BITS[tick.t];
  const original = QUANT_WEIGHTS.map((v, i) => (outlier && i === 5 ? QUANT_OUTLIER : v));
  const rebuilt = quantiseVector(original, bits, group);
  const err = meanAbsError(original, rebuilt);
  const maxAbs = Math.max(...original.map((v) => Math.abs(v)));
  const scale = SPAN / maxAbs;
  const base = seriesColor(0, dark);
  const second = seriesColor(1, dark);
  const height = TOP + original.length * ROW + 64;
  const label = bits === 16 ? 'FP16' : `INT${bits}`;

  return (
    <VizPanel
      title="Rounding a weight vector to fewer bits"
      hint="Press Play. The width steps from 16 bits down to 2. Each row shows the original weight, the weight rebuilt from fewer bits, and the memory a 7B and a 70B model would need."
      legend={[
        {label: 'original weight', color: base},
        {label: 'rebuilt from fewer bits', color: second},
      ]}
      table={{
        columns: ['bits', 'format', 'mean abs error', '7B GB', '70B GB'],
        rows: QUANT_BITS.map((b) => [
          b,
          b === 16 ? 'FP16' : `INT${b}`,
          meanAbsError(original, quantiseVector(original, b, group)).toFixed(6),
          modelGigabytes(7, b).toFixed(2),
          modelGigabytes(70, b).toFixed(1),
        ]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            bits per weight: {bits}
            <input type="range" min={0} max={QUANT_BITS.length - 1} step={1} value={tick.t}
              aria-label="Bits per weight, as a step in the list 16, 8, 6, 4, 3, 2"
              onChange={(e) => tick.setT(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            <input type="checkbox" checked={outlier} aria-label="Replace the 0.9 weight by an outlier of 6"
              onChange={(e) => setOutlier(e.target.checked)} />
            outlier weight of 6
          </label>
          <label className={s.control}>
            scale shared by
            <select className={s.select} value={group} aria-label="Number of weights that share one scale"
              onChange={(e) => setGroup(Number(e.target.value))}>
              <option value={8}>all 8 weights</option>
              <option value={4}>groups of 4</option>
            </select>
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`${label}: mean absolute error ${err.toFixed(6)}; 7B needs ${modelGigabytes(7, bits).toFixed(2)} GB and 70B needs ${modelGigabytes(70, bits).toFixed(1)} GB`}>
        <text x={0} y={16} fontSize={12} fontWeight={700} fill="currentColor">original</text>
        <text x={80} y={16} fontSize={12} fontWeight={700} fill="currentColor">rebuilt</text>
        <text x={MID} y={16} fontSize={12} fontWeight={700} fill="currentColor" textAnchor="middle">weight value</text>
        {original.map((v, i) => {
          const y = TOP + i * ROW;
          return (
            <g key={i}>
              <text x={0} y={y + 20} fontSize={13} fontFamily="monospace" fill="currentColor">{v.toFixed(4)}</text>
              <text x={80} y={y + 20} fontSize={13} fontFamily="monospace" fill="currentColor">{rebuilt[i].toFixed(4)}</text>
              <line x1={MID} x2={MID} y1={y} y2={y + ROW - 4} stroke="currentColor" opacity={0.3} />
              <rect x={v >= 0 ? MID : MID + v * scale} y={y + 3} width={Math.abs(v) * scale} height={10} fill={base} />
              <rect x={rebuilt[i] >= 0 ? MID : MID + rebuilt[i] * scale} y={y + 15} width={Math.abs(rebuilt[i]) * scale} height={10}
                fill={second} />
            </g>
          );
        })}
        <text x={0} y={height - 38} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${label}   mean absolute error ${err.toFixed(6)}`}
        </text>
        <text x={0} y={height - 18} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`7B model: ${modelGigabytes(7, bits).toFixed(2)} GB     70B model: ${modelGigabytes(70, bits).toFixed(1)} GB`}
        </text>
      </svg>
    </VizPanel>
  );
}
