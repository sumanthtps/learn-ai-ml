import {useState} from 'react';

import {
  QR_BITS,
  QR_SETS,
  levelGrid,
  levelsUsed,
  maxAbsError,
  meanAbsError,
  quantiseRound,
  unclippedError,
  type QuantMethod,
} from './bitsQuantRoundMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {DIVERGING, seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 262;
const PAD = 28;
const GRID_LIMIT = 64;

export default function BitsQuantRoundLab() {
  const dark = useDarkViz();
  const [setIdx, setSetIdx] = useState(0);
  const [method, setMethod] = useState<QuantMethod>('symmetric');
  const [bits, setBits] = useState(8);
  const [keepPct, setKeepPct] = useState(100);

  const values = QR_SETS[setIdx].values;
  const tick = useTicker(values.length - 1, 1100);
  const idx = Math.min(tick.t, values.length - 1);
  const keep = keepPct / 100;
  const r = quantiseRound(values, bits, method, keep);
  const grid = levelGrid(r);
  const mae = meanAbsError(values, r.rebuilt);
  const mx = maxAbsError(values, r.rebuilt);
  const unc = unclippedError(values, r);
  const used = levelsUsed(r.codes);
  const nClipped = r.clipped.filter(Boolean).length;

  const lo = Math.min(...values, ...r.rebuilt, r.lo, 0);
  const hi = Math.max(...values, ...r.rebuilt, r.hi, 0);
  const x = (v: number) => PAD + ((v - lo) / (hi - lo || 1)) * (W - 2 * PAD);

  const base = seriesColor(0, dark);
  const second = seriesColor(1, dark);
  const bad = dark ? DIVERGING.dark.negative : DIVERGING.light.negative;
  const label = method === 'symmetric' ? 's x' : 's x + z';
  const cur = {
    v: values[idx],
    scaled: r.scaled[idx],
    code: r.codes[idx],
    back: r.rebuilt[idx],
    clipped: r.clipped[idx],
  };
  const status = `${QR_SETS[setIdx].name}, ${method}, ${bits} bits, ${keepPct} per cent of the range: s ${r.scale.toFixed(4)}, z ${r.zero}, mean absolute error ${mae.toFixed(4)}, ${used} of ${r.qmax - r.qmin + 1} levels used, ${nClipped} clipped`;

  const change = (fn: () => void) => {
    fn();
    tick.reset();
  };

  return (
    <VizPanel
      title="Rounding to an integer grid: where the range sits"
      hint="Press Play to follow one number at a time through scale, round and rebuild. Defaults (slide vector, symmetric, 8 bits, whole range) give s = 11.7593, codes 64, 36, -89, 0, -23, -54, 127 and a mean absolute error of 0.0137. Switch to the one-sided set at 4 bits: symmetric wastes the negative half of its grid."
      legend={[
        {label: 'original value', color: base},
        {label: 'rebuilt value', color: second},
        {label: 'clipped to the edge of the range', color: bad},
      ]}
      table={{
        columns: ['element', 'x', `${label}`, 'code', 'rebuilt', 'abs error', 'clipped'],
        rows: values.map((v, i) => [
          i + 1,
          v,
          r.scaled[i].toFixed(3),
          r.codes[i],
          r.rebuilt[i].toFixed(4),
          Math.abs(v - r.rebuilt[i]).toFixed(4),
          r.clipped[i] ? 'yes' : 'no',
        ]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            data
            <select className={s.select} value={setIdx} aria-label="Choose the data set" onChange={(e) => change(() => setSetIdx(Number(e.target.value)))}>
              {QR_SETS.map((d, i) => (
                <option key={d.name} value={i}>
                  {d.name}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            method
            <select className={s.select} value={method} aria-label="Quantisation method" onChange={(e) => change(() => setMethod(e.target.value as QuantMethod))}>
              <option value="symmetric">symmetric (absmax)</option>
              <option value="asymmetric">asymmetric (zero-point)</option>
            </select>
          </label>
          <label className={s.control}>
            bits
            <select className={s.select} value={bits} aria-label="Bits per value" onChange={(e) => change(() => setBits(Number(e.target.value)))}>
              {QR_BITS.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            range kept
            <input type="range" min={20} max={100} step={5} value={keepPct} aria-label="Per cent of the full value range that the grid covers"
              onChange={(e) => change(() => setKeepPct(Number(e.target.value)))} />
            <span className={s.value}>{keepPct}%</span>
          </label>
          <span className={s.value} aria-live="polite">
            {status}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Number line with the integer grid and ${values.length} values. ${status}`}>
        <text className={s.dataLabel} x={PAD} y={16}>
          {grid.length <= GRID_LIMIT ? `${grid.length} grid levels` : `${grid.length} grid levels, step ${(1 / r.scale).toFixed(4)}`}
        </text>
        <rect x={x(r.lo)} y={24} width={Math.max(0, x(r.hi) - x(r.lo))} height={18} fill={second} opacity={0.12} />
        {grid.length <= GRID_LIMIT &&
          grid.map((g, i) => <line key={i} x1={x(g)} x2={x(g)} y1={24} y2={42} stroke={second} strokeWidth={1.5} opacity={0.8} />)}
        <line x1={x(0)} x2={x(0)} y1={24} y2={130} stroke="#868e96" strokeDasharray="3 3" />
        <text className={s.tick} x={x(0)} y={142} textAnchor="middle">
          0
        </text>
        <text className={s.tick} x={PAD} y={56}>
          original
        </text>
        <text className={s.tick} x={PAD} y={124}>
          rebuilt
        </text>
        {values.map((v, i) => (
          <g key={i} opacity={i === idx ? 1 : 0.75}>
            <line x1={x(v)} x2={x(r.rebuilt[i])} y1={72} y2={102} stroke="#868e96" strokeWidth={i === idx ? 1.5 : 0.8} />
            <circle cx={x(v)} cy={72} r={i === idx ? 6 : 4} fill={base} />
            <circle cx={x(r.rebuilt[i])} cy={102} r={i === idx ? 6 : 4} fill={r.clipped[i] ? bad : second} />
            {i === idx && <circle cx={x(v)} cy={72} r={9} fill="none" stroke="currentColor" />}
          </g>
        ))}
        <text className={s.dataLabel} x={PAD} y={170} fontFamily="monospace">
          {`s = ${r.scale.toFixed(4)}   z = ${r.zero}   step 1/s = ${(1 / r.scale).toFixed(4)}   levels used ${used} of ${r.qmax - r.qmin + 1}`}
        </text>
        <text className={s.dataLabel} x={PAD} y={190} fontFamily="monospace">
          {`mean abs error ${mae.toFixed(4)}   max ${mx.toFixed(4)}   clipped ${nClipped}   without clipped ${unc.toFixed(4)}`}
        </text>
        <text className={s.dataLabel} x={PAD} y={222} fontFamily="monospace">
          {`element ${idx + 1}: x = ${cur.v}  ->  ${label} = ${cur.scaled.toFixed(3)}  ->  code ${cur.code}${cur.clipped ? ' (clipped)' : ''}`}
        </text>
        <text className={s.dataLabel} x={PAD} y={242} fontFamily="monospace">
          {`rebuilt ${cur.back.toFixed(4)}   error ${Math.abs(cur.v - cur.back).toFixed(4)}`}
        </text>
      </svg>
    </VizPanel>
  );
}
