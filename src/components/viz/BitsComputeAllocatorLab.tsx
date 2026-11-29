import {useState} from 'react';

import {allocate, budget, RULES, type Rule} from './bitsComputeMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const L = 70;
const R = 20;
const T = 20;
const B = 44;
const STEPS = Array.from({length: 25}, (_, i) => i - 12);
const XMIN = Math.log10(budget(-12));
const XMAX = Math.log10(budget(12));
const YMIN = 8;
const YMAX = 15;

function fmtN(v: number): string {
  return `${(v / 1e9).toFixed(1)}B`;
}

function fmtD(v: number): string {
  return `${(v / 1e12).toFixed(2)}T`;
}

function fmtMultiple(step: number): string {
  const m = 10 ** (step / 4);
  if (m >= 1) return `${m >= 10 ? m.toFixed(0) : m.toFixed(2)}x`;
  return `${m.toPrecision(2)}x`;
}

export default function BitsComputeAllocatorLab() {
  const dark = useDarkViz();
  const [step, setStep] = useState(0);
  const [rule, setRule] = useState<Rule>('chinchilla');
  const C = budget(step);
  const {N, D} = allocate(C, rule);
  const px = (c: number) => L + ((Math.log10(c) - XMIN) / (XMAX - XMIN)) * (W - L - R);
  const py = (v: number) => T + ((YMAX - Math.log10(v)) / (YMAX - YMIN)) * (H - T - B);
  const nColor = seriesColor(0, dark);
  const dColor = seriesColor(1, dark);
  const path = (key: 'N' | 'D') =>
    STEPS.map((k, i) => {
      const c = budget(k);
      const v = allocate(c, rule)[key];
      return `${i === 0 ? 'M' : 'L'}${px(c).toFixed(1)},${py(v).toFixed(1)}`;
    }).join(' ');
  const yTicks = [8, 9, 10, 11, 12, 13, 14, 15];
  const xTicks = [21, 22, 23, 24, 25, 26];

  return (
    <VizPanel
      title="Split one compute budget into model size and training tokens"
      hint="Both axes are logarithmic. Under a fixed tokens-per-parameter rule the two lines are parallel: N and D each grow as the square root of C. Under Kaplan's rule the model line is steeper than the data line."
      legend={[
        {label: 'N, parameters', color: nColor},
        {label: 'D, training tokens', color: dColor},
      ]}
      table={{
        columns: ['rule', 'N', 'D', 'tokens per parameter', '6ND'],
        rows: RULES.map((r) => {
          const a = allocate(C, r.id);
          return [r.label, fmtN(a.N), fmtD(a.D), (a.D / a.N).toFixed(2), (6 * a.N * a.D).toExponential(2)];
        }),
      }}
      controls={
        <>
          <label className={s.control}>
            compute: {fmtMultiple(step)} Chinchilla's budget, C = {C.toExponential(2)} FLOPs
            <input type="range" min={-12} max={12} step={1} value={step} aria-label="Compute budget as a multiple of Chinchilla's 5.88e23 FLOPs, in quarter powers of ten"
              onChange={(e) => setStep(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            rule
            <select className={s.select} value={rule} aria-label="Rule for splitting compute into parameters and tokens"
              onChange={(e) => setRule(e.target.value as Rule)}>
              {RULES.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.label}
                </option>
              ))}
            </select>
          </label>
          <span className={s.value} aria-live="polite">
            N {fmtN(N)} · D {fmtD(D)} · {(D / N).toFixed(2)} tokens per parameter
          </span>
        </>
      }>
      <svg
        className={s.svg}
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`At ${C.toExponential(2)} FLOPs the rule gives ${fmtN(N)} parameters and ${fmtD(D)} training tokens, ${(D / N).toFixed(2)} tokens per parameter`}>
        {yTicks.map((y) => (
          <g key={`y${y}`}>
            <line className={s.grid} x1={L} x2={W - R} y1={py(10 ** y)} y2={py(10 ** y)} />
            <text className={s.tick} x={L - 6} y={py(10 ** y) + 4} textAnchor="end">
              1e{y}
            </text>
          </g>
        ))}
        {xTicks.map((x) => (
          <g key={`x${x}`}>
            <line className={s.grid} x1={px(10 ** x)} x2={px(10 ** x)} y1={T} y2={H - B} />
            <text className={s.tick} x={px(10 ** x)} y={H - B + 16} textAnchor="middle">
              1e{x}
            </text>
          </g>
        ))}
        <line className={s.axis} x1={L} x2={W - R} y1={H - B} y2={H - B} />
        <line className={s.axis} x1={L} x2={L} y1={T} y2={H - B} />
        <text className={s.axisLabel} x={(L + W - R) / 2} y={H - 8} textAnchor="middle">
          training compute C (FLOPs)
        </text>
        <text className={s.axisLabel} x={14} y={(T + H - B) / 2} textAnchor="middle" transform={`rotate(-90 14 ${(T + H - B) / 2})`}>
          count
        </text>
        <path d={path('N')} fill="none" stroke={nColor} strokeWidth={2.5} />
        <path d={path('D')} fill="none" stroke={dColor} strokeWidth={2.5} strokeDasharray="6 4" />
        <line className={s.axis} x1={px(C)} x2={px(C)} y1={T} y2={H - B} strokeDasharray="3 3" />
        <circle cx={px(C)} cy={py(N)} r={6} fill={nColor} />
        <circle cx={px(C)} cy={py(D)} r={6} fill={dColor} />
        <text className={s.dataLabel} x={px(C) + (px(C) > W - 160 ? -10 : 10)} y={py(N) + 4} textAnchor={px(C) > W - 160 ? 'end' : 'start'}>
          N {fmtN(N)}
        </text>
        <text className={s.dataLabel} x={px(C) + (px(C) > W - 160 ? -10 : 10)} y={py(D) + 4} textAnchor={px(C) > W - 160 ? 'end' : 'start'}>
          D {fmtD(D)}
        </text>
      </svg>
    </VizPanel>
  );
}
