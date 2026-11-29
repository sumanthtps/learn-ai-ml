import {useEffect, useState} from 'react';

import {absoluteScore, K, pairTheta, PAIRS, plainScore, Q, ropeScore, rotate, samePairs} from './bitsRopeMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 340;
const CX = 150;
const CY = 160;
const R = 110;
const MAX_POS = 12;

export default function BitsRopeLab() {
  const dark = useDarkViz();
  const [m, setM] = useState(3);
  const [n, setN] = useState(2);
  const [theta, setTheta] = useState(0.5);
  const [animate, setAnimate] = useState(false);
  const [showAbs, setShowAbs] = useState(false);

  useEffect(() => {
    if (!animate) return undefined;
    const id = setInterval(() => setN((v) => (v >= MAX_POS ? 0 : v + 1)), 600);
    return () => clearInterval(id);
  }, [animate]);

  const plain = plainScore();
  const score = ropeScore(m, n, theta);
  const abs = absoluteScore(m, n, theta);
  const qr = rotate(Q, m * theta);
  const kr = rotate(K, n * theta);
  const pairs = samePairs(m, n, MAX_POS);
  const px = (v: [number, number]): [number, number] => [CX + v[0] * R, CY - v[1] * R];
  const q0 = px(Q);
  const k0 = px(K);
  const q1 = px(qr);
  const k1 = px(kr);
  const status = `query at ${m}, key at ${n}, distance ${n - m}: score before rotation ${plain.toFixed(4)}, after rotation ${score.toFixed(4)}${showAbs ? `, absolute-embedding score ${abs.toFixed(4)}` : ''}`;

  const at = Math.max(0, pairs.findIndex(([a]) => a === m));
  const startAt = Math.max(0, Math.min(at - 2, pairs.length - 6));
  const stripShown = pairs.slice(startAt, startAt + 6);
  const rows: (string | number)[][] = [];
  for (let a = 0; a <= MAX_POS; a++) {
    const b = a + (n - m);
    if (b >= 0 && b <= MAX_POS) rows.push([`(${a}, ${b})`, n - m, ropeScore(a, b, theta).toFixed(4), absoluteScore(a, b, theta).toFixed(4)]);
  }
  for (let i = 0; i < PAIRS; i++) rows.push([`pair ${i}`, `theta_i = ${pairTheta(i).toFixed(4)}`, `angle at m: ${(m * pairTheta(i)).toFixed(4)}`, `angle at n: ${(n * pairTheta(i)).toFixed(4)}`]);

  const arrow = (from: [number, number], to: [number, number], color: string, dashed: boolean, label: string) => (
    <g>
      <line x1={from[0]} y1={from[1]} x2={to[0]} y2={to[1]} stroke={color} strokeWidth={dashed ? 1.5 : 3} strokeDasharray={dashed ? '4 4' : undefined} opacity={dashed ? 0.6 : 1} />
      <circle cx={to[0]} cy={to[1]} r={dashed ? 3 : 5} fill={color} opacity={dashed ? 0.6 : 1} />
      <text className={s.tick} x={to[0] + 8} y={to[1] - 6}>
        {label}
      </text>
    </g>
  );

  return (
    <VizPanel
      title="RoPE: rotate the query and key, the score sees only the distance"
      hint="Query q = (1.0, 0.5), key k = (0.8, 0.6), 0.5 radians per position. Defaults (query at 3, key at 2) give a score of 1.0612 after rotation against 1.1000 before. The pairs (3, 2) and (5, 4) both have distance -1 and both score 1.0612; the absolute-embedding comparison gives 2.1275 and 1.1977 for them. The four pair frequencies, 10000 to the power of minus 2i over 8 for i = 0 to 3, are 1, 0.1, 0.01, 0.001 (a common choice, added for this site)."
      legend={[
        {label: 'query (rotated by m x theta)', color: seriesColor(0, dark)},
        {label: 'key (rotated by n x theta)', color: seriesColor(1, dark)},
        {label: 'same-distance pairs', color: seriesColor(2, dark)},
      ]}
      table={{columns: ['row', 'distance or frequency', 'rotary score or angle at m', 'absolute score or angle at n'], rows}}
      controls={
        <>
          <label className={s.control}>
            query position m
            <input type="range" min={0} max={MAX_POS} value={m} aria-label="Query position m" onChange={(e) => setM(Number(e.target.value))} />
            <span className={s.value}>{m}</span>
          </label>
          <label className={s.control}>
            key position n
            <input type="range" min={0} max={MAX_POS} value={n} aria-label="Key position n" onChange={(e) => { setAnimate(false); setN(Number(e.target.value)); }} />
            <span className={s.value}>{n}</span>
          </label>
          <label className={s.control}>
            theta
            <input type="range" min={0.1} max={1} step={0.05} value={theta} aria-label="Rotation angle per position in radians" onChange={(e) => setTheta(Number(e.target.value))} />
            <span className={s.value}>{theta.toFixed(2)}</span>
          </label>
          <button type="button" className={s.button} aria-pressed={animate} aria-label={animate ? 'Stop sweeping the key position' : 'Animate: sweep the key position'} onClick={() => setAnimate((v) => !v)}>
            {animate ? 'Stop' : 'Animate'}
          </button>
          <label className={s.control}>
            <input type="checkbox" checked={showAbs} aria-label="Show absolute-embedding comparison" onChange={(e) => setShowAbs(e.target.checked)} />
            absolute comparison
          </label>
          <span className={s.value} aria-live="polite">
            {status}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Unit-circle plot of rotated query and key. ${status}`}>
        <circle cx={CX} cy={CY} r={R} fill="none" stroke="#868e96" strokeDasharray="3 4" />
        <line className={s.axis} x1={CX - R - 10} y1={CY} x2={CX + R + 10} y2={CY} />
        <line className={s.axis} x1={CX} y1={CY - R - 10} x2={CX} y2={CY + R + 10} />
        {arrow([CX, CY], q0, seriesColor(0, dark), true, 'q')}
        {arrow([CX, CY], k0, seriesColor(1, dark), true, 'k')}
        {arrow([CX, CY], q1, seriesColor(0, dark), false, `q at ${m}`)}
        {arrow([CX, CY], k1, seriesColor(1, dark), false, `k at ${n}`)}
        <text className={s.dataLabel} x={310} y={34}>
          {`score before rotation: ${plain.toFixed(4)}`}
        </text>
        <text className={s.dataLabel} x={310} y={56}>
          {`score after rotation: ${score.toFixed(4)}`}
        </text>
        <text className={s.dataLabel} x={310} y={78}>
          {`distance n - m = ${n - m}`}
        </text>
        {showAbs && (
          <text className={s.dataLabel} x={310} y={100}>
            {`absolute embedding score: ${abs.toFixed(4)}`}
          </text>
        )}
        <text className={s.dataLabel} x={310} y={128}>
          pairs with the same distance
        </text>
        {stripShown.map(([a, b], i) => (
          <g key={`${a}-${b}`}>
            <rect x={310 + i * 54} y={136} width={48} height={40} rx={6} fill="none" stroke={seriesColor(2, dark)} strokeWidth={a === m && b === n ? 3 : 1.5} />
            <text className={s.tick} x={334 + i * 54} y={152} textAnchor="middle">
              {`(${a},${b})`}
            </text>
            <text className={s.tick} x={334 + i * 54} y={168} textAnchor="middle">
              {showAbs ? absoluteScore(a, b, theta).toFixed(3) : ropeScore(a, b, theta).toFixed(3)}
            </text>
          </g>
        ))}
        <text className={s.dataLabel} x={310} y={206}>
          four pair frequencies (rotation of position m, then n)
        </text>
        {Array.from({length: PAIRS}, (_, i) => {
          const cx = 345 + i * 80;
          const cy = 260;
          const r = 28;
          const am = m * pairTheta(i);
          const an = n * pairTheta(i);
          return (
            <g key={i}>
              <circle cx={cx} cy={cy} r={r} fill="none" stroke="#868e96" strokeDasharray="3 3" />
              <line x1={cx} y1={cy} x2={cx + r * Math.cos(am)} y2={cy - r * Math.sin(am)} stroke={seriesColor(0, dark)} strokeWidth={2.5} />
              <line x1={cx} y1={cy} x2={cx + r * Math.cos(an)} y2={cy - r * Math.sin(an)} stroke={seriesColor(1, dark)} strokeWidth={2.5} />
              <text className={s.tick} x={cx} y={cy + r + 16} textAnchor="middle">
                {`i=${i}  ${pairTheta(i).toFixed(3)}`}
              </text>
            </g>
          );
        })}
      </svg>
    </VizPanel>
  );
}
