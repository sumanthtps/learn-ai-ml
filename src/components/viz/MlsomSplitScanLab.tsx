import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {AMOUNTS, PATTERNS, bestSplit, splitAt} from './mlsomTrees';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 260;
const PAD_L = 56;
const PAD_R = 20;
const PAD_T = 20;
const PAD_B = 90;

export default function MlsomSplitScanLab() {
  const dark = useDarkViz();
  const [pattern, setPattern] = useState('a');
  const y = PATTERNS[pattern];
  const n = y.length;
  const tick = useTicker(n - 1, 900);
  const k = Math.max(1, Math.min(n - 1, tick.t + 1));
  const cur = splitAt(y, k);
  const best = bestSplit(y);
  const cls1 = seriesColor(1, dark);
  const cls0 = seriesColor(0, dark);
  const bw = (W - PAD_L - PAD_R) / (n - 1);
  const yv = (v: number) => PAD_T + (H - PAD_T - PAD_B) * (1 - v / 0.5);
  const cum = y.map((_, i) => y.slice(0, i + 1).reduce((a, v) => a + v, 0));

  return (
    <VizPanel
      title="Scanning sorted transactions for the best split"
      hint="Six transactions sorted by amount, red for suspicious and blue for normal. Press Play to move the cut one step at a time and watch the weighted Gini impurity."
      legend={[
        {label: 'suspicious (class 1)', color: cls1},
        {label: 'normal (class 0)', color: cls0},
      ]}
      table={{
        columns: ['cut after (Rs thousand)', 'N1 left', 'N1 right', 'Gini left', 'Gini right', 'weighted Gini'],
        rows: Array.from({length: n - 1}, (_, i) => {
          const r = splitAt(y, i + 1);
          return [AMOUNTS[i], r.n1Left, r.n1Right, r.gl.toFixed(3), r.gr.toFixed(3), r.weighted.toFixed(4)];
        }),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            cut position k
            <input type="range" min={1} max={n - 1} value={k} aria-label="Cut position, number of samples on the left" onChange={(e) => tick.setT(Number(e.target.value) - 1)} />
            <span className={s.value}>{k}</span>
          </label>
          <label className={s.control}>
            labels
            <select className={s.select} value={pattern} aria-label="Label pattern" onChange={(e) => { setPattern(e.target.value); tick.reset(); }}>
              <option value="a">1 1 0 1 0 0</option>
              <option value="b">1 1 1 0 0 0</option>
              <option value="c">1 0 1 0 1 0</option>
            </select>
          </label>
          <span className={s.value} aria-live="polite">
            cut after Rs {AMOUNTS[k - 1]}k: N1 left {cur.n1Left}, right {cur.n1Right} · Gini {cur.gl.toFixed(3)} and {cur.gr.toFixed(3)} · weighted {cur.weighted.toFixed(4)} · best {best.weighted.toFixed(4)} after Rs {AMOUNTS[best.k - 1]}k
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Weighted Gini impurity ${cur.weighted.toFixed(3)} when cutting after ${k} samples`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {[0, 0.25, 0.5].map((v) => (
          <text key={v} className={s.tick} x={PAD_L - 6} y={yv(v) + 4} textAnchor="end">
            {v}
          </text>
        ))}
        {Array.from({length: n - 1}, (_, i) => {
          const r = splitAt(y, i + 1);
          const cx = PAD_L + bw * (i + 0.5);
          return (
            <g key={i}>
              <rect x={cx - 22} y={yv(r.weighted)} width={44} height={H - PAD_B - yv(r.weighted)} fill={seriesColor(2, dark)} opacity={i + 1 === k ? 1 : 0.45} />
              <text className={s.tick} x={cx} y={yv(r.weighted) - 4} textAnchor="middle">
                {r.weighted.toFixed(3)}
              </text>
              <text className={s.tick} x={cx} y={H - PAD_B + 14} textAnchor="middle">
                k={i + 1}
              </text>
            </g>
          );
        })}
        {y.map((v, i) => {
          const cx = PAD_L + 20 + i * ((W - PAD_L - PAD_R - 40) / (n - 1));
          return (
            <g key={i}>
              <circle cx={cx} cy={H - 40} r={13} fill={v === 1 ? cls1 : cls0} />
              <text x={cx} y={H - 36} textAnchor="middle" fill="#fff" fontSize={11}>
                {cum[i]}
              </text>
              <text className={s.tick} x={cx} y={H - 12} textAnchor="middle">
                {AMOUNTS[i]}k
              </text>
            </g>
          );
        })}
        <line
          x1={PAD_L + 20 + (k - 0.5) * ((W - PAD_L - PAD_R - 40) / (n - 1))}
          y1={H - 62}
          x2={PAD_L + 20 + (k - 0.5) * ((W - PAD_L - PAD_R - 40) / (n - 1))}
          y2={H - 20}
          stroke={seriesColor(3, dark)}
          strokeWidth={2.5}
          strokeDasharray="5 4"
        />
      </svg>
    </VizPanel>
  );
}
