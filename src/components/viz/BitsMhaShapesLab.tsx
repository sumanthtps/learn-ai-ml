import {useState} from 'react';

import {MHA_HEADS, shapes} from './bitsMhaShapesMath';
import VizPanel, {vizStyles as s} from './VizPanel';

const W = 640;

export default function BitsMhaShapesLab() {
  const [n, setN] = useState(6);
  const [d, setD] = useState(768);
  const [h, setH] = useState(12);

  const r = shapes(n, d, h);
  const dk = r.dk;
  const lines = r.ok
    ? [
        `input X                    [${n} x ${d}]`,
        `W_Q, W_K, W_V (each head)  [${d} x ${dk}]`,
        `Q, K, V (each head)        [${n} x ${dk}]`,
        `scores Q K^T (each head)   [${n} x ${n}]`,
        `head output                [${n} x ${dk}]`,
        `concatenate ${h} heads        [${n} x ${h * dk}]`,
        `W_O                        [${h * dk} x ${d}]`,
        `attention output A         [${n} x ${d}]`,
      ]
    : [`${d} is not divisible by ${h}, so the equal split fails.`];

  return (
    <VizPanel
      title="Shapes through multi-head attention"
      hint="Defaults: N = 6 tokens, d = 768, h = 12 heads. Each head is 768 / 12 = 64 wide, the heads concatenate back to 6 x 768, and the total attention cost h N^2 d_k equals N^2 d."
      table={{
        columns: ['quantity', 'value'],
        rows: r.ok
          ? [
              ['d_k = d / h', dk],
              ['one head W_Q, W_K or W_V', r.perHeadW],
              ['all Q, K, V weights', r.qkvParams],
              ['W_O', r.woParams],
              ['total attention weights', r.totalParams],
              ['h N^2 d_k', r.attnCost],
              ['N^2 d (one full-width head)', r.singleHeadCost],
            ]
          : [['error', 'd must be divisible by h']],
      }}
      controls={
        <>
          <label className={s.control}>
            tokens N: {n}
            <input type="range" min={1} max={32} step={1} value={n} aria-label="Number of tokens"
              onChange={(e) => setN(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            model width d
            <select className={s.select} value={d} aria-label="Model width"
              onChange={(e) => setD(Number(e.target.value))}>
              {[256, 512, 768, 1024, 4096].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
          <label className={s.control}>
            heads h
            <select className={s.select} value={h} aria-label="Number of heads"
              onChange={(e) => setH(Number(e.target.value))}>
              {MHA_HEADS.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} 250`} role="img"
        aria-label={r.ok ? `Output shape ${n} by ${d}, each head ${dk} wide` : 'The width is not divisible by the number of heads'}>
        {lines.map((t, i) => (
          <text key={i} x={0} y={22 + i * 24} fontSize={14} fontFamily="monospace" fill="currentColor"
            fontWeight={i === lines.length - 1 && r.ok ? 700 : 400}>{t}</text>
        ))}
        {r.ok && (
          <text x={0} y={22 + lines.length * 24 + 8} fontSize={13} fontFamily="monospace" fill="currentColor" opacity={0.85}>
            {`weights ${r.totalParams} = 4 d^2 = ${4 * d * d}   cost h N^2 d_k = ${r.attnCost} = N^2 d = ${r.singleHeadCost}`}
          </text>
        )}
      </svg>
    </VizPanel>
  );
}
