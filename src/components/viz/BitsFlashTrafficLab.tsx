import {useState} from 'react';

import {FLASH_DK, FLASH_N, traffic} from './bitsFlashTrafficMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const BAR_X = 190;
const BAR_W = 330;
const fmt = (v: number) => (v >= 1e6 ? `${(v / 1e6).toFixed(2)} M` : `${(v / 1e3).toFixed(1)} k`);

export default function BitsFlashTrafficLab() {
  const dark = useDarkViz();
  const [n, setN] = useState(2000);
  const [dk, setDk] = useState(64);

  const t = traffic(n, dk, 2);
  const rows = [
    {name: 'naive: S and A go to HBM', value: t.naive, color: seriesColor(1, dark)},
    {name: 'tiled: only Q, K, V, O', value: t.tiled, color: seriesColor(2, dark)},
  ];

  return (
    <VizPanel
      title="How many numbers cross the memory link for one head?"
      hint="Defaults: 2000 tokens, head width 64. The naive flow moves 4 x 2000^2 = 16 million numbers for S and A on top of 512 thousand for Q, K, V and O. Tiling removes the first part."
      legend={rows.map((r) => ({label: r.name, color: r.color}))}
      table={{
        columns: ['flow', 'numbers moved', 'note'],
        rows: [
          ['naive', t.naive, 'write S, read S, write A, read A, plus Q, K, V in and O out'],
          ['tiled', t.tiled, 'Q, K, V in and O out only'],
          ['ratio', t.ratio.toFixed(2), '1 + N / d_k'],
          ['one S matrix at 2 bytes', `${t.sMiB.toFixed(1)} MiB`, 'N x N numbers'],
        ],
      }}
      controls={
        <>
          <label className={s.control}>
            tokens N
            <select className={s.select} value={n} aria-label="Number of tokens"
              onChange={(e) => setN(Number(e.target.value))}>
              {FLASH_N.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
          <label className={s.control}>
            head width d_k
            <select className={s.select} value={dk} aria-label="Head width"
              onChange={(e) => setDk(Number(e.target.value))}>
              {FLASH_DK.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} 170`} role="img"
        aria-label={`For ${n} tokens the naive flow moves ${t.naive} numbers and the tiled flow ${t.tiled}, a ratio of ${t.ratio.toFixed(1)}`}>
        {rows.map((r, i) => {
          const y = 20 + i * 54;
          return (
            <g key={r.name}>
              <text x={0} y={y + 18} fontSize={12} fill="currentColor">{r.name}</text>
              <rect x={BAR_X} y={y} width={BAR_W} height={26} rx={3} fill="currentColor" opacity={0.08} />
              <rect x={BAR_X} y={y} width={Math.max(2, (r.value / t.naive) * BAR_W)} height={26} rx={3} fill={r.color} />
              <text x={BAR_X + BAR_W + 8} y={y + 18} fontSize={13} fontFamily="monospace" fill="currentColor">{fmt(r.value)}</text>
            </g>
          );
        })}
        <text x={0} y={140} fontSize={13} fontFamily="monospace" fill="currentColor">
          {`ratio ${t.ratio.toFixed(2)}x   one S matrix: ${t.sMiB.toFixed(1)} MiB at 2 bytes`}
        </text>
        <text x={0} y={160} fontSize={11} fill="currentColor" opacity={0.8}>
          Counts only the S and A round trips named in class. Real kernels also re-read K and V blocks.
        </text>
      </svg>
    </VizPanel>
  );
}
