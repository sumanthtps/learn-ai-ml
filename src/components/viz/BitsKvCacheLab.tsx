import {useState} from 'react';

import {KV_MAX_TOKENS, KV_STEP, blocksNeeded, kvBytes, wasted} from './bitsKvMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const CHART_H = 150;
const GRID_TOP = 200;
const COLS = 32;
const CELL = 18;

export default function BitsKvCacheLab() {
  const dark = useDarkViz();
  const steps = KV_MAX_TOKENS / KV_STEP;
  const tick = useTicker(steps, 400);
  const [layers, setLayers] = useState(32);
  const [heads, setHeads] = useState(32);
  const [batch, setBatch] = useState(1);
  const [bytesPer, setBytesPer] = useState(2);
  const [block, setBlock] = useState(16);

  const tokens = tick.t * KV_STEP;
  const gb = (n: number) => kvBytes(layers, heads, 128, n, batch, bytesPer) / 1e9;
  const maxGb = gb(KV_MAX_TOKENS);
  const blocks = blocksNeeded(tokens, block);
  const totalBlocks = KV_MAX_TOKENS / block;
  const pagedSlots = blocks * block;
  const base = seriesColor(0, dark);
  const second = seriesColor(1, dark);
  const third = seriesColor(2, dark);
  const rows = Math.ceil(totalBlocks / COLS);
  const height = GRID_TOP + rows * CELL + 56;
  const points = Array.from({length: steps + 1}, (_, i) => {
    const x = 50 + (i / steps) * (W - 70);
    const y = CHART_H - (gb(i * KV_STEP) / maxGb) * (CHART_H - 20) + 10;
    return `${x},${y}`;
  }).join(' ');
  const cx = 50 + (tick.t / steps) * (W - 70);
  const cy = CHART_H - (gb(tokens) / maxGb) * (CHART_H - 20) + 10;

  const pick = (label: string, value: number, set: (v: number) => void, options: number[], aria: string) => (
    <label className={s.control}>
      {label}
      <select className={s.select} value={value} aria-label={aria} onChange={(e) => set(Number(e.target.value))}>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  );

  return (
    <VizPanel
      title="The KV cache grows with every token"
      hint="Press Play. Tokens are added 64 at a time. The line is the cache in GB; the squares are the blocks a paged cache has taken so far."
      legend={[
        {label: 'KV cache size', color: base},
        {label: 'block in use', color: second},
        {label: 'block not yet taken', color: third},
      ]}
      table={{
        columns: ['tokens', 'KV cache GB', 'blocks taken', 'paged waste %', 'reserved-ahead waste %'],
        rows: [256, 512, 1024, 2048].map((n) => [
          n,
          gb(n).toFixed(3),
          blocksNeeded(n, block),
          (wasted(n, blocksNeeded(n, block) * block) * 100).toFixed(1),
          (wasted(n, KV_MAX_TOKENS) * 100).toFixed(1),
        ]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            tokens: {tokens}
            <input type="range" min={0} max={steps} step={1} value={tick.t} aria-label="Tokens in the cache"
              onChange={(e) => tick.setT(Number(e.target.value))} />
          </label>
          {pick('layers', layers, setLayers, [16, 32, 64], 'Number of layers')}
          {pick('heads', heads, setHeads, [8, 32], 'Number of key-value heads')}
          {pick('batch', batch, setBatch, [1, 4, 16], 'Batch size')}
          {pick('bytes per value', bytesPer, setBytesPer, [1, 2, 4], 'Bytes per stored value')}
          {pick('block size', block, setBlock, [16, 32, 64], 'Tokens per block')}
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`${tokens} tokens: KV cache ${gb(tokens).toFixed(3)} GB, ${blocks} blocks of ${block} tokens taken`}>
        <line x1={50} x2={50} y1={10} y2={CHART_H + 10} stroke="currentColor" opacity={0.4} />
        <line x1={50} x2={W - 20} y1={CHART_H + 10} y2={CHART_H + 10} stroke="currentColor" opacity={0.4} />
        <text x={46} y={20} fontSize={11} textAnchor="end" fill="currentColor">{maxGb.toFixed(2)} GB</text>
        <text x={46} y={CHART_H + 14} fontSize={11} textAnchor="end" fill="currentColor">0</text>
        <text x={W - 20} y={CHART_H + 26} fontSize={11} textAnchor="end" fill="currentColor">{KV_MAX_TOKENS} tokens</text>
        <polyline points={points} fill="none" stroke={base} strokeWidth={2} />
        <circle cx={cx} cy={cy} r={5} fill={second} />
        <text x={Math.min(cx + 8, W - 150)} y={Math.max(cy - 8, 24)} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${gb(tokens).toFixed(3)} GB`}
        </text>
        {Array.from({length: totalBlocks}, (_, i) => (
          <rect key={i} x={(i % COLS) * (CELL + 2)} y={GRID_TOP + Math.floor(i / COLS) * (CELL + 2)} width={CELL} height={CELL}
            rx={3} fill={i < blocks ? second : third} opacity={i < blocks ? 1 : 0.35} />
        ))}
        <text x={0} y={height - 34} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${blocks} of ${totalBlocks} blocks taken: ${pagedSlots} slots for ${tokens} tokens, waste ${(wasted(tokens, pagedSlots) * 100).toFixed(1)}%`}
        </text>
        <text x={0} y={height - 14} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`reserving ${KV_MAX_TOKENS} slots ahead instead: waste ${(wasted(tokens, KV_MAX_TOKENS) * 100).toFixed(1)}%`}
        </text>
      </svg>
    </VizPanel>
  );
}
