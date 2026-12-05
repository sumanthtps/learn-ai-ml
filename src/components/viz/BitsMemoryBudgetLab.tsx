import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {
  BUDGET_MODELS,
  BUDGET_STEPS,
  WEIGHT_FORMATS,
  kvGB,
  maxTokens,
  roomGB,
  stepMs,
  tokensAt,
  weightsGB,
} from './bitsBudgetMath';
import {DIVERGING, seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const BAR_X = 20;
const BAR_W = 600;
const BAR_Y = 34;
const BAR_H = 44;
const CH_X = 60;
const CH_W = 560;
const CH_Y = 130;
const CH_H = 130;

export default function BitsMemoryBudgetLab() {
  const dark = useDarkViz();
  const tick = useTicker(BUDGET_STEPS, 350);
  const [modelId, setModelId] = useState('model70b');
  const [fmt, setFmt] = useState('INT8');
  const [vram, setVram] = useState(80);
  const [batch, setBatch] = useState(1);
  const [kvBytes, setKvBytes] = useState(2);
  const [bandwidth, setBandwidth] = useState(2);
  const [act, setAct] = useState(0);

  const m = BUDGET_MODELS.find((x) => x.id === modelId) ?? BUDGET_MODELS[0];
  const bytes = WEIGHT_FORMATS.find((x) => x.label === fmt)?.bytes ?? 2;
  const weights = weightsGB(m.paramsB, bytes);
  const room = roomGB(vram, weights, act);
  const limit = maxTokens(m, room, batch, kvBytes);
  const tokens = tokensAt(tick.t, m);
  const kv = kvGB(m, tokens, batch, kvBytes);
  const used = weights + act + kv;
  const free = vram - used;
  const fits = free >= 0;
  const ms = stepMs(weights, kv, bandwidth);
  const weightsFit = room >= 0;

  const base = seriesColor(0, dark);
  const second = seriesColor(1, dark);
  const third = seriesColor(2, dark);
  const bad = dark ? DIVERGING.dark.negative : DIVERGING.light.negative;

  const scale = Math.max(vram, used);
  const wPx = (g: number) => (g / scale) * BAR_W;
  const kvEnd = kvGB(m, m.seqMax, batch, kvBytes);
  const yMax = Math.max(kvEnd, room > 0 ? room : 0, 0.001) * 1.1;
  const cx = (t: number) => CH_X + (t / m.seqMax) * CH_W;
  const cy = (g: number) => CH_Y + CH_H - (Math.min(g, yMax) / yMax) * CH_H;
  const line = Array.from({length: BUDGET_STEPS + 1}, (_, i) => `${cx(tokensAt(i, m))},${cy(kvGB(m, tokensAt(i, m), batch, kvBytes))}`).join(' ');

  const pick = (label: string, value: string | number, set: (v: string) => void, options: [string | number, string][], aria: string) => (
    <label className={s.control}>
      {label}
      <select className={s.select} value={value} aria-label={aria} onChange={(e) => set(e.target.value)}>
        {options.map(([v, text]) => <option key={String(v)} value={v}>{text}</option>)}
      </select>
    </label>
  );

  const status = !weightsFit
    ? `weights alone need ${weights.toFixed(1)} GB: they do not fit in ${vram} GB`
    : fits
      ? `fits: ${free.toFixed(2)} GB free, room for up to ${limit.toLocaleString('en-US')} tokens at batch ${batch}`
      : `out of memory at ${limit.toLocaleString('en-US')} tokens: the cache has taken all the room`;

  return (
    <VizPanel
      title="One GPU memory budget: weights, KV cache and what is left"
      hint="Press Play. The context grows and the KV cache takes the room that the weights left. The dashed line is that room."
      legend={[
        {label: 'weights', color: base},
        {label: 'KV cache', color: second},
        {label: 'temporary values', color: third},
        {label: 'over the limit', color: bad},
      ]}
      table={{
        columns: ['tokens', 'KV cache GB', 'GB free', 'fits'],
        rows: [1024, 4096, 16384, m.seqMax].map((n) => {
          const g = kvGB(m, n, batch, kvBytes);
          const f = vram - weights - act - g;
          return [n.toLocaleString('en-US'), g.toFixed(3), f.toFixed(3), f >= 0 ? 'yes' : 'no'];
        }),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            tokens: {tokens.toLocaleString('en-US')}
            <input type="range" min={0} max={BUDGET_STEPS} step={1} value={tick.t} aria-label="Tokens in the context"
              onChange={(e) => tick.setT(Number(e.target.value))} />
          </label>
          {pick('model', modelId, setModelId, BUDGET_MODELS.map((x) => [x.id, x.label]), 'Model')}
          {pick('weights stored as', fmt, setFmt, WEIGHT_FORMATS.map((x) => [x.label, x.label]), 'Weight precision')}
          {pick('GPU memory', vram, (v) => setVram(Number(v)), [[40, '40 GB'], [80, '80 GB'], [160, '2 x 80 GB']], 'GPU memory in gigabytes')}
          {pick('batch', batch, (v) => setBatch(Number(v)), [1, 2, 4, 8, 16, 32].map((b) => [b, String(b)]), 'Batch size')}
          {pick('cache values', kvBytes, (v) => setKvBytes(Number(v)), [[2, '16-bit'], [1, '8-bit']], 'Bytes per cached value')}
          {pick('temporary values', act, (v) => setAct(Number(v)), [[0, '0 GB'], [2, '2 GB'], [5, '5 GB']], 'Gigabytes held for temporary values')}
          {pick('weights come from', bandwidth, (v) => setBandwidth(Number(v)), [[2, 'VRAM, 2 TB/s'], [0.064, 'CPU RAM, 64 GB/s']], 'Memory the weights are read from')}
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} 330`} role="img"
        aria-label={`${m.label}, weights ${weights.toFixed(1)} GB, KV cache ${kv.toFixed(2)} GB at ${tokens} tokens, ${status}`}>
        <text x={BAR_X} y={22} fontSize={12} fill="currentColor">{`${vram} GB of GPU memory`}</text>
        <rect x={BAR_X} y={BAR_Y} width={wPx(vram)} height={BAR_H} fill="none" stroke="currentColor" opacity={0.5} />
        <rect x={BAR_X} y={BAR_Y} width={wPx(weights)} height={BAR_H} fill={base} />
        <rect x={BAR_X + wPx(weights)} y={BAR_Y} width={wPx(act)} height={BAR_H} fill={third} />
        <rect x={BAR_X + wPx(weights + act)} y={BAR_Y} width={wPx(kv)} height={BAR_H} fill={fits ? second : bad} />
        <line x1={BAR_X + wPx(vram)} x2={BAR_X + wPx(vram)} y1={BAR_Y - 6} y2={BAR_Y + BAR_H + 6} stroke="currentColor" strokeWidth={2} />
        <text x={BAR_X} y={BAR_Y + BAR_H + 20} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`weights ${weights.toFixed(1)} GB   cache ${kv.toFixed(2)} GB   temporary ${act.toFixed(1)} GB   free ${free.toFixed(2)} GB`}
        </text>
        <line x1={CH_X} x2={CH_X} y1={CH_Y} y2={CH_Y + CH_H} stroke="currentColor" opacity={0.4} />
        <line x1={CH_X} x2={CH_X + CH_W} y1={CH_Y + CH_H} y2={CH_Y + CH_H} stroke="currentColor" opacity={0.4} />
        <text x={CH_X - 4} y={CH_Y + 8} fontSize={11} textAnchor="end" fill="currentColor">{`${yMax.toFixed(1)} GB`}</text>
        <text x={CH_X - 4} y={CH_Y + CH_H} fontSize={11} textAnchor="end" fill="currentColor">0</text>
        <text x={CH_X + CH_W} y={CH_Y + CH_H + 16} fontSize={11} textAnchor="end" fill="currentColor">{`${m.seqMax.toLocaleString('en-US')} tokens`}</text>
        <polyline points={line} fill="none" stroke={second} strokeWidth={2} />
        {room > 0 && (
          <>
            <line x1={CH_X} x2={CH_X + CH_W} y1={cy(room)} y2={cy(room)} stroke="currentColor" strokeDasharray="5 4" opacity={0.7} />
            <text x={CH_X + 6} y={cy(room) - 4} fontSize={11} fill="currentColor">{`room ${room.toFixed(1)} GB`}</text>
          </>
        )}
        <circle cx={cx(tokens)} cy={cy(kv)} r={5} fill={fits ? second : bad} />
        <text x={BAR_X} y={CH_Y + CH_H + 44} fontSize={12} fontFamily="monospace" fill={fits && weightsFit ? 'currentColor' : bad}>{status}</text>
        <text x={BAR_X} y={CH_Y + CH_H + 64} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`one token step reads ${(weights + kv).toFixed(1)} GB: at least ${ms.toFixed(1)} ms, at most ${(1000 / ms).toFixed(1)} tokens per second`}
        </text>
        <text x={BAR_X} y={CH_Y + CH_H + 84} fontSize={11} fill="currentColor" opacity={0.75}>{`cache shape: ${m.source}`}</text>
      </svg>
    </VizPanel>
  );
}
