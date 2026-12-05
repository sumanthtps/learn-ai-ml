import {useState} from 'react';

import {
  STEP_MODELS,
  STEP_WORDS,
  cacheBytes,
  cellState,
  formatBytes,
  rowsAtStep,
  rowsUpTo,
  scoresAtStep,
  scoresUpTo,
  sequenceLength,
} from './bitsKvStepMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const LABEL_W = 92;
const CELL = 34;
const ROW_H = 26;
const TOP = 34;

export default function BitsKvCacheStepLab() {
  const dark = useDarkViz();
  const [prompt, setPrompt] = useState(4);
  const [steps, setSteps] = useState(3);
  const [cached, setCached] = useState(true);
  const [modelIndex, setModelIndex] = useState(0);
  const [batch, setBatch] = useState(1);
  const tick = useTicker(steps, 900);
  const step = Math.min(tick.t, steps);

  const fresh = seriesColor(1, dark);
  const reused = seriesColor(2, dark);
  const redone = seriesColor(0, dark);
  const colour = {new: fresh, cached: reused, redone, none: 'transparent'};
  const letter = {new: 'N', cached: 'R', redone: 'W', none: ''};

  const columns = prompt + steps;
  const gridW = columns * CELL;
  const barsTop = TOP + (steps + 1) * ROW_H + 24;
  const height = barsTop + 118;
  const model = STEP_MODELS[modelIndex];
  const tokens = sequenceLength(prompt, step);
  const bytes = cacheBytes(tokens, model.bytesPerToken, batch);

  const withRows = rowsUpTo(prompt, step, true);
  const withoutRows = rowsUpTo(prompt, step, false);
  const withScores = scoresUpTo(prompt, step, true);
  const withoutScores = scoresUpTo(prompt, step, false);
  const barScale = (W - LABEL_W - 90) / Math.max(withoutRows, 1);

  const stepName = (n: number) => (n === 0 ? 'prefill' : `decode ${n}`);
  const pickNumber = (label: string, value: number, set: (v: number) => void, options: number[], aria: string) => (
    <label className={s.control}>
      {label}
      <select className={s.select} value={value} aria-label={aria} onChange={(e) => set(Number(e.target.value))}>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  );

  return (
    <VizPanel
      title="Decoding with and without a KV cache, one step at a time"
      hint="Press Step or Play. Each row is one step. N is a key and value computed now, R is one read from the cache, W is one computed again for nothing."
      legend={[
        {label: 'N: new key and value', color: fresh},
        {label: 'R: read from the cache', color: reused},
        {label: 'W: recomputed (no cache)', color: redone},
      ]}
      table={{
        columns: ['step', 'tokens so far', 'K,V rows with cache', 'K,V rows without', 'score entries with', 'score entries without'],
        rows: Array.from({length: steps + 1}, (_, n) => [
          stepName(n),
          sequenceLength(prompt, n),
          rowsAtStep(prompt, n, true),
          rowsAtStep(prompt, n, false),
          scoresAtStep(prompt, n, true),
          scoresAtStep(prompt, n, false),
        ]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            <input type="checkbox" checked={cached} aria-label="KV cache on"
              onChange={(e) => setCached(e.target.checked)} />
            KV cache on
          </label>
          {pickNumber('prompt tokens', prompt, setPrompt, [2, 3, 4, 5, 6, 8], 'Number of prompt tokens')}
          {pickNumber('decode steps', steps, (v) => { tick.setT(0); setSteps(v); }, [1, 2, 3, 4, 6, 8], 'Number of decode steps')}
          <label className={s.control}>
            model size
            <select className={s.select} value={modelIndex} aria-label="Model used for the byte count"
              onChange={(e) => setModelIndex(Number(e.target.value))}>
              {STEP_MODELS.map((m, i) => <option key={m.name} value={i}>{m.name}</option>)}
            </select>
          </label>
          {pickNumber('batch', batch, setBatch, [1, 4, 16], 'Batch size for the byte count')}
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`${stepName(step)}: ${cached ? 'with' : 'without'} a cache, ${rowsAtStep(prompt, step, cached)} key and value rows computed this step; running totals ${withRows} with a cache and ${withoutRows} without`}>
        {Array.from({length: columns}, (_, c) => (
          <text key={c} x={LABEL_W + c * CELL + CELL / 2} y={TOP - 8} fontSize={10} textAnchor="middle" fill="currentColor">
            {STEP_WORDS[c] ?? `t${c + 1}`}
          </text>
        ))}
        {Array.from({length: steps + 1}, (_, r) => (
          <g key={r} opacity={r <= step ? 1 : 0.18}>
            <text x={LABEL_W - 8} y={TOP + r * ROW_H + 17} fontSize={11} textAnchor="end" fill="currentColor"
              fontWeight={r === step ? 700 : 400}>
              {stepName(r)}
            </text>
            {Array.from({length: columns}, (_, c) => {
              const state = cellState(c, r, prompt, cached);
              return (
                <g key={c}>
                  <rect x={LABEL_W + c * CELL + 1} y={TOP + r * ROW_H + 1} width={CELL - 2} height={ROW_H - 2} rx={3}
                    fill={colour[state]} opacity={state === 'none' ? 0 : 0.85}
                    stroke={state === 'none' ? 'currentColor' : 'none'} strokeOpacity={0.15} />
                  <text x={LABEL_W + c * CELL + CELL / 2} y={TOP + r * ROW_H + 17} fontSize={11} fontWeight={700}
                    textAnchor="middle" fill="#ffffff">
                    {letter[state]}
                  </text>
                </g>
              );
            })}
          </g>
        ))}
        <rect x={LABEL_W - 2} y={TOP + step * ROW_H - 1} width={gridW + 4} height={ROW_H + 2} rx={4} fill="none"
          stroke="currentColor" strokeWidth={1.5} />
        <text x={0} y={barsTop - 6} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${stepName(step)}: ${tokens} tokens, ${rowsAtStep(prompt, step, cached)} K,V rows computed now, score matrix ${cached && step > 0 ? `1 x ${tokens}` : `${tokens} x ${tokens}`}`}
        </text>
        <text x={0} y={barsTop + 20} fontSize={11} fill="currentColor">with cache</text>
        <rect x={LABEL_W} y={barsTop + 8} width={Math.max(withRows * barScale, 2)} height={16} rx={3} fill={reused} />
        <text x={LABEL_W + Math.max(withRows * barScale, 2) + 6} y={barsTop + 20} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${withRows} rows, ${withScores} scores`}
        </text>
        <text x={0} y={barsTop + 48} fontSize={11} fill="currentColor">no cache</text>
        <rect x={LABEL_W} y={barsTop + 36} width={Math.max(withoutRows * barScale, 2)} height={16} rx={3} fill={redone} />
        <text x={LABEL_W + Math.max(withoutRows * barScale, 2) + 6} y={barsTop + 48} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${withoutRows} rows, ${withoutScores} scores`}
        </text>
        <text x={0} y={barsTop + 82} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${model.name}: ${model.bytesPerToken} bytes per token x ${tokens} tokens x batch ${batch}`}
        </text>
        <text x={0} y={barsTop + 102} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`cache holds ${formatBytes(bytes)} (fp16, all layers)`}
        </text>
      </svg>
    </VizPanel>
  );
}
