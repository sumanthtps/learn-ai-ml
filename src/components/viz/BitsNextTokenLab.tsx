import {useState} from 'react';

import {distribution, drawCounts, generate, greedyIndex} from './bitsBigramMath';
import {BITS_BIGRAM_TABLE} from './bitsBigramData';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const TABLE = new Map(BITS_BIGRAM_TABLE);
const CONTEXTS = BITS_BIGRAM_TABLE.map(([prev]) => prev);
const DRAWS = 1000;
const W = 640;
const ROW = 44;
const LABEL_W = 110;
const BAR_W = 360;

export default function BitsNextTokenLab() {
  const dark = useDarkViz();
  const [prev, setPrev] = useState('the');
  const [temperature, setTemperature] = useState(1);
  const [mode, setMode] = useState<'greedy' | 'sample'>('greedy');
  const [seed, setSeed] = useState(1);

  const counts = TABLE.get(prev) ?? [];
  const probs = distribution(counts, temperature);
  const pick = greedyIndex(probs);
  const drawn = drawCounts(probs, DRAWS, seed);
  const sentence = generate(TABLE, mode, temperature, seed);
  const height = 40 + counts.length * ROW + 10;
  const base = seriesColor(0, dark);
  const accent = seriesColor(1, dark);
  const sampled = seriesColor(2, dark);

  const rows = counts.map(([w, c], i) => [w, c, probs[i].toFixed(3), drawn[i], i === pick ? 'greedy pick' : '']);

  return (
    <VizPanel
      title="From next-word counts to a choice"
      hint="The bigram model from the four-sentence corpus. Pick the previous word, then change the temperature and the decoding rule. Sampling uses a seeded generator in the browser, so its sentences differ from the NumPy samples printed above."
      legend={[
        {label: 'probability', color: base},
        {label: 'greedy pick', color: accent},
        {label: `share of ${DRAWS} sampled draws`, color: sampled},
      ]}
      table={{columns: ['next word', 'count', 'probability', `draws of ${DRAWS}`, ''], rows}}
      controls={
        <>
          <label className={s.control}>
            previous word
            <select className={s.select} value={prev} aria-label="Previous word"
              onChange={(e) => setPrev(e.target.value)}>
              {CONTEXTS.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            temperature: {temperature.toFixed(1)}
            <input type="range" min={0.1} max={3} step={0.1} value={temperature}
              aria-label="Temperature" onChange={(e) => setTemperature(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            decoding
            <select className={s.select} value={mode} aria-label="Decoding rule"
              onChange={(e) => setMode(e.target.value as 'greedy' | 'sample')}>
              <option value="greedy">greedy (most probable)</option>
              <option value="sample">sampling (draw by probability)</option>
            </select>
          </label>
          <label className={s.control}>
            seed: {seed}
            <input type="range" min={1} max={20} step={1} value={seed}
              aria-label="Random seed for sampling" onChange={(e) => setSeed(Number(e.target.value))} />
          </label>
          <span className={s.value} aria-live="polite">
            {mode === 'greedy' ? 'greedy' : `sampled (seed ${seed})`} sentence from &lt;s&gt;: “{sentence}”
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Next-word probabilities after ${prev} at temperature ${temperature.toFixed(1)}: ${counts.map(([w], i) => `${w} ${probs[i].toFixed(3)}`).join(', ')}`}>
        <text className={s.axisLabel} x={LABEL_W} y={20}>
          P(next | {prev}) at temperature {temperature.toFixed(1)}; thin bar = share of {DRAWS} draws
        </text>
        {counts.map(([w], i) => {
          const y = 36 + i * ROW;
          return (
            <g key={w}>
              <text className={s.dataLabel} x={LABEL_W - 10} y={y + 16} textAnchor="end">{w}</text>
              <rect x={LABEL_W} y={y} width={BAR_W * probs[i]} height={20} rx={3}
                fill={i === pick ? accent : base} />
              <rect x={LABEL_W} y={y + 24} width={BAR_W * (drawn[i] / DRAWS)} height={6} rx={2} fill={sampled} />
              <text className={s.dataLabel} x={LABEL_W + BAR_W * probs[i] + 8} y={y + 16}>
                {probs[i].toFixed(3)}
              </text>
              <text className={s.tick} x={W - 10} y={y + 30} textAnchor="end">{drawn[i]} of {DRAWS}</text>
            </g>
          );
        })}
      </svg>
    </VizPanel>
  );
}
