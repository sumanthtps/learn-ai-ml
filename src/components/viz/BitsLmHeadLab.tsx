import {useState} from 'react';

import {HEAD_E, HEAD_TOKENS, headLogits, headParams, softmax} from './bitsHeadMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 38;
const TOP = 30;
const BAR_X = 230;
const BAR_W = 330;

export default function BitsLmHeadLab() {
  const dark = useDarkViz();
  const [h1, setH1] = useState(1.0);
  const [h2, setH2] = useState(0.5);
  const [h3, setH3] = useState(0.0);
  const [temp, setTemp] = useState(1.0);
  const [tied, setTied] = useState(true);

  const h = [h1, h2, h3];
  const logits = headLogits(h);
  const probs = softmax(logits, temp);
  const best = probs.indexOf(Math.max(...probs));
  const params = headParams(HEAD_TOKENS.length, 3, tied);
  const base = seriesColor(0, dark);
  const top = seriesColor(2, dark);
  const height = TOP + HEAD_TOKENS.length * ROW + 40;

  const slider = (label: string, value: number, set: (v: number) => void, aria: string) => (
    <label className={s.control}>
      {label}: {value.toFixed(1)}
      <input type="range" min={-2} max={2} step={0.1} value={value} aria-label={aria}
        onChange={(e) => set(Number(e.target.value))} />
    </label>
  );

  return (
    <VizPanel
      title="From the final hidden state to next-token probabilities"
      hint="Each logit is the dot product of h with one row of the embedding table. Softmax turns the logits into probabilities that add up to 1; temperature divides the logits first."
      legend={[
        {label: 'probability', color: base},
        {label: 'most likely token', color: top},
      ]}
      table={{
        columns: ['token', 'row of E', 'logit u', 'probability y'],
        rows: HEAD_TOKENS.map((t, i) => [
          t,
          `[${HEAD_E[i].map((v) => v.toFixed(2)).join(', ')}]`,
          logits[i].toFixed(3),
          probs[i].toFixed(3),
        ]),
      }}
      controls={
        <>
          {slider('h dim 1', h1, setH1, 'Hidden state dimension 1')}
          {slider('h dim 2', h2, setH2, 'Hidden state dimension 2')}
          {slider('h dim 3', h3, setH3, 'Hidden state dimension 3')}
          <label className={s.control}>
            temperature: {temp.toFixed(1)}
            <input type="range" min={0.2} max={3} step={0.1} value={temp} aria-label="Softmax temperature"
              onChange={(e) => setTemp(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            head weights
            <select className={s.select} value={tied ? 'tied' : 'untied'} aria-label="Tied or untied head"
              onChange={(e) => setTied(e.target.value === 'tied')}>
              <option value="tied">tied to E</option>
              <option value="untied">separate matrix</option>
            </select>
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`h = [${h.map((v) => v.toFixed(1)).join(', ')}], temperature ${temp.toFixed(1)}: ${HEAD_TOKENS.map(
          (t, i) => `${t} ${probs[i].toFixed(3)}`).join(', ')}`}>
        <text x={0} y={16} fontSize={12} fontWeight={700} fill="currentColor">token</text>
        <text x={90} y={16} fontSize={12} fontWeight={700} fill="currentColor">logit u = h . row</text>
        <text x={BAR_X} y={16} fontSize={12} fontWeight={700} fill="currentColor">probability y</text>
        {HEAD_TOKENS.map((t, i) => {
          const y = TOP + i * ROW;
          const color = i === best ? top : base;
          return (
            <g key={t}>
              <text x={0} y={y + 18} fontSize={13} fontFamily="monospace" fill="currentColor">{t}</text>
              <text x={90} y={y + 18} fontSize={13} fontFamily="monospace" fill="currentColor">
                {logits[i].toFixed(3)}
              </text>
              <rect x={BAR_X} y={y + 4} width={BAR_W} height={20} rx={3} fill="currentColor" opacity={0.08} />
              <rect x={BAR_X} y={y + 4} width={Math.max(1, probs[i] * BAR_W)} height={20} rx={3} fill={color} />
              <text x={BAR_X + BAR_W + 8} y={y + 18} fontSize={13} fontFamily="monospace" fill="currentColor"
                fontWeight={i === best ? 700 : 400}>
                {probs[i].toFixed(3)}
              </text>
            </g>
          );
        })}
        <text x={0} y={height - 14} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.85}>
          {`next token (greedy): ${HEAD_TOKENS[best]}   embedding + head parameters: ${params} (${tied ? 'tied' : 'untied'})`}
        </text>
      </svg>
    </VizPanel>
  );
}
