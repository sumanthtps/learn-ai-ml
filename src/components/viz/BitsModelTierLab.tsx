import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {TIER_QUERIES, tierQueries, tierResult} from './bitsTierMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const CELL = 56;
const GAP = 8;

export default function BitsModelTierLab() {
  const dark = useDarkViz();
  const [easy, setEasy] = useState(0.8);
  const [toSmall, setToSmall] = useState(0.8);
  const [ratio, setRatio] = useState(20);
  const [catchRate, setCatchRate] = useState(0);
  const tick = useTicker(TIER_QUERIES, 600);

  const input = {easy, toSmall, priceRatio: 1 / ratio, catchRate};
  const result = tierResult(input);
  const queries = tierQueries(input);
  const shown = queries.slice(0, tick.t);
  const running = shown.reduce((acc, q) => acc + q.cost, 0);
  const smallColor = seriesColor(2, dark);
  const largeColor = seriesColor(1, dark);
  const width = TIER_QUERIES * (CELL + GAP);

  return (
    <VizPanel
      title="Routing queries between a small and a large model"
      hint="Press Play: each query goes to the small or the large model. The cost is relative to sending everything to the large model (1.00)."
      legend={[
        {label: 'small model', color: smallColor},
        {label: 'large model', color: largeColor},
      ]}
      table={{
        columns: ['query', 'easy', 'tier', 'expected cost'],
        rows: queries.map((q) => [q.id, q.easy ? 'yes' : 'no', q.small ? 'small' : 'large', q.cost.toFixed(4)]),
      }}
      controls={
        <>
          <label className={s.control}>
            easy share: {Math.round(easy * 100)}%
            <input type="range" min={0} max={1} step={0.1} value={easy} aria-label="Share of queries that are easy"
              onChange={(e) => setEasy(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            sent to small: {Math.round(toSmall * 100)}%
            <input type="range" min={0} max={1} step={0.1} value={toSmall} aria-label="Share of queries sent to the small model"
              onChange={(e) => setToSmall(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            small costs 1/{ratio} of large
            <input type="range" min={2} max={50} step={1} value={ratio} aria-label="Price of the large model divided by the small model"
              onChange={(e) => setRatio(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            validator catch rate: {Math.round(catchRate * 100)}%
            <input type="range" min={0} max={1} step={0.1} value={catchRate} aria-label="Share of wrong small answers the validator sends to the large model"
              onChange={(e) => setCatchRate(Number(e.target.value))} />
          </label>
          <PlayBar {...tick} />
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${width} 190`} role="img"
        aria-label={`Relative cost ${result.cost.toFixed(3)}, saving ${(result.saving * 100).toFixed(1)} percent, share of answers right ${result.quality.toFixed(4)}`}>
        {queries.map((q, i) => {
          const x = i * (CELL + GAP);
          const visible = i < tick.t;
          const color = q.small ? smallColor : largeColor;
          return (
            <g key={q.id} opacity={visible ? 1 : 0.25}>
              <rect x={x} y={8} width={CELL} height={56} rx={6} fill={color} opacity={0.85} />
              <text x={x + CELL / 2} y={30} textAnchor="middle" fontSize={13} fontWeight={700} fill="#ffffff">{`Q${q.id}`}</text>
              <text x={x + CELL / 2} y={50} textAnchor="middle" fontSize={11} fill="#ffffff">{q.easy ? 'easy' : 'hard'}</text>
              <text x={x + CELL / 2} y={84} textAnchor="middle" fontSize={11} fontFamily="monospace" fill="currentColor">
                {q.small ? 'small' : 'large'}
              </text>
              <text x={x + CELL / 2} y={100} textAnchor="middle" fontSize={11} fontFamily="monospace" fill="currentColor">
                {visible ? q.cost.toFixed(2) : ''}
              </text>
            </g>
          );
        })}
        <text x={0} y={132} fontSize={13} fontFamily="monospace" fill="currentColor">
          {`running cost: ${running.toFixed(3)} of ${TIER_QUERIES} (all large would be ${TIER_QUERIES})`}
        </text>
        <text x={0} y={154} fontSize={13} fontFamily="monospace" fill="currentColor" fontWeight={700}>
          {`cost per query ${result.cost.toFixed(3)}   saving ${(result.saving * 100).toFixed(1)}%`}
        </text>
        <text x={0} y={176} fontSize={13} fontFamily="monospace" fill="currentColor">
          {`answers right ${(result.quality * 100).toFixed(2)}%   escalated ${(result.escalated * 100).toFixed(2)}% of queries`}
        </text>
      </svg>
    </VizPanel>
  );
}
