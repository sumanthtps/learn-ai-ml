import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {MEMORY_STREAM, QUERY_VECTOR, rankOrder, scoreMemories} from './bitsMemoryMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 46;
const TOP = 34;
const LABEL_W = 250;
const BAR_X = LABEL_W + 6;
const BAR_W = 300;
const TOP_K = 2;

export default function BitsMemoryRecallLab() {
  const dark = useDarkViz();
  const [wr, setWr] = useState(1);
  const [wi, setWi] = useState(1);
  const [wc, setWc] = useState(1);
  const [decay, setDecay] = useState(0.995);
  const [scaling, setScaling] = useState<'minmax' | 'raw'>('minmax');
  const tick = useTicker(MEMORY_STREAM.length + 1, 900);

  const scored = scoreMemories(MEMORY_STREAM, QUERY_VECTOR, decay, [wr, wi, wc], scaling);
  const order = rankOrder(scored);
  const topSet = new Set(order.slice(0, TOP_K));
  const shown = tick.t === 0 ? MEMORY_STREAM.length : Math.min(tick.t, MEMORY_STREAM.length);
  const ranked = tick.t === 0 || tick.t > MEMORY_STREAM.length;
  const maxScore = Math.max(wr + wi + wc, 0.0001);
  const colors = [seriesColor(0, dark), seriesColor(1, dark), seriesColor(2, dark)];
  const height = TOP + MEMORY_STREAM.length * ROW + 52;

  const slider = (label: string, value: number, set: (v: number) => void, aria: string) => (
    <label className={s.control}>
      {label}: {value.toFixed(1)}
      <input type="range" min={0} max={2} step={0.1} value={value} aria-label={aria}
        onChange={(e) => { set(Number(e.target.value)); tick.reset(); }} />
    </label>
  );

  const summary = order
    .slice(0, TOP_K)
    .map((k) => `${MEMORY_STREAM[k].time} ${MEMORY_STREAM[k].text} ${scored[k].score.toFixed(3)}`)
    .join('; ');

  return (
    <VizPanel
      title="Which memories does the 6 PM query retrieve?"
      hint="Press Play to score the memories one by one. Each score is recency, importance and relevance, each multiplied by its weight and added. The two highest scores are retrieved."
      legend={[
        {label: 'recency', color: colors[0]},
        {label: 'importance', color: colors[1]},
        {label: 'relevance', color: colors[2]},
      ]}
      table={{
        columns: ['time', 'memory', 'recency', 'importance', 'relevance', 'score', 'rank'],
        rows: MEMORY_STREAM.map((m, k) => [
          m.time,
          m.text,
          scored[k].recency.toFixed(3),
          scored[k].importance.toFixed(3),
          scored[k].relevance.toFixed(3),
          scored[k].score.toFixed(3),
          order.indexOf(k) + 1,
        ]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          {slider('recency weight', wr, setWr, 'Recency weight')}
          {slider('importance weight', wi, setWi, 'Importance weight')}
          {slider('relevance weight', wc, setWc, 'Relevance weight')}
          <label className={s.control}>
            decay per hour: {decay.toFixed(3)}
            <input type="range" min={0.8} max={0.999} step={0.001} value={decay} aria-label="Recency decay factor per hour"
              onChange={(e) => { setDecay(Number(e.target.value)); tick.reset(); }} />
          </label>
          <label className={s.control}>
            scaling
            <select className={s.select} value={scaling} aria-label="Score scaling"
              onChange={(e) => { setScaling(e.target.value as 'minmax' | 'raw'); tick.reset(); }}>
              <option value="minmax">min-max to 0 to 1</option>
              <option value="raw">raw values</option>
            </select>
          </label>
          <span className={s.value} aria-live="polite">
            {ranked ? `retrieved: ${summary}` : `scoring memory ${shown} of ${MEMORY_STREAM.length}`}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Weights recency ${wr.toFixed(1)}, importance ${wi.toFixed(1)}, relevance ${wc.toFixed(1)}, decay ${decay.toFixed(3)}. Retrieved: ${summary}`}>
        <text x={0} y={16} fontSize={12} fontWeight={700} fill="currentColor">memory</text>
        <text x={BAR_X} y={16} fontSize={12} fontWeight={700} fill="currentColor">weighted score</text>
        {MEMORY_STREAM.map((m, k) => {
          const y = TOP + k * ROW;
          const visible = k < shown;
          const sc = scored[k];
          const parts = [wr * sc.recency, wi * sc.importance, wc * sc.relevance];
          let x = BAR_X;
          const isTop = ranked && topSet.has(k);
          return (
            <g key={m.time} opacity={visible ? 1 : 0.15}>
              <text x={0} y={y + 14} fontSize={12} fontFamily="monospace" fill="currentColor" fontWeight={isTop ? 700 : 400}>
                {m.time} {m.text.length > 30 ? `${m.text.slice(0, 29)}...` : m.text}
              </text>
              <text x={0} y={y + 30} fontSize={11} fill="currentColor" opacity={0.8}>
                {`importance ${m.importance}, ${m.hoursAgo} h before the query`}
              </text>
              <rect x={BAR_X} y={y + 4} width={BAR_W} height={22} rx={3} fill="currentColor" opacity={0.08} />
              {visible && parts.map((p, j) => {
                const w = Math.max(0, (p / maxScore) * BAR_W);
                const rect = <rect key={j} x={x} y={y + 4} width={w} height={22} fill={colors[j]} />;
                x += w;
                return rect;
              })}
              {isTop && <rect x={BAR_X - 2} y={y + 2} width={BAR_W + 4} height={26} rx={4} fill="none" stroke="currentColor" strokeWidth={2} />}
              <text x={BAR_X + BAR_W + 8} y={y + 20} fontSize={13} fontFamily="monospace" fill="currentColor" fontWeight={isTop ? 700 : 400}>
                {visible ? sc.score.toFixed(3) : ''}
              </text>
            </g>
          );
        })}
        <text x={0} y={height - 14} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.85}>
          {ranked ? `retrieved (top ${TOP_K}): ${order.slice(0, TOP_K).map((k) => MEMORY_STREAM[k].time).join(' and ')}` : 'scoring...'}
        </text>
      </svg>
    </VizPanel>
  );
}
