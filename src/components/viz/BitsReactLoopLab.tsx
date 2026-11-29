import {useState} from 'react';

import {
  SCENARIOS,
  buildTrace,
  costPerCall,
  dailyCost,
  flattenRows,
  runLoop,
  type Row,
  type ScenarioId,
} from './bitsReactMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {DIVERGING, seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 30;
const TOP = 78;
const KINDS: Row['kind'][] = ['Thought', 'Action', 'Observation', 'Reply', 'Answer', 'Stop'];

function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

export default function BitsReactLoopLab() {
  const dark = useDarkViz();
  const [scenario, setScenario] = useState<ScenarioId>('order');
  const [maxIter, setMaxIter] = useState(10);
  const [timeout, setTimeoutS] = useState(60);
  const [failLimit, setFailLimit] = useState(3);
  const [conversations, setConversations] = useState(1000);

  const result = runLoop(buildTrace(scenario, failLimit), maxIter, timeout);
  const rows = flattenRows(result);
  const tick = useTicker(rows.length, 700);
  const shown = Math.min(tick.t, rows.length);
  const calls = result.executed.length;
  const perDay = dailyCost(calls, conversations);
  const colour = (kind: Row['kind']) =>
    kind === 'Stop'
      ? dark ? DIVERGING.dark.negative : DIVERGING.light.negative
      : seriesColor(KINDS.indexOf(kind) % 5, dark);
  const height = TOP + rows.length * ROW + 40;
  const iterFrac = Math.min(1, calls / maxIter);
  const timeFrac = Math.min(1, result.seconds / timeout);
  const reset = () => tick.reset();

  return (
    <VizPanel
      title="A ReAct loop with its guards"
      hint="Press Play to reveal one line at a time. The two bars at the top show how close the loop came to its step limit and its time limit."
      legend={KINDS.map((k) => ({label: k, color: colour(k)}))}
      table={{
        columns: ['model call', 'kind', 'text', 'seconds so far'],
        rows: rows.map((r) => [r.call, r.kind, r.text, Math.min(
          result.seconds,
          result.executed.slice(0, r.call).reduce((a, c) => a + c.seconds, 0),
        ).toFixed(1)]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            scenario
            <select className={s.select} value={scenario} aria-label="Scenario"
              onChange={(e) => { setScenario(e.target.value as ScenarioId); reset(); }}>
              {SCENARIOS.map((sc) => <option key={sc.id} value={sc.id}>{sc.label}</option>)}
            </select>
          </label>
          <label className={s.control}>
            max iterations
            <input type="range" min={1} max={10} value={maxIter} aria-label="Maximum number of model calls"
              onChange={(e) => { setMaxIter(Number(e.target.value)); reset(); }} />
            <span className={s.value}>{maxIter}</span>
          </label>
          <label className={s.control}>
            timeout (s)
            <input type="range" min={10} max={120} step={5} value={timeout} aria-label="Task timeout in seconds"
              onChange={(e) => { setTimeoutS(Number(e.target.value)); reset(); }} />
            <span className={s.value}>{timeout}</span>
          </label>
          <label className={s.control}>
            failures before a tool is dropped
            <input type="range" min={1} max={6} value={failLimit} aria-label="Failures in a row before the tool is dropped"
              onChange={(e) => { setFailLimit(Number(e.target.value)); reset(); }} />
            <span className={s.value}>{failLimit}</span>
          </label>
          <label className={s.control}>
            conversations a day
            <input type="range" min={100} max={5000} step={100} value={conversations}
              aria-label="Conversations per day" onChange={(e) => setConversations(Number(e.target.value))} />
            <span className={s.value}>{conversations}</span>
          </label>
          <span className={s.value} aria-live="polite">
            stop: {result.stop} · model calls {calls} · {result.seconds.toFixed(1)} s · {costPerCall().toFixed(4)} per call ·
            per conversation {(calls * costPerCall()).toFixed(4)} · per day {perDay.toFixed(2)} · per 30 days {(perDay * 30).toFixed(2)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Scenario ${scenario}: stopped by ${result.stop} after ${calls} model calls and ${result.seconds.toFixed(1)} seconds`}>
        <text x={0} y={14} fontSize={12} fontWeight={700} fill="currentColor">model calls {calls} of {maxIter}</text>
        <rect x={190} y={4} width={300} height={12} rx={3} fill="currentColor" opacity={0.08} />
        <rect x={190} y={4} width={Math.max(2, 300 * iterFrac)} height={12} rx={3}
          fill={iterFrac >= 1 ? colour('Stop') : seriesColor(0, dark)} />
        <text x={0} y={40} fontSize={12} fontWeight={700} fill="currentColor">
          seconds {result.seconds.toFixed(1)} of {timeout}
        </text>
        <rect x={190} y={30} width={300} height={12} rx={3} fill="currentColor" opacity={0.08} />
        <rect x={190} y={30} width={Math.max(2, 300 * timeFrac)} height={12} rx={3}
          fill={timeFrac >= 1 ? colour('Stop') : seriesColor(1, dark)} />
        <text x={0} y={64} fontSize={12} fill="currentColor" opacity={0.85}>call · kind · text</text>
        {rows.slice(0, shown).map((r, i) => (
          <g key={`${r.call}-${r.kind}-${i}`}>
            <rect x={0} y={TOP + i * ROW + 3} width={W} height={ROW - 6} rx={4} fill={colour(r.kind)} opacity={0.14} />
            <rect x={0} y={TOP + i * ROW + 3} width={5} height={ROW - 6} rx={2} fill={colour(r.kind)} />
            <text x={14} y={TOP + i * ROW + 20} fontSize={12} fontFamily="monospace" fill="currentColor">
              {r.call}
            </text>
            <text x={36} y={TOP + i * ROW + 20} fontSize={12} fontWeight={700} fill="currentColor">{r.kind}</text>
            <text x={122} y={TOP + i * ROW + 20} fontSize={12} fontFamily="monospace" fill="currentColor">
              {clip(r.text, 62)}
            </text>
          </g>
        ))}
        {shown >= rows.length && (
          <text x={0} y={height - 12} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.85}>
            {`stopped by: ${result.stop}`}
          </text>
        )}
      </svg>
    </VizPanel>
  );
}
