import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {completedTasks, FLOW_SECONDS, FLOW_TASKS, simulateFlow} from './bitsFlowMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 40;
const TOP = 34;
const LEFT = 120;
const PLOT = 500;

export default function BitsFlowRetryLab() {
  const dark = useDarkViz();
  const [failing, setFailing] = useState(1);
  const [failures, setFailures] = useState(2);
  const [retries, setRetries] = useState(3);
  const [delay, setDelay] = useState(5);
  const [second, setSecond] = useState(false);

  const first = simulateFlow(failing, failures, retries, delay, [false, false, false, false]);
  const res = second
    ? simulateFlow(failing, 0, retries, delay, completedTasks(first))
    : first;
  const maxT = Math.max(res.total, 1);
  const ticker = useTicker(Math.max(1, Math.ceil(maxT)), 350);
  const now = Math.min(ticker.t, maxT);
  const scale = PLOT / Math.max(maxT, 27);
  const height = TOP + FLOW_TASKS.length * ROW + 50;

  const colors = {
    run: seriesColor(2, dark),
    fail: seriesColor(1, dark),
    wait: seriesColor(3, dark),
    cached: seriesColor(0, dark),
  };

  const label = (k: string) => (k === 'run' ? 'attempt succeeds' : k === 'fail' ? 'attempt fails' : k === 'wait' ? 'retry delay' : k);

  return (
    <VizPanel
      title="A flow of four tasks with retries, delay and caching"
      hint="Tasks run in dependency order. A failing task is retried after a delay. If retries run out, later tasks are never reached. Run 2 reuses the cached results of tasks that completed in run 1."
      legend={[
        {label: 'attempt succeeds', color: colors.run},
        {label: 'attempt fails', color: colors.fail},
        {label: 'retry delay', color: colors.wait},
        {label: 'cached result', color: colors.cached},
      ]}
      table={{
        columns: ['task', 'state', 'attempts', 'segments (kind start-end seconds)'],
        rows: FLOW_TASKS.map((t, i) => [
          t,
          res.states[i],
          String(res.attempts[i]),
          res.segments.filter((g) => g.task === i).map((g) => `${label(g.kind)} ${g.start}-${g.end}`).join('; ') || 'none',
        ]),
      }}
      controls={
        <>
          <label className={s.control}>
            task that fails
            <select className={s.select} value={failing} aria-label="Task that fails"
              onChange={(e) => { setFailing(Number(e.target.value)); ticker.reset(); }}>
              {FLOW_TASKS.map((t, i) => <option key={t} value={i}>{t}</option>)}
            </select>
          </label>
          <label className={s.control}>
            failed attempts before success: {failures}
            <input type="range" min={0} max={5} step={1} value={failures} aria-label="Failed attempts before success"
              onChange={(e) => { setFailures(Number(e.target.value)); ticker.reset(); }} />
          </label>
          <label className={s.control}>
            retries: {retries}
            <input type="range" min={0} max={4} step={1} value={retries} aria-label="Retries allowed"
              onChange={(e) => { setRetries(Number(e.target.value)); ticker.reset(); }} />
          </label>
          <label className={s.control}>
            retry delay seconds: {delay}
            <input type="range" min={0} max={10} step={1} value={delay} aria-label="Retry delay in seconds"
              onChange={(e) => { setDelay(Number(e.target.value)); ticker.reset(); }} />
          </label>
          <label className={s.control}>
            run
            <select className={s.select} value={second ? 'two' : 'one'} aria-label="Which run to show"
              onChange={(e) => { setSecond(e.target.value === 'two'); ticker.reset(); }}>
              <option value="one">run 1</option>
              <option value="two">run 2 with cache, service recovered</option>
            </select>
          </label>
          <PlayBar playing={ticker.playing} toggle={ticker.toggle} step={ticker.step} reset={ticker.reset} />
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`${second ? 'Run 2' : 'Run 1'}: ${FLOW_TASKS.map((t, i) => `${t} ${res.states[i]}`).join(', ')}. Total ${res.total} seconds.`}>
        {FLOW_TASKS.map((t, i) => {
          const y = TOP + i * ROW;
          return (
            <g key={t}>
              <text x={0} y={y + 20} fontSize={12} fontFamily="monospace" fill="currentColor">{t}</text>
              <rect x={LEFT} y={y + 4} width={PLOT} height={24} rx={3} fill="currentColor" opacity={0.06} />
              {res.segments.filter((g) => g.task === i).map((g, k) => {
                const x0 = LEFT + g.start * scale;
                if (g.kind === 'skipped') return null;
                if (g.kind === 'cached') {
                  return <rect key={k} x={LEFT} y={y + 4} width={6} height={24} rx={2} fill={colors.cached} />;
                }
                const shown = Math.max(0, Math.min(g.end, now) - g.start);
                return (
                  <rect key={k} x={x0} y={y + 4} width={shown * scale} height={24} rx={2}
                    fill={colors[g.kind]} opacity={g.kind === 'wait' ? 0.55 : 1} />
                );
              })}
              <text x={LEFT + PLOT - 4} y={y + 20} fontSize={11} textAnchor="end" fill="currentColor">
                {res.states[i]}
              </text>
            </g>
          );
        })}
        <line x1={LEFT + now * scale} x2={LEFT + now * scale} y1={TOP - 6} y2={TOP + FLOW_TASKS.length * ROW}
          stroke="currentColor" strokeWidth={1.5} />
        <text x={0} y={height - 14} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.85}>
          {`clock ${now}s of ${res.total}s   task seconds: ${FLOW_SECONDS.join(', ')}`}
        </text>
      </svg>
    </VizPanel>
  );
}
