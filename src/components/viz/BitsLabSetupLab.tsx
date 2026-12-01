import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {GPU_WARNING, problemById, SETUP_PROBLEMS, SETUP_STEPS, simulateSetup, type StepState} from './bitsLabSetupMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 26;
const TOP = 10;
const SYMBOL: Record<StepState, string> = {done: 'done', running: 'now', pending: 'wait', warn: 'warn', blocked: 'stop'};

export default function BitsLabSetupLab() {
  const dark = useDarkViz();
  const [problem, setProblem] = useState('none');
  const [gpus, setGpus] = useState(1);
  const [inspect, setInspect] = useState(1);
  const ticker = useTicker(SETUP_STEPS.length, 700);

  const result = simulateSetup(problem, gpus, ticker.t);
  const detail = SETUP_STEPS[inspect - 1];
  const height = TOP + SETUP_STEPS.length * ROW + 6;

  const colors: Record<StepState, string> = {
    done: seriesColor(2, dark),
    running: seriesColor(0, dark),
    pending: seriesColor(3, dark),
    warn: seriesColor(4, dark),
    blocked: seriesColor(1, dark),
  };

  const reset = () => ticker.reset();

  return (
    <VizPanel
      title="The lab set-up checklist, step by step"
      hint="Press Play to walk the 14 steps. Choose a problem to see where it stops you and what to do. Only two waits are known: the server start and the set-up script."
      legend={[
        {label: 'done', color: colors.done},
        {label: 'running', color: colors.running},
        {label: 'done with a warning', color: colors.warn},
        {label: 'blocked', color: colors.blocked},
        {label: 'not reached', color: colors.pending},
      ]}
      table={{
        columns: ['step', 'phase', 'state', 'known wait (min)', 'what you should see'],
        rows: SETUP_STEPS.map((st, i) => [i + 1, st.phase, result.states[i], st.waitMax > 0 ? `${st.waitMin} to ${st.waitMax}` : 'none', st.expect]),
      }}
      controls={
        <>
          <label className={s.control}>
            problem
            <select className={s.select} value={problem} aria-label="Problem to inject" onChange={(e) => { setProblem(e.target.value); reset(); }}>
              {SETUP_PROBLEMS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            GPUs requested: {gpus}
            <input type="range" min={1} max={4} step={1} value={gpus} aria-label="Number of GPUs requested" onChange={(e) => { setGpus(Number(e.target.value)); reset(); }} />
          </label>
          <label className={s.control}>
            inspect step: {inspect}
            <input type="range" min={1} max={SETUP_STEPS.length} step={1} value={inspect} aria-label="Step to inspect" onChange={(e) => setInspect(Number(e.target.value))} />
          </label>
          <PlayBar playing={ticker.playing} toggle={ticker.toggle} step={ticker.step} reset={ticker.reset} />
          <span className={s.value} aria-live="polite">
            {result.done} of {SETUP_STEPS.length} done · known waiting {result.waitLow} to {result.waitHigh} min · {result.note}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Set-up checklist with problem ${problemById(problem).label}: ${result.done} of ${SETUP_STEPS.length} steps done, ${result.warns} warnings, known waiting ${result.waitLow} to ${result.waitHigh} minutes.`}>
        {SETUP_STEPS.map((st, i) => {
          const y = TOP + i * ROW;
          const state = result.states[i];
          const chosen = i === inspect - 1;
          return (
            <g key={st.title}>
              {chosen && <rect x={0} y={y} width={W} height={ROW - 2} rx={4} fill="currentColor" opacity={0.08} />}
              <circle cx={16} cy={y + 12} r={8} fill={colors[state]} opacity={state === 'pending' ? 0.35 : 1} />
              <text x={16} y={y + 16} fontSize={10} textAnchor="middle" fill="#ffffff" fontWeight={700}>
                {i + 1}
              </text>
              <text x={34} y={y + 16} fontSize={12} fill="currentColor">
                {st.title}
              </text>
              <text x={W - 70} y={y + 16} fontSize={11} fontFamily="monospace" textAnchor="end" fill="currentColor" opacity={0.8}>
                {st.waitMax > 0 ? `${st.waitMin} to ${st.waitMax} min` : ''}
              </text>
              <text x={W - 8} y={y + 16} fontSize={11} fontFamily="monospace" textAnchor="end" fill="currentColor">
                {SYMBOL[state]}
              </text>
            </g>
          );
        })}
      </svg>
      <p className={s.value} aria-live="polite">
        Step {inspect}, {detail.title}. Do this: {detail.doThis} You should see: {detail.expect} What can go wrong: {detail.risk}
      </p>
      {gpus !== 1 && (
        <p className={s.value} role="status">
          {GPU_WARNING}
        </p>
      )}
    </VizPanel>
  );
}
