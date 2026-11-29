import {useEffect, useState} from 'react';

import {CI_FAULTS, CI_STAGES, runCiPipeline} from './bitsCiGateMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {DIVERGING, seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 32;
const TOP = 28;
const NAME_X = 28;
const BAR_X = 300;
const BAR_W = 200;
const MAX_MIN = 6;

export default function BitsCiGateLab() {
  const dark = useDarkViz();
  const [fault, setFault] = useState('none');
  const [skip, setSkip] = useState('none');
  const ticker = useTicker(CI_STAGES.length, 600);
  const {t, setT} = ticker;

  useEffect(() => {
    setT(CI_STAGES.length);
  }, []);

  const run = runCiPipeline(fault === 'none' ? null : fault, skip === 'none' ? null : skip);
  const pass = seriesColor(2, dark);
  const fail = dark ? DIVERGING.dark.negative : DIVERGING.light.negative;
  const skipped = seriesColor(4, dark);
  const height = TOP + CI_STAGES.length * ROW + 44;

  const colorOf = (status: string) =>
    status === 'passed' ? pass : status === 'failed' ? fail : status === 'gate skipped' ? skipped : 'currentColor';

  const summary = run.shipped
    ? `A defect reached production. Gate skipped: ${skip}. Minutes used: ${run.minutes}.`
    : run.stoppedAt
      ? `Stopped at ${run.stoppedAt} after ${run.stagesRun} stages and ${run.minutes} minutes. Nothing was promoted.`
      : `All gates passed in ${run.minutes} minutes. The change is promoted.`;

  return (
    <VizPanel
      title="A change moving through the CI/CD gates"
      hint="Pick a fault to inject and press Play. The pipeline stops at the first stage that catches it, and later stages never run. Skip a gate to see the fault travel on to production."
      legend={[
        {label: 'passed', color: pass},
        {label: 'failed', color: fail},
        {label: 'gate skipped', color: skipped},
      ]}
      table={{
        columns: ['stage', 'phase', 'gate type', 'minutes', 'status'],
        rows: CI_STAGES.map((st, i) => [st.name, st.phase, st.gate, st.minutes, run.statuses[i]]),
      }}
      controls={
        <>
          <label className={s.control}>
            fault injected
            <select className={s.select} value={fault} aria-label="Fault injected into the change"
              onChange={(e) => { setFault(e.target.value); setT(CI_STAGES.length); }}>
              <option value="none">none</option>
              {CI_FAULTS.map((f) => (
                <option key={f.name} value={f.name}>{f.name}</option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            skip a gate
            <select className={s.select} value={skip} aria-label="Gate to skip"
              onChange={(e) => { setSkip(e.target.value); setT(CI_STAGES.length); }}>
              <option value="none">none</option>
              {CI_STAGES.map((st) => (
                <option key={st.name} value={st.name}>{st.name}</option>
              ))}
            </select>
          </label>
          <PlayBar playing={ticker.playing} toggle={ticker.toggle} step={ticker.step} reset={ticker.reset} />
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Fault ${fault}, skipped gate ${skip}. ${summary}`}>
        <text x={NAME_X} y={16} fontSize={12} fontWeight={700} fill="currentColor">stage</text>
        <text x={BAR_X} y={16} fontSize={12} fontWeight={700} fill="currentColor">minutes</text>
        <text x={BAR_X + BAR_W + 12} y={16} fontSize={12} fontWeight={700} fill="currentColor">status</text>
        {CI_STAGES.map((st, i) => {
          const y = TOP + i * ROW;
          const shown = i < t;
          const status = shown ? run.statuses[i] : 'not run';
          const color = colorOf(status);
          const active = i === t - 1;
          return (
            <g key={st.name} opacity={shown ? 1 : 0.4}>
              <text x={0} y={y + 18} fontSize={12} fontFamily="monospace" fill="currentColor">{i + 1}</text>
              <text x={NAME_X} y={y + 18} fontSize={13} fontFamily="monospace" fill="currentColor"
                fontWeight={active ? 700 : 400}>{st.name}</text>
              <rect x={BAR_X} y={y + 6} width={BAR_W} height={16} rx={3} fill="currentColor" opacity={0.08} />
              <rect x={BAR_X} y={y + 6} width={status === 'not run' || status === 'gate skipped' ? 0 : (st.minutes / MAX_MIN) * BAR_W}
                height={16} rx={3} fill={color} />
              <text x={BAR_X + BAR_W + 12} y={y + 18} fontSize={13} fontFamily="monospace" fill={status === 'not run' ? 'currentColor' : color}
                fontWeight={700}>{status}</text>
            </g>
          );
        })}
        <text x={0} y={height - 14} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.9}>{summary}</text>
      </svg>
    </VizPanel>
  );
}
