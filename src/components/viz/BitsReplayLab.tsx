import {useState} from 'react';

import {BITS_REPLAY_BEFORE, BITS_REPLAY_FLOORS, BITS_REPLAY_RUNS} from './bitsReplayData';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 280;
const PAD_L = 48;
const PAD_R = 20;
const PAD_T = 16;
const PAD_B = 44;
const Y_MAX = 7;
const REPLAYS = [0, 0.02, 0.05, 0.1, 0.25, 0.5];
const PEAKS = [3e-3, 3e-4];

export default function BitsReplayLab() {
  const dark = useDarkViz();
  const [index, setIndex] = useState(2);
  const [peak, setPeak] = useState(3e-3);
  const [schedule, setSchedule] = useState<'cosine' | 'flat'>('cosine');

  const runs = REPLAYS.map((r) => BITS_REPLAY_RUNS.find((run) => run.schedule === schedule && run.peak === peak && run.replay === r)!);
  const current = runs[index];
  const x = (i: number) => PAD_L + ((W - PAD_L - PAD_R) * i) / (REPLAYS.length - 1);
  const y = (v: number) => PAD_T + (H - PAD_T - PAD_B) * (1 - v / Y_MAX);
  const colA = seriesColor(1, dark);
  const colB = seriesColor(0, dark);
  const ref = seriesColor(2, dark);
  const path = (key: 'lossA' | 'lossB') => runs.map((r, i) => `${x(i).toFixed(1)},${y(r[key]).toFixed(1)}`).join(' ');

  return (
    <VizPanel
      title="How much general data to replay during continued pre-training"
      hint="A tiny model trained on language A continues on language B. Lower loss is better. Watch loss on A (what it forgets) against loss on B (what it learns) as the replay share grows."
      legend={[
        {label: 'loss on A (old skill)', color: colA},
        {label: 'loss on B (new domain)', color: colB},
        {label: `loss on A before CPT, ${BITS_REPLAY_BEFORE.lossA.toFixed(3)}`, color: ref},
      ]}
      table={{
        columns: ['replay share', 'A sequences per batch of 128', 'loss on A', 'loss on B'],
        rows: runs.map((r) => [`${Math.round(r.replay * 100)}%`, r.oldPerBatch, r.lossA.toFixed(3), r.lossB.toFixed(3)]),
      }}
      controls={
        <>
          <label className={s.control}>
            replay share
            <input type="range" min={0} max={REPLAYS.length - 1} step={1} value={index} aria-label="Share of general sequences replayed in each batch" onChange={(e) => setIndex(Number(e.target.value))} />
            <span className={s.value}>{Math.round(REPLAYS[index] * 100)}%</span>
          </label>
          <label className={s.control}>
            peak learning rate
            <select className={s.select} value={peak} aria-label="Peak learning rate for CPT" onChange={(e) => setPeak(Number(e.target.value))}>
              {PEAKS.map((p) => (
                <option key={p} value={p}>
                  {p === 3e-3 ? '3e-3 (full)' : '3e-4 (low)'}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            schedule
            <select className={s.select} value={schedule} aria-label="Learning-rate schedule for CPT" onChange={(e) => setSchedule(e.target.value as 'cosine' | 'flat')}>
              <option value="cosine">re-warm + cosine</option>
              <option value="flat">flat</option>
            </select>
          </label>
          <span className={s.value} aria-live="polite">
            {current.oldPerBatch} of 128 sequences from A · loss A = {current.lossA.toFixed(3)} · loss B = {current.lossB.toFixed(3)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`With ${Math.round(REPLAYS[index] * 100)}% replay, loss on A is ${current.lossA.toFixed(3)} and loss on B is ${current.lossB.toFixed(3)}`}>
        <line className={s.axis} x1={PAD_L} y1={H - PAD_B} x2={W - PAD_R} y2={H - PAD_B} />
        <line className={s.axis} x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={H - PAD_B} />
        {[0, 1, 2, 3, 4, 5, 6, 7].map((v) => (
          <text key={v} className={s.tick} x={PAD_L - 6} y={y(v) + 4} textAnchor="end">
            {v}
          </text>
        ))}
        <line x1={PAD_L} y1={y(BITS_REPLAY_BEFORE.lossA)} x2={W - PAD_R} y2={y(BITS_REPLAY_BEFORE.lossA)} stroke={ref} strokeDasharray="5 4" />
        <line x1={PAD_L} y1={y(BITS_REPLAY_FLOORS.uniform)} x2={W - PAD_R} y2={y(BITS_REPLAY_FLOORS.uniform)} className={s.grid} />
        <text className={s.tick} x={W - PAD_R} y={y(BITS_REPLAY_FLOORS.uniform) - 4} textAnchor="end">
          uniform guess {BITS_REPLAY_FLOORS.uniform.toFixed(3)}
        </text>
        <line x1={x(index)} y1={PAD_T} x2={x(index)} y2={H - PAD_B} className={s.grid} />
        <polyline points={path('lossA')} fill="none" stroke={colA} strokeWidth={2.2} />
        <polyline points={path('lossB')} fill="none" stroke={colB} strokeWidth={2.2} />
        {runs.map((r, i) => (
          <g key={r.replay}>
            <circle cx={x(i)} cy={y(r.lossA)} r={i === index ? 6 : 3.5} fill={colA} />
            <circle cx={x(i)} cy={y(r.lossB)} r={i === index ? 6 : 3.5} fill={colB} />
            <text className={s.tick} x={x(i)} y={H - PAD_B + 16} textAnchor="middle">
              {Math.round(r.replay * 100)}%
            </text>
          </g>
        ))}
        <text className={s.dataLabel} x={x(index) + 8} y={y(current.lossA) - 8}>
          {current.lossA.toFixed(3)}
        </text>
        <text className={s.axisLabel} x={(PAD_L + W - PAD_R) / 2} y={H - 6} textAnchor="middle">
          replay share (general sequences in each batch)
        </text>
      </svg>
    </VizPanel>
  );
}
