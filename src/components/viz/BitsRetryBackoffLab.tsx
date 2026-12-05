import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {
  clientRetryTimes,
  expectedWait,
  jitterMean,
  peakFirstRetry,
  retryDelays,
  RETRY_CLIENTS,
  RETRY_SHOWN,
  successProbability,
  worstWait,
  type Jitter,
} from './bitsRetryMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const LEFT = 70;
const PLOT = 540;
const BAR_TOP = 24;
const BAR_H = 90;
const LINE_TOP = 150;
const ROW = 13;

export default function BitsRetryBackoffLab() {
  const dark = useDarkViz();
  const [base, setBase] = useState(1);
  const [factor, setFactor] = useState(2);
  const [attempts, setAttempts] = useState(5);
  const [cap, setCap] = useState(30);
  const [jitter, setJitter] = useState<Jitter>('none');
  const [pFail, setPFail] = useState(0.5);

  const delays = retryDelays(base, factor, attempts, cap);
  const worst = worstWait(delays);
  const success = successProbability(pFail, attempts);
  const expected = expectedWait(pFail, delays, jitter);
  const times = clientRetryTimes(delays, jitter, RETRY_CLIENTS, 11);
  const peak = peakFirstRetry(times);
  const maxT = Math.max(worst, 1);
  const ticks = 40;
  const ticker = useTicker(ticks, 150);
  const now = (ticker.t / ticks) * maxT;
  const maxD = Math.max(...delays, 1);
  const height = LINE_TOP + RETRY_SHOWN * ROW + 40;
  const colors = {bar: seriesColor(0, dark), mean: seriesColor(1, dark), dot: seriesColor(2, dark)};
  const xOf = (t: number) => LEFT + (t / maxT) * PLOT;
  const reset = () => ticker.reset();

  return (
    <VizPanel
      title="Retry delays with exponential backoff and jitter"
      hint="Defaults: base 1 s, factor 2, 5 attempts, cap 30 s, no jitter, failure chance 0.5. The delays are 1, 2, 4 and 8 s (15 s in the worst case), the chance of finally succeeding is 0.96875 and the expected wait is 2 s. With 100 clients and no jitter all 100 retry at the same instant."
      legend={[
        {label: 'delay before retry (worst case)', color: colors.bar},
        {label: 'mean delay with jitter', color: colors.mean},
        {label: 'one client retrying', color: colors.dot},
      ]}
      table={{
        columns: ['retry', 'delay s', 'mean delay with jitter s', 'chance this retry is needed'],
        rows: [
          ...delays.map((d, i) => [
            String(i + 1),
            d.toFixed(2),
            jitterMean(d, jitter).toFixed(2),
            (pFail ** (i + 1)).toFixed(5),
          ]),
          ['worst-case total wait s', worst.toFixed(2), '', ''],
          ['chance of success', success.toFixed(5), '', ''],
          ['expected wait s', expected.toFixed(4), '', ''],
          [`peak clients in one 0.1 s of ${RETRY_CLIENTS}`, String(peak), '', ''],
        ],
      }}
      controls={
        <>
          <label className={s.control}>
            base delay seconds: {base}
            <input type="range" min={1} max={5} step={1} value={base} aria-label="Base delay in seconds"
              onChange={(e) => { setBase(Number(e.target.value)); reset(); }} />
          </label>
          <label className={s.control}>
            factor: {factor}
            <input type="range" min={1} max={3} step={0.5} value={factor} aria-label="Growth factor per retry"
              onChange={(e) => { setFactor(Number(e.target.value)); reset(); }} />
          </label>
          <label className={s.control}>
            max attempts: {attempts}
            <input type="range" min={1} max={8} step={1} value={attempts} aria-label="Maximum attempts"
              onChange={(e) => { setAttempts(Number(e.target.value)); reset(); }} />
          </label>
          <label className={s.control}>
            cap seconds: {cap}
            <input type="range" min={5} max={60} step={5} value={cap} aria-label="Cap on one delay in seconds"
              onChange={(e) => { setCap(Number(e.target.value)); reset(); }} />
          </label>
          <label className={s.control}>
            jitter
            <select className={s.select} value={jitter} aria-label="Jitter mode"
              onChange={(e) => { setJitter(e.target.value as Jitter); reset(); }}>
              <option value="none">none</option>
              <option value="equal">equal (half fixed, half random)</option>
              <option value="full">full (random from 0 to the delay)</option>
            </select>
          </label>
          <label className={s.control}>
            chance one attempt fails: {pFail.toFixed(2)}
            <input type="range" min={0} max={0.95} step={0.05} value={pFail} aria-label="Chance that one attempt fails"
              onChange={(e) => { setPFail(Number(e.target.value)); reset(); }} />
          </label>
          <PlayBar playing={ticker.playing} toggle={ticker.toggle} step={ticker.step} reset={ticker.reset} />
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Delays ${delays.map((d) => d.toFixed(1)).join(', ')} seconds. Worst-case wait ${worst.toFixed(1)} seconds. Chance of success ${success.toFixed(4)}. Expected wait ${expected.toFixed(2)} seconds. Peak ${peak} of ${RETRY_CLIENTS} clients retry within one tenth of a second.`}>
        {delays.length === 0 && (
          <text x={LEFT} y={BAR_TOP + 40} fontSize={12} fill="currentColor">one attempt, no retry</text>
        )}
        {delays.map((d, i) => {
          const bw = Math.min(PLOT / Math.max(delays.length, 1) - 8, 60);
          const x = LEFT + i * (bw + 8);
          const h = (d / maxD) * BAR_H;
          const mh = (jitterMean(d, jitter) / maxD) * BAR_H;
          return (
            <g key={i}>
              <rect x={x} y={BAR_TOP + BAR_H - h} width={bw} height={h} fill={colors.bar} rx={2} />
              <line x1={x} x2={x + bw} y1={BAR_TOP + BAR_H - mh} y2={BAR_TOP + BAR_H - mh}
                stroke={colors.mean} strokeWidth={3} />
              <text x={x + bw / 2} y={BAR_TOP + BAR_H + 12} fontSize={11} textAnchor="middle" fill="currentColor">
                {`${d.toFixed(0)}s`}
              </text>
            </g>
          );
        })}
        <text x={0} y={BAR_TOP + 10} fontSize={11} fill="currentColor">delay</text>
        <text x={0} y={LINE_TOP - 6} fontSize={11} fill="currentColor">{`${RETRY_SHOWN} of ${RETRY_CLIENTS} clients`}</text>
        {times.slice(0, RETRY_SHOWN).map((row, c) => {
          const y = LINE_TOP + c * ROW;
          return (
            <g key={c}>
              <line x1={LEFT} x2={LEFT + PLOT} y1={y + 5} y2={y + 5} stroke="currentColor" opacity={0.08} />
              <circle cx={xOf(0)} cy={y + 5} r={3} fill={colors.dot} opacity={0.5} />
              {row.map((t, k) => (t <= now ? <circle key={k} cx={xOf(t)} cy={y + 5} r={3.5} fill={colors.dot} /> : null))}
            </g>
          );
        })}
        <line x1={xOf(now)} x2={xOf(now)} y1={LINE_TOP - 4} y2={LINE_TOP + RETRY_SHOWN * ROW} stroke="currentColor" strokeWidth={1.5} />
        <text x={0} y={height - 8} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.85}>
          {`clock ${now.toFixed(1)}s of ${maxT.toFixed(1)}s   success ${success.toFixed(4)}   expected wait ${expected.toFixed(2)}s   peak ${peak}/${RETRY_CLIENTS}`}
        </text>
      </svg>
    </VizPanel>
  );
}
