import {useState} from 'react';

import {
  SEEDS,
  TEST_SIZE,
  VAL_SIZE,
  bestAt,
  coverage,
  runLoop,
  ruleText,
  testScore,
  type Decision,
  type SeedId,
} from './bitsGepaMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {DIVERGING, seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 17;
const CARD = 150;

function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

const DECISION_TEXT: Record<Decision, string> = {
  skip: 'skip: every example in the minibatch is already right',
  reject: 'reject: the rewrite did not beat its parent on the minibatch',
  accept: 'accept: the rewrite beat its parent, so score it on the validation set',
};

export default function BitsGepaLoopLab() {
  const dark = useDarkViz();
  const [seedId, setSeedId] = useState<SeedId>('strong');
  const [budget, setBudget] = useState(420);
  const [size, setSize] = useState(3);
  const [randomSeed, setRandomSeed] = useState(1);

  const result = runLoop(seedId, budget, size, randomSeed);
  const total = result.steps.length;
  const tick = useTicker(total, 450);
  const t = Math.min(tick.t, total);
  const reset = () => tick.reset();

  const visible = result.pool.filter((c) => c.born <= t);
  const best = bestAt(result, t);
  const cov = coverage(visible.map((c) => c.val));
  const step = t > 0 ? result.steps[t - 1] : null;
  const callsNow = step ? step.callsAfter : VAL_SIZE;
  const bestVal = visible[best].val.reduce((a, b) => a + b, 0);
  const seedTest = testScore([], seedId);
  const bestTest = testScore(visible[best].rules, seedId);
  const colour = (d: Decision) =>
    d === 'accept' ? DIVERGING[dark ? 'dark' : 'light'].positive
      : d === 'reject' ? DIVERGING[dark ? 'dark' : 'light'].negative
        : DIVERGING[dark ? 'dark' : 'light'].mid;
  const height = CARD + 30 + visible.length * ROW + 20;
  const lastRule = step && step.added.length > 0 ? ruleText(step.added[step.added.length - 1]) : 'no rewrite on this step';

  return (
    <VizPanel
      title="A reflection loop with a Pareto pool"
      hint="Press Play or Step. Each step picks a parent, tests it on a small minibatch, rewrites the instruction from the failures, and keeps the rewrite only if it scores better."
      legend={[
        {label: 'accept', color: colour('accept')},
        {label: 'reject', color: colour('reject')},
        {label: 'skip', color: colour('skip')},
        {label: 'validation score of a candidate', color: seriesColor(0, dark)},
        {label: 'best so far', color: seriesColor(1, dark)},
      ]}
      table={{
        columns: ['step', 'parent', 'minibatch before', 'minibatch after', 'decision', 'validation correct', 'metric calls'],
        rows: result.steps.map((r) => [
          r.step, r.parent, r.oldScore, r.newScore ?? '-', r.decision, r.valScore ?? '-', r.callsAfter,
        ]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            starting instruction
            <select className={s.select} value={seedId} aria-label="Starting instruction strength"
              onChange={(e) => { setSeedId(e.target.value as SeedId); reset(); }}>
              {SEEDS.map((sd) => <option key={sd.id} value={sd.id}>{sd.label}</option>)}
            </select>
          </label>
          <label className={s.control}>
            budget (metric calls)
            <input type="range" min={40} max={420} step={20} value={budget} aria-label="Budget in metric calls"
              onChange={(e) => { setBudget(Number(e.target.value)); reset(); }} />
            <span className={s.value}>{budget}</span>
          </label>
          <label className={s.control}>
            minibatch size
            <input type="range" min={1} max={5} value={size} aria-label="Minibatch size"
              onChange={(e) => { setSize(Number(e.target.value)); reset(); }} />
            <span className={s.value}>{size}</span>
          </label>
          <label className={s.control}>
            random seed
            <input type="range" min={1} max={9} value={randomSeed} aria-label="Random seed for choosing a parent"
              onChange={(e) => { setRandomSeed(Number(e.target.value)); reset(); }} />
            <span className={s.value}>{randomSeed}</span>
          </label>
          <span className={s.value} aria-live="polite">
            step {t} of {total} · calls {callsNow} of {budget} · pool {visible.length} · best validation {bestVal}/{VAL_SIZE} ·
            test: seed {seedTest}/{TEST_SIZE}, best {bestTest}/{TEST_SIZE}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Step ${t} of ${total}: pool of ${visible.length} candidates, best validation score ${bestVal} of ${VAL_SIZE}`}>
        {step ? (
          <g>
            <rect x={0} y={0} width={W} height={CARD - 10} rx={6} fill={colour(step.decision)} opacity={0.12} />
            <rect x={0} y={0} width={6} height={CARD - 10} rx={3} fill={colour(step.decision)} />
            <text x={16} y={20} fontSize={13} fontWeight={700} fill="currentColor">
              step {step.step}: parent is candidate {step.parent}
            </text>
            <text x={16} y={40} fontSize={12} fill="currentColor">
              minibatch of {size}: parent got {step.oldScore}{step.newScore !== null ? `, rewrite got ${step.newScore}` : ''}
            </text>
            <text x={16} y={60} fontSize={12} fontWeight={700} fill="currentColor">{DECISION_TEXT[step.decision]}</text>
            {step.failures.slice(0, 2).map(([text, gold], i) => (
              <text key={`${text}-${i}`} x={16} y={80 + i * 18} fontSize={12} fontFamily="monospace" fill="currentColor">
                {clip(`feedback: "${text}" should be ${gold}`, 78)}
              </text>
            ))}
            <text x={16} y={122} fontSize={12} fontFamily="monospace" fill="currentColor">
              {clip(`rewrite adds: ${lastRule}`, 78)}
            </text>
          </g>
        ) : (
          <g>
            <rect x={0} y={0} width={W} height={CARD - 10} rx={6} fill="currentColor" opacity={0.06} />
            <text x={16} y={30} fontSize={13} fontWeight={700} fill="currentColor">Start: the seed instruction is scored on all {VAL_SIZE} validation examples.</text>
            <text x={16} y={54} fontSize={12} fill="currentColor">Press Step or Play to run one iteration of the loop at a time.</text>
          </g>
        )}
        <text x={0} y={CARD + 14} fontSize={12} fontWeight={700} fill="currentColor">
          pool: candidate · validation correct out of {VAL_SIZE} · examples where it ties for best
        </text>
        {visible.map((c, i) => {
          const v = c.val.reduce((a, b) => a + b, 0);
          const y = CARD + 24 + i * ROW;
          const isBest = i === best;
          const isParent = step !== null && step.parent === i;
          return (
            <g key={`cand-${i}`}>
              <text x={0} y={y + 11} fontSize={12} fontFamily="monospace" fill="currentColor" fontWeight={isParent ? 700 : 400}>
                {String(i).padStart(2, ' ')}{isParent ? '*' : ' '}
              </text>
              <rect x={40} y={y + 1} width={260} height={ROW - 5} rx={3} fill="currentColor" opacity={0.08} />
              <rect x={40} y={y + 1} width={Math.max(2, (260 * v) / VAL_SIZE)} height={ROW - 5} rx={3}
                fill={isBest ? seriesColor(1, dark) : seriesColor(0, dark)} />
              <text x={310} y={y + 11} fontSize={12} fontFamily="monospace" fill="currentColor">
                {v}/{VAL_SIZE} · ties for best on {cov[i]}{isBest ? ' · best' : ''}{c.born === 0 ? ' · seed' : ''}
              </text>
            </g>
          );
        })}
      </svg>
    </VizPanel>
  );
}
