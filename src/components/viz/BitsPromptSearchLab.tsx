import {useState} from 'react';

import {search, type DataSet} from './bitsPromptSearchMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 680;
const ROW = 30;
const LABEL_W = 230;
const BAR_W = 300;
const SET_NAMES: Record<DataSet, string> = {train: 'training', val: 'validation', all: 'all 16'};

export default function BitsPromptSearchLab() {
  const dark = useDarkViz();
  const [set, setSet] = useState<DataSet>('train');
  const [budget, setBudget] = useState(9);
  const tick = useTicker(budget, 800);

  const shownCount = tick.t === 0 ? budget : Math.min(tick.t, budget);
  const full = search(set, budget);
  const shown = search(set, shownCount);
  const keptColor = seriesColor(2, dark);
  const barColor = seriesColor(0, dark);
  const otherColor = seriesColor(1, dark);
  const kept = shown.best >= 0 ? shown.rows[shown.best] : null;
  const height = 9 * ROW + 70;

  return (
    <VizPanel
      title="Searching candidate instructions on a tiny labelled set"
      hint="Each candidate is scored on the chosen reviews and the best one so far is kept. Ties go to the shorter instruction. Play replays the search one candidate at a time; Reset shows the full result."
      legend={[
        {label: 'score on the chosen set', color: barColor},
        {label: 'kept candidate', color: keptColor},
        {label: 'score on the other set', color: otherColor},
      ]}
      table={{
        columns: ['candidate', 'words', `score on ${SET_NAMES[set]}`, `score on ${SET_NAMES[full.otherSet]}`],
        rows: full.rows.map((row) => [row.short, row.words, `${row.score}/${full.total}`, `${row.other}/${full.otherTotal}`]),
      }}
      controls={
        <>
          <label className={s.control}>
            score on
            <select className={s.select} value={set} aria-label="Which reviews score the candidates"
              onChange={(e) => setSet(e.target.value as DataSet)}>
              <option value="train">training (10 reviews)</option>
              <option value="val">validation (6 reviews)</option>
              <option value="all">all 16 reviews</option>
            </select>
          </label>
          <label className={s.control}>
            candidates tried: {budget}
            <input type="range" min={1} max={9} step={1} value={budget} aria-label="Number of candidate instructions tried"
              onChange={(e) => { setBudget(Number(e.target.value)); tick.reset(); }} />
          </label>
          <PlayBar {...tick} />
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={kept ? `Kept candidate ${kept.id} with score ${kept.score} of ${shown.total} on the ${SET_NAMES[set]} reviews` : 'No candidate tried'}>
        {full.rows.map((row, i) => {
          const visible = i < shownCount;
          const isKept = visible && shown.best === i;
          const y = 8 + i * ROW;
          return (
            <g key={row.id} opacity={visible ? 1 : 0.25}>
              <text x={0} y={y + 17} fontSize={12} fontFamily="monospace" fill="currentColor" fontWeight={isKept ? 700 : 400}>
                {`${row.id} ${row.short}`}
              </text>
              <rect x={LABEL_W} y={y + 3} width={BAR_W} height={11} rx={3} fill="currentColor" opacity={0.08} />
              <rect x={LABEL_W} y={y + 3} width={(row.score / full.total) * BAR_W} height={11} rx={3}
                fill={isKept ? keptColor : barColor} />
              <rect x={LABEL_W} y={y + 16} width={(row.other / full.otherTotal) * BAR_W} height={5} rx={2}
                fill={otherColor} opacity={0.8} />
              <text x={LABEL_W + BAR_W + 10} y={y + 14} fontSize={12} fontFamily="monospace" fill="currentColor">
                {visible ? `${row.score}/${full.total}  (${row.other}/${full.otherTotal})` : ''}
              </text>
            </g>
          );
        })}
        <text x={0} y={9 * ROW + 28} fontSize={13} fontFamily="monospace" fill="currentColor" fontWeight={700}>
          {kept
            ? `kept: candidate ${kept.id} (${kept.short}), ${kept.score}/${shown.total} on ${SET_NAMES[set]}`
            : 'nothing tried yet'}
        </text>
        <text x={0} y={9 * ROW + 50} fontSize={13} fontFamily="monospace" fill="currentColor">
          {kept ? `the same instruction scores ${kept.other}/${shown.otherTotal} on ${SET_NAMES[shown.otherSet]}` : ''}
        </text>
      </svg>
    </VizPanel>
  );
}
