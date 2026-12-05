import {useState} from 'react';

import {PRESETS, finalOut, onlineSteps, standardResult} from './bitsOnlineSoftmaxMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 330;
const BLOCK_OPTIONS = [1, 2, 3, 6];
const f4 = (x: number) => x.toFixed(4);

export default function BitsOnlineSoftmaxLab() {
  const dark = useDarkViz();
  const [presetIdx, setPresetIdx] = useState(0);
  const [block, setBlock] = useState(2);

  const preset = PRESETS[presetIdx];
  const n = preset.scores.length;
  const steps = onlineSteps(preset.scores, preset.values, block);
  const tick = useTicker(steps.length, 900);
  const t = tick.t;
  const cur = t > 0 ? steps[t - 1] : null;
  const standard = standardResult(preset.scores, preset.values);
  const online = finalOut(steps);
  const finished = t >= steps.length;
  const processedUpTo = cur ? cur.end : 0;
  const mText = cur ? String(cur.mNew) : '-inf';
  const lText = cur ? f4(cur.l) : '0';
  const oText = cur ? f4(cur.o) : '0';
  const corrText = !cur
    ? 'no block processed yet'
    : cur.block === 1
      ? 'first block: nothing to correct yet'
      : cur.raised
        ? `correction exp(${cur.mOld} - ${cur.mNew}) = ${f4(cur.correction)}: the maximum rose, so the old l and o are scaled down`
        : `correction exp(${cur.mOld} - ${cur.mNew}) = ${f4(cur.correction)}: the maximum did not change`;
  const heldAtOnce = Math.min(block, n);
  const status = `${t} of ${steps.length} blocks processed, m ${mText}, l ${lText}, o ${oText}, ${heldAtOnce} scores held at once against ${n} for standard softmax`;

  const reset = (fn: () => void) => {
    fn();
    tick.reset();
  };

  const rows: (string | number)[][] = steps.map((st) => [
    st.block,
    preset.scores.slice(st.start, st.end).join(', '),
    st.blockMax,
    st.mNew,
    st.block === 1 ? '-' : f4(st.correction),
    f4(st.l),
    f4(st.o),
  ]);
  rows.push(['final', `o / l = ${f4(online)}`, '', '', '', '', `standard ${f4(standard.out)}`]);

  return (
    <VizPanel
      title="Online softmax: exact attention one block at a time"
      hint="One query attends to six keys. Press Play: each block updates three running numbers (m, l, o) and the final o / l equals the standard softmax result. Defaults (hand example, block size 2) end at 34.1239 after three blocks, with m = 2, 4, 4 and l = 1.3679, 1.2034, 1.6211."
      legend={[
        {label: 'processed', color: seriesColor(0, dark)},
        {label: 'current block', color: seriesColor(1, dark)},
        {label: 'waiting', color: '#868e96'},
      ]}
      table={{columns: ['block', 'scores', 'block max', 'running max m', 'correction', 'running sum l', 'output so far o'], rows}}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            scores
            <select className={s.select} value={presetIdx} aria-label="Choose the score row" onChange={(e) => reset(() => setPresetIdx(Number(e.target.value)))}>
              {PRESETS.map((p, i) => (
                <option key={p.name} value={i}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            block size
            <select className={s.select} value={block} aria-label="Block size in keys" onChange={(e) => reset(() => setBlock(Number(e.target.value)))}>
              {BLOCK_OPTIONS.map((o) => (
                <option key={o} value={o}>
                  {o}
                </option>
              ))}
            </select>
          </label>
          <span className={s.value} aria-live="polite">
            {status}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Online softmax over ${n} scores in blocks of ${block}. ${status}`}>
        <text className={s.dataLabel} x={20} y={22}>
          scores s and values v, grouped in blocks
        </text>
        {preset.scores.map((sc, i) => {
          const inCurrent = cur !== null && i >= cur.start && i < cur.end;
          const done = i < processedUpTo;
          const fill = inCurrent ? seriesColor(1, dark) : done ? seriesColor(0, dark) : 'none';
          const x = 20 + i * 100;
          return (
            <g key={i}>
              <rect x={x} y={32} width={92} height={46} rx={6} fill={fill} stroke={done ? 'none' : '#868e96'} strokeDasharray={done ? undefined : '3 3'} />
              <text x={x + 46} y={52} textAnchor="middle" fontSize={13} fill={done ? '#fff' : 'var(--text-strong)'}>
                {`s = ${sc}`}
              </text>
              <text x={x + 46} y={70} textAnchor="middle" fontSize={12} fill={done ? '#fff' : '#868e96'}>
                {`v = ${preset.values[i]}`}
              </text>
            </g>
          );
        })}
        <text className={s.dataLabel} x={20} y={110}>
          running values kept between blocks
        </text>
        {[
          ['m  (largest score so far)', mText],
          ['l  (running sum of exp)', lText],
          ['o  (weighted sum of v)', oText],
        ].map(([label, val], i) => (
          <g key={label}>
            <rect x={20 + i * 205} y={120} width={190} height={56} rx={8} fill="none" stroke={seriesColor(2, dark)} strokeWidth={1.5} />
            <text x={20 + i * 205 + 95} y={142} textAnchor="middle" fontSize={12} fill="var(--text-strong)">
              {label}
            </text>
            <text x={20 + i * 205 + 95} y={166} textAnchor="middle" fontSize={15} fontWeight={600} fill="var(--text-strong)">
              {val}
            </text>
          </g>
        ))}
        <text className={s.dataLabel} x={20} y={204}>
          {corrText}
        </text>
        <text className={s.dataLabel} x={20} y={236}>
          {finished ? `online result o / l = ${f4(online)}` : 'online result o / l: available after the last block'}
        </text>
        <text className={s.dataLabel} x={20} y={258}>
          {`standard softmax result = ${f4(standard.out)}${standard.naiveOverflows ? '   (plain exp overflows here: the maximum must be subtracted)' : ''}`}
        </text>
        <text className={s.dataLabel} x={20} y={286}>
          {`scores held at once: ${heldAtOnce}   standard softmax holds the whole row: ${n}`}
        </text>
        <text className={s.dataLabel} x={20} y={308}>
          {finished ? `difference ${Math.abs(online - standard.out).toExponential(1)}` : 'difference appears at the end'}
        </text>
      </svg>
    </VizPanel>
  );
}
