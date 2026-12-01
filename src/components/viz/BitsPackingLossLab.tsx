import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {BLOCKS, VOCAB, entropy, packStats, train, zipf} from './bitsPackingLossMath';
import {DIVERGING, seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const LEFT = 64;
const BAR = W - LEFT - 16;
const PLOT_L = 52;
const PLOT_R = 16;
const LOSS_TOP = 214;
const LOSS_H = 150;
const LR_TOP = 392;
const LR_H = 54;
const HEIGHT = 478;

export default function BitsPackingLossLab() {
  const dark = useDarkViz();
  const [block, setBlock] = useState(32);
  const [steps, setSteps] = useState(30);
  const [warmup, setWarmup] = useState(10);
  const [peak, setPeak] = useState(6);
  const [batch, setBatch] = useState(64);
  const tick = useTicker(steps - 1, 260);

  const stats = packStats(block);
  const run = train(steps, Math.min(warmup, steps - 1), peak, batch);
  const floor = entropy(zipf());
  const start = Math.log(VOCAB);
  const lossMax = Math.max(start * 1.05, ...run.map((p) => p.trueLoss), ...run.map((p) => p.batchLoss));
  const lrMax = Math.max(peak, 1e-9);
  const t = Math.min(tick.t, steps - 1);
  const now = run[t];

  const used = seriesColor(0, dark);
  const pad = DIVERGING[dark ? 'dark' : 'light'].mid;
  const cutColor = DIVERGING[dark ? 'dark' : 'light'].negative;
  const dropColor = seriesColor(1, dark);
  const trueColor = seriesColor(0, dark);
  const batchColor = seriesColor(1, dark);
  const lrColor = seriesColor(2, dark);

  const scale = Math.max(stats.rowSlots, stats.tokens, 1);
  const bx = (v: number) => (v / scale) * BAR;
  const px = (i: number) => PLOT_L + ((W - PLOT_L - PLOT_R) * i) / Math.max(steps - 1, 1);
  const ly = (v: number) => LOSS_TOP + LOSS_H * (1 - v / lossMax);
  const ry = (v: number) => LR_TOP + LR_H * (1 - v / lrMax);
  const upTo = run.slice(0, t + 1);
  const truePts = upTo.map((p, i) => `${px(i).toFixed(1)},${ly(p.trueLoss).toFixed(1)}`).join(' ');
  const lrPts = upTo.map((p, i) => `${px(i).toFixed(1)},${ry(p.lr).toFixed(1)}`).join(' ');
  const rowKept = stats.rowSlots - stats.padding;

  const tableRows: (string | number)[][] = [
    ...BLOCKS.map((b) => {
      const q = packStats(b);
      return [`block ${b}`, `one per row: ${q.rowSlots} slots`, `padding ${q.padding}`, `cut off ${q.cut}`, `packed rows ${q.packedRows}, dropped ${q.dropped}`];
    }),
    ...run.map((p) => [`step ${p.step}`, `lr ${p.lr.toFixed(3)}`, `batch loss ${p.batchLoss.toFixed(3)}`, `true loss ${p.trueLoss.toFixed(3)}`, '']),
  ];

  const slider = (label: string, value: number, min: number, max: number, step: number, set: (v: number) => void, aria: string) => (
    <label className={s.control}>
      {label}: {value}
      <input type="range" min={min} max={max} step={step} value={value} aria-label={aria} onChange={(e) => set(Number(e.target.value))} />
    </label>
  );

  return (
    <VizPanel
      title="Packing a corpus into blocks, then training on the blocks"
      hint="Top: 442 real documents (69,185 tokens) cut into blocks, with one document per row against packed. Bottom: a toy next-token model trained with warm-up then linear decay. Press Play to run the steps."
      legend={[
        {label: 'real tokens', color: used},
        {label: 'padding', color: pad},
        {label: 'cut off (one per row)', color: cutColor},
        {label: 'dropped tail (packed)', color: dropColor},
        {label: 'true loss', color: trueColor},
        {label: 'batch loss', color: batchColor},
        {label: 'learning rate', color: lrColor},
      ]}
      table={{columns: ['row', 'item 1', 'item 2', 'item 3', 'item 4'], rows: tableRows}}
      controls={
        <>
          <label className={s.control}>
            block size
            <select className={s.select} value={block} aria-label="Block size in tokens" onChange={(e) => setBlock(Number(e.target.value))}>
              {BLOCKS.map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          </label>
          {slider('steps', steps, 10, 60, 5, (v) => { setSteps(v); tick.reset(); }, 'Number of training steps')}
          {slider('warm-up', Math.min(warmup, steps - 1), 0, 20, 1, (v) => { setWarmup(v); tick.reset(); }, 'Warm-up steps')}
          {slider('peak step size', peak, 1, 60, 1, (v) => { setPeak(v); tick.reset(); }, 'Peak step size of the toy learning rate')}
          <label className={s.control}>
            batch tokens
            <select className={s.select} value={batch} aria-label="Tokens per batch" onChange={(e) => { setBatch(Number(e.target.value)); tick.reset(); }}>
              {[4, 16, 64, 256, 512].map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          </label>
          <PlayBar playing={tick.playing} toggle={tick.toggle} step={tick.step} reset={tick.reset} />
          <span className={s.value} aria-live="polite">
            step {t}: lr {now.lr.toFixed(2)}, true loss {now.trueLoss.toFixed(3)}
          </span>
        </>
      }>
      <svg
        className={s.svg}
        viewBox={`0 0 ${W} ${HEIGHT}`}
        role="img"
        aria-label={`Block ${block}: one document per row uses ${stats.rowSlots} slots with ${stats.padding} padding and ${stats.cut} tokens cut off; packing makes ${stats.packedRows} full rows and drops ${stats.dropped}. Training step ${t} of ${steps - 1}: learning rate ${now.lr.toFixed(2)}, true loss ${now.trueLoss.toFixed(3)}, floor ${floor.toFixed(3)}.`}>
        <text x={0} y={16} fontSize={12} fontWeight={700} fill="currentColor">
          {`block ${block}: ${stats.docs} documents, ${stats.tokens} tokens`}
        </text>
        <text x={0} y={46} fontSize={11} fill="currentColor">one per row</text>
        <rect x={LEFT} y={32} width={bx(rowKept)} height={22} fill={used} />
        <rect x={LEFT + bx(rowKept)} y={32} width={bx(stats.padding)} height={22} fill={pad} opacity={0.5} />
        <text x={LEFT} y={70} fontSize={11} fontFamily="monospace" fill="currentColor">
          {`${stats.rowRows} rows, ${stats.rowSlots} slots, padding ${stats.padding} (${((100 * stats.padding) / stats.rowSlots).toFixed(1)}%), cut off ${stats.cut} (${((100 * stats.cut) / stats.tokens).toFixed(1)}% of tokens)`}
        </text>
        <rect x={LEFT} y={78} width={bx(stats.cut)} height={8} fill={cutColor} />
        <text x={0} y={118} fontSize={11} fill="currentColor">packed</text>
        <rect x={LEFT} y={104} width={bx(stats.packedSlots)} height={22} fill={used} />
        <rect x={LEFT + bx(stats.packedSlots)} y={104} width={Math.max(bx(stats.dropped), stats.dropped > 0 ? 2 : 0)} height={22} fill={dropColor} />
        <text x={LEFT} y={142} fontSize={11} fontFamily="monospace" fill="currentColor">
          {`${stats.packedRows} rows, ${stats.packedSlots} slots, padding 0, dropped tail ${stats.dropped}`}
        </text>
        <text x={0} y={178} fontSize={12} fontWeight={700} fill="currentColor">
          {`toy training: ${steps} steps, warm-up ${Math.min(warmup, steps - 1)}, vocabulary ${VOCAB}`}
        </text>
        <text x={0} y={196} fontSize={11} fill="currentColor" opacity={0.85}>
          {`start ln ${VOCAB} = ${start.toFixed(3)}   floor (entropy) = ${floor.toFixed(3)}   batch of ${batch} tokens`}
        </text>
        <rect x={PLOT_L} y={LOSS_TOP} width={W - PLOT_L - PLOT_R} height={LOSS_H} fill="currentColor" opacity={0.05} />
        <line x1={PLOT_L} x2={W - PLOT_R} y1={ly(floor)} y2={ly(floor)} stroke="currentColor" strokeDasharray="4 3" opacity={0.6} />
        <text x={PLOT_L + 4} y={ly(floor) - 4} fontSize={10} fill="currentColor">floor</text>
        <line x1={PLOT_L} x2={W - PLOT_R} y1={ly(start)} y2={ly(start)} stroke="currentColor" strokeDasharray="1 3" opacity={0.6} />
        <text x={PLOT_L + 4} y={ly(start) - 4} fontSize={10} fill="currentColor">start</text>
        <text x={PLOT_L - 6} y={LOSS_TOP + 10} fontSize={10} textAnchor="end" fill="currentColor">{lossMax.toFixed(1)}</text>
        <text x={PLOT_L - 6} y={LOSS_TOP + LOSS_H} fontSize={10} textAnchor="end" fill="currentColor">0</text>
        <polyline points={truePts} fill="none" stroke={trueColor} strokeWidth={2.5} />
        {upTo.map((p, i) => (
          <circle key={p.step} cx={px(i)} cy={ly(p.batchLoss)} r={3} fill={batchColor} />
        ))}
        <circle cx={px(t)} cy={ly(now.trueLoss)} r={5} fill="none" stroke="currentColor" strokeWidth={2} />
        <text x={PLOT_L} y={LOSS_TOP + LOSS_H + 14} fontSize={10} fill="currentColor">loss</text>
        <rect x={PLOT_L} y={LR_TOP} width={W - PLOT_L - PLOT_R} height={LR_H} fill="currentColor" opacity={0.05} />
        <polyline points={lrPts} fill="none" stroke={lrColor} strokeWidth={2.5} />
        <circle cx={px(t)} cy={ry(now.lr)} r={4} fill={lrColor} />
        <text x={PLOT_L - 6} y={LR_TOP + 10} fontSize={10} textAnchor="end" fill="currentColor">{peak}</text>
        <text x={PLOT_L - 6} y={LR_TOP + LR_H} fontSize={10} textAnchor="end" fill="currentColor">0</text>
        <text x={PLOT_L} y={LR_TOP + LR_H + 14} fontSize={10} fill="currentColor">learning rate by step (0 to {steps - 1})</text>
      </svg>
    </VizPanel>
  );
}
