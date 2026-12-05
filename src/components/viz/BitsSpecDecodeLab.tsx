import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {
  DRAFT,
  runIteration,
  TARGET,
  targetPasses,
  timeSpeedup,
  tokensPerPass,
  VOCAB,
} from './bitsSpecDecodeMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 340;
const PHASES = ['1 draft proposes 3 tokens', '2 target scores all in one pass', '3 check position 1', '4 check position 2', '5 resample or check position 3', '6 emit and restart'];

export default function BitsSpecDecodeLab() {
  const dark = useDarkViz();
  const [drafted2, setDrafted2] = useState(1);
  const [u, setU] = useState(0.25);
  const [v, setV] = useState(0.5);
  const [alpha, setAlpha] = useState(0.7);
  const [k, setK] = useState(5);
  const tick = useTicker(PHASES.length - 1, 900);
  const it = runIteration(drafted2, u, v);
  const t = tick.t;
  const tpp = tokensPerPass(alpha, k);
  const passes = targetPasses(500, alpha, k);
  const speed = timeSpeedup(alpha, k, 1 / 70);
  const tokensThisPass = it.accepted + 1;
  const status = `drafted ${it.positions.map((p) => p.word).join(' ')}; ${it.rejectedAt < 0 ? 'all kept' : `rejected at position ${it.rejectedAt + 1}, replaced by ${it.replacement}`}; ${tokensThisPass} tokens from one target pass; alpha ${alpha.toFixed(2)}, k ${k}: ${tpp.toFixed(2)} tokens per pass, ${passes.toFixed(0)} target passes for 500 tokens`;

  const change = (fn: () => void) => {
    fn();
    tick.reset();
  };

  const boxColour = (i: number) => {
    const pos = it.positions[i];
    const reveal = t >= 2 + i && !(i === 2 && t < 4);
    if (t < 1) return {fill: 'none', stroke: seriesColor(0, dark)};
    if (!reveal) return {fill: 'none', stroke: seriesColor(3, dark)};
    if (pos.status === 'keep') return {fill: seriesColor(2, dark), stroke: seriesColor(2, dark)};
    if (pos.status === 'reject') return {fill: seriesColor(1, dark), stroke: seriesColor(1, dark)};
    return {fill: 'none', stroke: '#868e96'};
  };

  const bx = 150;
  const bw = 120;
  const barTop = 150;
  const barH = 110;
  const gx = 40;
  const gw = 330;
  const gap = gw / VOCAB.length;
  const yy = (val: number) => barTop + barH - val * barH * 1.6;

  return (
    <VizPanel
      title="Speculative decoding: one draft, one verification pass"
      hint="Prompt: The cat sat on. The draft proposes three tokens. Defaults (mat drafted at position 2, u = 0.25, v = 0.50) reproduce the chapter: reject probability 0.40, replacement chances 0.857 for floor and 0.143 for lawn, two tokens emitted (the, floor). Position 3 values (on, p 0.90, q 0.80) are added for this lab."
      legend={[
        {label: 'target p', color: seriesColor(0, dark)},
        {label: 'draft q', color: seriesColor(3, dark)},
        {label: 'kept', color: seriesColor(2, dark)},
        {label: 'rejected', color: seriesColor(1, dark)},
      ]}
      table={{
        columns: ['position', 'drafted', 'p', 'q', 'reject probability', 'outcome'],
        rows: it.positions.map((p, i) => [i + 1, p.word, p.p.toFixed(2), p.q.toFixed(2), p.rejectProb.toFixed(2), p.status]),
      }}
      controls={
        <>
          <label className={s.control}>
            drafted word at position 2
            <select className={s.select} value={drafted2} aria-label="Word the draft sampled at position 2" onChange={(e) => change(() => setDrafted2(Number(e.target.value)))}>
              {VOCAB.map((w, i) => (
                <option key={w} value={i} disabled={DRAFT[i] === 0}>
                  {w}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            u (coin)
            <input type="range" min={0} max={1} step={0.05} value={u} aria-label="Uniform draw u for the coin" onChange={(e) => change(() => setU(Number(e.target.value)))} />
            <span className={s.value}>{u.toFixed(2)}</span>
          </label>
          <label className={s.control}>
            v (replacement)
            <input type="range" min={0} max={0.99} step={0.01} value={v} aria-label="Uniform draw v for the replacement" onChange={(e) => change(() => setV(Number(e.target.value)))} />
            <span className={s.value}>{v.toFixed(2)}</span>
          </label>
          <label className={s.control}>
            alpha
            <input type="range" min={0.1} max={0.95} step={0.05} value={alpha} aria-label="Acceptance rate alpha" onChange={(e) => setAlpha(Number(e.target.value))} />
            <span className={s.value}>{alpha.toFixed(2)}</span>
          </label>
          <label className={s.control}>
            k
            <input type="range" min={1} max={8} value={k} aria-label="Draft length k" onChange={(e) => setK(Number(e.target.value))} />
            <span className={s.value}>{k}</span>
          </label>
          <PlayBar playing={tick.playing} toggle={tick.toggle} step={tick.step} reset={tick.reset} />
          <span className={s.value} aria-live="polite">
            {status}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Speculative decoding step ${PHASES[t]}. ${status}`}>
        <text className={s.dataLabel} x={10} y={22}>
          {PHASES[t]}
        </text>
        <text className={s.tick} x={10} y={52}>
          prompt: The cat sat on
        </text>
        {it.positions.map((p, i) => {
          const c = boxColour(i);
          return (
            <g key={i}>
              <rect x={bx + i * (bw + 16)} y={38} width={bw} height={30} rx={4} fill={c.fill} fillOpacity={0.35} stroke={c.stroke} strokeWidth={2} />
              <text className={s.tick} x={bx + i * (bw + 16) + bw / 2} y={57} textAnchor="middle">
                {t >= 1 ? p.word : '?'}
              </text>
              {t >= 2 + i && !(i === 2 && t < 4) && (
                <text className={s.tick} x={bx + i * (bw + 16) + bw / 2} y={84} textAnchor="middle">
                  {p.status === 'discarded' ? 'discarded' : `p ${p.p.toFixed(2)}  q ${p.q.toFixed(2)}`}
                </text>
              )}
            </g>
          );
        })}
        <text className={s.tick} x={gx} y={118}>
          position 2: target p and draft q over the vocabulary
        </text>
        <line className={s.axis} x1={gx} y1={barTop + barH} x2={gx + gw} y2={barTop + barH} />
        {VOCAB.map((w, i) => (
          <g key={w}>
            <rect x={gx + i * gap + 6} y={yy(TARGET[i])} width={gap / 2 - 8} height={barTop + barH - yy(TARGET[i])} fill={seriesColor(0, dark)} />
            <rect x={gx + i * gap + gap / 2} y={yy(DRAFT[i])} width={gap / 2 - 8} height={Math.max(0, barTop + barH - yy(DRAFT[i]))} fill={seriesColor(3, dark)} />
            <text className={s.tick} x={gx + i * gap + gap / 2} y={barTop + barH + 14} textAnchor="middle">
              {w}
            </text>
            <text className={s.tick} x={gx + i * gap + gap / 2} y={barTop + barH + 28} textAnchor="middle">
              {t >= 4 && it.rejectedAt === 1 ? `p' ${it.adjusted[i].toFixed(3)}` : `${TARGET[i].toFixed(2)} / ${DRAFT[i].toFixed(2)}`}
            </text>
          </g>
        ))}
        <text className={s.tick} x={400} y={150}>
          {`reject probability at position 2: ${it.positions[1].rejectProb.toFixed(2)}`}
        </text>
        <text className={s.tick} x={400} y={170}>
          {`u = ${u.toFixed(2)}: ${it.positions[1].coin ? (u < it.positions[1].rejectProb ? 'u is below it, reject' : 'u is not below it, keep') : 'q is at most p, no coin'}`}
        </text>
        <text className={s.tick} x={400} y={190}>
          {`normaliser Z = ${it.z.toFixed(2)}`}
        </text>
        <text className={s.tick} x={400} y={210}>
          {t >= 4 && it.rejectedAt === 1 ? `v = ${v.toFixed(2)} picks ${it.replacement}` : 'replacement drawn only after a rejection'}
        </text>
        <text className={s.dataLabel} x={10} y={H - 44}>
          {t >= 5 ? `emitted: ${it.emitted.join(' ')}  (${tokensThisPass} tokens, one target pass)` : 'emitted: waiting'}
        </text>
        <text className={s.tick} x={10} y={H - 20}>
          {`speed (alpha ${alpha.toFixed(2)}, k ${k}): ${tpp.toFixed(2)} tokens per pass, ${passes.toFixed(0)} target passes for 500 tokens, time speed-up ${speed.toFixed(2)}x if the draft costs 1/70`}
        </text>
      </svg>
    </VizPanel>
  );
}
