import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {fullRun, partialRun, REPLY} from './bitsGenerationMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const STEPS = ['1 input', '2 probabilities', '3 select', '4 stop?'];
const CTX_OPTIONS = [41, 60, 2048];

export default function BitsGenerationLab() {
  const dark = useDarkViz();
  const [inputLen, setInputLen] = useState(40);
  const [maxNew, setMaxNew] = useState(14);
  const [maxCtx, setMaxCtx] = useState(2048);

  const run = fullRun(inputLen, maxNew, maxCtx);
  const tick = useTicker(run.steps * 4, 260);
  const done = Math.floor(tick.t / 4);
  const phase = tick.t >= run.steps * 4 ? -1 : tick.t % 4;
  const part = partialRun(run, done);
  const used = inputLen + part.tokens.length;
  const limit = maxCtx;
  const barW = 560;
  const frac = Math.min(1, used / limit);
  const reason = part.finished ? run.reason : 'running';
  const stopLine =
    run.steps === 0
      ? 'the prompt already fills the context window, so no token can be generated'
      : part.finished
        ? `stopped: ${run.reason}`
        : 'still generating';
  const status = `${part.forwardPasses} forward passes, ${part.processed} tokens processed without a cache, context ${used} of ${limit}, ${stopLine}`;

  const change = (fn: () => void) => {
    fn();
    tick.reset();
  };

  const rows: (string | number)[][] = [];
  for (let i = 0; i < run.steps; i++) rows.push([i + 1, run.tokens[i], run.perStep[i], inputLen + i + 1]);
  rows.push(['total', `stop: ${run.reason}`, run.processedNoCache, '']);

  return (
    <VizPanel
      title="One token at a time: generation, stopping and cost"
      hint="A scripted toy model, not a real LLM: it always replies with the same 13 tokens and then the end token. Defaults (input 40, max new tokens 14, max context 2048) stop on the end token after 14 forward passes and 651 tokens processed without a cache (14 x 40 + 0+1+...+13). Input 40 with max context 41 gives exactly 1 token, context full. Max new tokens 8 stops after 8, 348 tokens."
      legend={[
        {label: 'prompt tokens', color: seriesColor(0, dark)},
        {label: 'generated tokens', color: seriesColor(1, dark)},
      ]}
      table={{columns: ['step', 'token generated', 'tokens processed this step (no cache)', 'context after step'], rows}}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            input length
            <input type="range" min={5} max={60} value={inputLen} aria-label="Input length in tokens" onChange={(e) => change(() => setInputLen(Number(e.target.value)))} />
            <span className={s.value}>{inputLen}</span>
          </label>
          <label className={s.control}>
            max new tokens
            <input type="range" min={1} max={30} value={maxNew} aria-label="Maximum new tokens" onChange={(e) => change(() => setMaxNew(Number(e.target.value)))} />
            <span className={s.value}>{maxNew}</span>
          </label>
          <label className={s.control}>
            max context
            <select className={s.select} value={maxCtx} aria-label="Maximum context in tokens" onChange={(e) => change(() => setMaxCtx(Number(e.target.value)))}>
              {CTX_OPTIONS.map((o) => (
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
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Generation toy model. ${status}`}>
        <text className={s.dataLabel} x={40} y={22}>
          {`context ${used} / ${limit}`}
        </text>
        <rect x={40} y={30} width={barW} height={20} rx={4} fill="none" stroke="#868e96" />
        <rect x={40} y={30} width={barW * Math.min(1, inputLen / limit)} height={20} rx={4} fill={seriesColor(0, dark)} />
        <rect x={40 + barW * Math.min(1, inputLen / limit)} y={30} width={Math.max(0, barW * (frac - Math.min(1, inputLen / limit)))} height={20} fill={seriesColor(1, dark)} />
        {STEPS.map((label, i) => {
          const x = 40 + i * 144;
          const active = phase === i;
          const isStop = i === 3 && part.finished && run.steps > 0;
          return (
            <g key={label}>
              <rect x={x} y={70} width={128} height={34} rx={8} fill={active ? seriesColor(2, dark) : isStop ? seriesColor(1, dark) : 'none'} stroke={active || isStop ? 'none' : '#868e96'} strokeWidth={1.5} />
              <text x={x + 64} y={92} textAnchor="middle" fontSize={13} fill={active || isStop ? '#fff' : 'var(--text-strong)'}>
                {label}
              </text>
            </g>
          );
        })}
        <text className={s.dataLabel} x={40} y={130}>
          generated so far
        </text>
        {REPLY.map((tok, i) => {
          const col = i % 5;
          const row = Math.floor(i / 5);
          const x = 40 + col * 112;
          const y = 142 + row * 34;
          const on = i < part.tokens.length;
          return (
            <g key={i}>
              <rect x={x} y={y} width={104} height={26} rx={5} fill={on ? seriesColor(1, dark) : 'none'} stroke="#868e96" strokeDasharray={on ? undefined : '3 3'} />
              <text x={x + 52} y={y + 18} textAnchor="middle" fontSize={12} fill={on ? '#fff' : '#868e96'}>
                {on ? tok.replace(/ /g, '·') : String(i + 1)}
              </text>
            </g>
          );
        })}
        <text className={s.dataLabel} x={40} y={262}>
          {`forward passes ${part.forwardPasses}   tokens processed without a cache ${part.processed}`}
        </text>
        <text className={s.dataLabel} x={40} y={284}>
          {`stop reason: ${reason === 'running' ? (run.steps === 0 ? 'context full' : 'not yet') : reason}`}
        </text>
      </svg>
    </VizPanel>
  );
}
