import {useState} from 'react';

import {phases} from './bitsPrefillDecodeMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const BAR_X = 90;
const BAR_W = 420;

export default function BitsPrefillDecodeLab() {
  const dark = useDarkViz();
  const [tokens, setTokens] = useState(6);
  const [stream, setStream] = useState(2);
  const [arith, setArith] = useState(1);

  const ph = phases(tokens, stream, arith);
  const scale = Math.max(...ph.map((p) => p.streamUs + p.arithUs));

  return (
    <VizPanel
      title="Weight streaming against arithmetic, prefill and decode"
      hint="Defaults: 6 tokens, 2 microseconds to stream the weights once, 1 microsecond of arithmetic per token. Prefill streams once and has a ratio of 3.0. Decode streams six times and has 0.5."
      legend={[
        {label: 'weight streaming (memory)', color: seriesColor(1, dark)},
        {label: 'arithmetic (compute)', color: seriesColor(0, dark)},
      ]}
      table={{
        columns: ['phase', 'streaming us', 'arithmetic us', 'arithmetic / streaming', 'limited by'],
        rows: ph.map((p) => [p.name, p.streamUs, p.arithUs, p.ratio.toFixed(2), p.bound]),
      }}
      controls={
        <>
          <label className={s.control}>
            tokens: {tokens}
            <input type="range" min={1} max={32} step={1} value={tokens} aria-label="Tokens in the prompt"
              onChange={(e) => setTokens(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            weight streaming per pass (us): {stream}
            <input type="range" min={1} max={8} step={1} value={stream} aria-label="Microseconds to stream the weights once"
              onChange={(e) => setStream(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            arithmetic per token (us): {arith}
            <input type="range" min={1} max={8} step={1} value={arith} aria-label="Microseconds of arithmetic per token"
              onChange={(e) => setArith(Number(e.target.value))} />
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} 190`} role="img"
        aria-label={`Prefill ratio ${ph[0].ratio.toFixed(2)}, ${ph[0].bound}. Decode ratio ${ph[1].ratio.toFixed(2)}, ${ph[1].bound}.`}>
        {ph.map((p, i) => {
          const y = 18 + i * 70;
          const w1 = (p.streamUs / scale) * BAR_W;
          const w2 = (p.arithUs / scale) * BAR_W;
          return (
            <g key={p.name}>
              <text x={0} y={y + 20} fontSize={13} fontWeight={700} fill="currentColor">{p.name}</text>
              <rect x={BAR_X} y={y} width={Math.max(1, w1)} height={28} fill={seriesColor(1, dark)} />
              <rect x={BAR_X + w1} y={y} width={Math.max(1, w2)} height={28} fill={seriesColor(0, dark)} />
              <text x={BAR_X} y={y + 46} fontSize={12} fontFamily="monospace" fill="currentColor">
                {`stream ${p.streamUs} us, arithmetic ${p.arithUs} us, ratio ${p.ratio.toFixed(2)}: ${p.bound}`}
              </text>
            </g>
          );
        })}
      </svg>
    </VizPanel>
  );
}
