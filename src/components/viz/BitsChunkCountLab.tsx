import {useState} from 'react';

import {chunkCount} from './bitsChunkMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 170;
const PAD = 16;

export default function BitsChunkCountLab() {
  const dark = useDarkViz();
  const [tokens, setTokens] = useState(10000);
  const [size, setSize] = useState(512);
  const [ratio, setRatio] = useState(15);
  const [topK, setTopK] = useState(5);
  const overlap = Math.round((size * ratio) / 100);
  const stride = size - overlap;
  const count = chunkCount(tokens, size, overlap);
  const exact = tokens <= size ? 0 : (tokens - size) / stride;
  const x = (v: number) => PAD + ((W - 2 * PAD) * v) / tokens;
  const shown = Math.min(count, 40);

  return (
    <VizPanel
      title="How many chunks, and what they cost"
      hint="Defaults: 10,000 tokens, chunk 512, overlap 15% (77 tokens), stride 435, so (10,000 - 512) / 435 + 1 = 22.81, rounded up to 23 chunks."
      table={{
        columns: ['quantity', 'value'],
        rows: [
          ['overlap tokens', overlap],
          ['stride', stride],
          ['(N - size) / stride', exact.toFixed(2)],
          ['chunks', count],
          ['tokens sent to the LLM (size x top-k)', size * topK],
        ],
      }}
      controls={
        <>
          <label className={s.control}>
            document tokens N
            <input type="range" min={1000} max={50000} step={500} value={tokens} aria-label="Document tokens" onChange={(e) => setTokens(Number(e.target.value))} />
            <span className={s.value}>{tokens}</span>
          </label>
          <label className={s.control}>
            chunk size
            <input type="range" min={128} max={1024} step={64} value={size} aria-label="Chunk size" onChange={(e) => setSize(Number(e.target.value))} />
            <span className={s.value}>{size}</span>
          </label>
          <label className={s.control}>
            overlap %
            <input type="range" min={0} max={30} step={1} value={ratio} aria-label="Overlap percent" onChange={(e) => setRatio(Number(e.target.value))} />
            <span className={s.value}>{ratio}%</span>
          </label>
          <label className={s.control}>
            top-k retrieved
            <input type="range" min={1} max={10} step={1} value={topK} aria-label="Top k" onChange={(e) => setTopK(Number(e.target.value))} />
            <span className={s.value}>{topK}</span>
          </label>
          <span className={s.value} aria-live="polite">
            overlap {overlap} · stride {stride} · (N - size)/stride = {exact.toFixed(2)} → {count} chunks · prompt gets {size * topK} tokens
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${count} chunks`}>
        <rect x={PAD} y={14} width={W - 2 * PAD} height={22} fill={seriesColor(2, dark)} opacity={0.4} />
        {Array.from({length: shown}, (_, i) => {
          const a = i * stride;
          const b = Math.min(a + size, tokens);
          const lane = i % 3;
          return <rect key={i} x={x(a)} y={50 + lane * 26} width={Math.max(2, x(b) - x(a))} height={20} rx={2} fill={seriesColor(lane, dark)} opacity={0.88} />;
        })}
        <text x={PAD} y={H - 10} className={s.tick}>
          {count > shown ? `first ${shown} of ${count} chunks drawn` : `${count} chunks drawn`}
        </text>
      </svg>
    </VizPanel>
  );
}
