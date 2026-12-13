import {useState} from 'react';

import {PARAGRAPHS, fixedChunks, paragraphOwner, recursiveChunks, sentenceChunks, words} from './bitsChunkMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const PAD = 14;
type Mode = 'fixed' | 'overlap' | 'recursive' | 'sentence';

export default function BitsChunkingLab() {
  const dark = useDarkViz();
  const [mode, setMode] = useState<Mode>('fixed');
  const [size, setSize] = useState(50);
  const [overlap, setOverlap] = useState(6);
  const owner = paragraphOwner();
  const n = owner.length;
  const chunks =
    mode === 'fixed' ? fixedChunks(n, size, 0) : mode === 'overlap' ? fixedChunks(n, size, Math.min(overlap, size - 1)) : mode === 'recursive' ? recursiveChunks(size) : sentenceChunks(size);
  const x = (i: number) => PAD + ((W - 2 * PAD) * i) / n;
  const lanes = mode === 'overlap' ? 2 : 1;
  const H = 120 + lanes * 36;
  const mixed = chunks.filter((c) => new Set(owner.slice(c.start, c.end)).size > 1).length;
  const lens = chunks.map((c) => c.end - c.start);

  return (
    <VizPanel
      title="Chunking a 115-token document with three paragraphs"
      hint="Paragraphs: RAG (40 tokens), coffee (36), chunking (39). Fixed size 50 gives 50, 50 and 15. Recursive at 100 keeps the first two paragraphs together."
      legend={PARAGRAPHS.map((_, i) => ({label: ['RAG paragraph', 'coffee paragraph', 'chunking paragraph'][i], color: seriesColor(i, dark)}))}
      table={{
        columns: ['chunk', 'first token', 'last token', 'tokens', 'topics inside'],
        rows: chunks.map((c, i) => [i + 1, c.start + 1, c.end, c.end - c.start, new Set(owner.slice(c.start, c.end)).size]),
      }}
      controls={
        <>
          <label className={s.control}>
            method
            <select value={mode} aria-label="Chunking method" onChange={(e) => setMode(e.target.value as Mode)}>
              <option value="fixed">fixed size</option>
              <option value="overlap">fixed size with overlap</option>
              <option value="recursive">recursive (paragraph first)</option>
              <option value="sentence">sentence based</option>
            </select>
          </label>
          <label className={s.control}>
            chunk size (tokens)
            <input type="range" min={10} max={120} step={1} value={size} aria-label="Chunk size in tokens" onChange={(e) => setSize(Number(e.target.value))} />
            <span className={s.value}>{size}</span>
          </label>
          {mode === 'overlap' && (
            <label className={s.control}>
              overlap (tokens)
              <input type="range" min={0} max={30} step={1} value={overlap} aria-label="Overlap in tokens" onChange={(e) => setOverlap(Number(e.target.value))} />
              <span className={s.value}>{overlap}</span>
            </label>
          )}
          <span className={s.value} aria-live="polite">
            {chunks.length} chunks of {lens.join(', ')} tokens · {mixed} mix more than one topic
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${chunks.length} chunks, ${mixed} of them mixing topics`}>
        {owner.map((o, i) => (
          <rect key={i} x={x(i)} y={16} width={Math.max(1, x(i + 1) - x(i) - 0.6)} height={26} fill={seriesColor(o, dark)} opacity={0.55} />
        ))}
        {chunks.map((c, k) => {
          const lane = mode === 'overlap' ? k % 2 : 0;
          const y = 62 + lane * 38;
          const top = new Set(owner.slice(c.start, c.end));
          const fill = seriesColor(k, dark);
          return (
            <g key={k}>
              <rect x={x(c.start)} y={y} width={x(c.end) - x(c.start) - 1} height={28} rx={3} fill={fill} opacity={0.92} />
              <text x={(x(c.start) + x(c.end)) / 2} y={y + 18} textAnchor="middle" fill="#fff" fontSize={12} fontWeight={700}>
                {c.end - c.start}
              </text>
              {top.size > 1 && <circle cx={x(c.start) + 8} cy={y + 6} r={4} fill="#fff" />}
            </g>
          );
        })}
        <text x={PAD} y={H - 8} className={s.tick}>
          white dot: the chunk mixes more than one paragraph; {words(PARAGRAPHS[0]).length + words(PARAGRAPHS[1]).length + words(PARAGRAPHS[2]).length} tokens in all
        </text>
      </svg>
    </VizPanel>
  );
}
