import {useState} from 'react';

import {MAX_MERGES, TOKENIZER_SENTENCES, UNK, compare, vocabSizes} from './bitsTokenizerMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const CHAR_PX = 7.4;
const CHIP_H = 20;
const LINE_H = 26;
const HEAD_H = 40;

type Placed = {token: string; x: number; line: number; w: number};

function layout(tokens: string[]): {placed: Placed[]; lines: number} {
  let x = 0;
  let line = 0;
  const placed: Placed[] = [];
  tokens.forEach((token) => {
    const w = Array.from(token).length * CHAR_PX + 12;
    if (x + w > W && x > 0) {
      x = 0;
      line += 1;
    }
    placed.push({token, x, line, w});
    x += w + 4;
  });
  return {placed, lines: line + 1};
}

export default function BitsTokenizerCompareLab() {
  const dark = useDarkViz();
  const tick = useTicker(MAX_MERGES, 350);
  const [choice, setChoice] = useState(1);
  const [custom, setCustom] = useState('');

  const merges = tick.t;
  const typed = custom.trim().replace(/\s+/g, ' ');
  const text = typed !== '' ? typed : TOKENIZER_SENTENCES[choice];
  const rows = compare(text, merges);
  const vocab = vocabSizes(merges);
  const vocabOf: Record<string, number> = vocab;
  const colors = [seriesColor(0, dark), seriesColor(2, dark), seriesColor(3, dark)];
  const unk = seriesColor(1, dark);

  const blocks = rows.map((r) => ({row: r, ...layout(r.tokens)}));
  let y = 0;
  const offsets = blocks.map((b) => {
    const top = y;
    y += HEAD_H + b.lines * LINE_H + 10;
    return top;
  });
  const height = y;

  const tableRows: (string | number)[][] = rows.map((r) => [
    r.name,
    r.tokens.length,
    r.fertility.toFixed(2),
    r.charsPerToken.toFixed(2),
    r.unknown,
    vocabOf[r.name],
  ]);
  [0, 5, 10, 20, 30, 40].forEach((m) => {
    const bpe = compare(text, m)[2];
    tableRows.push([`bpe with ${m} merges`, bpe.tokens.length, bpe.fertility.toFixed(2), bpe.charsPerToken.toFixed(2), bpe.unknown, vocabSizes(m).bpe]);
  });

  return (
    <VizPanel
      title="One sentence, three tokenizers"
      hint="Press Play. The BPE tokenizer learns one more merge at each step, so its token count falls from the character count towards the word count. Pick a sentence or type your own."
      legend={[
        {label: 'token', color: colors[0]},
        {label: 'BPE piece longer than one character', color: colors[2]},
        {label: 'unknown [UNK]', color: unk},
      ]}
      table={{columns: ['tokenizer', 'tokens', 'fertility', 'characters per token', 'unknown', 'vocabulary'], rows: tableRows}}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            BPE merges: {merges}
            <input type="range" min={0} max={MAX_MERGES} step={1} value={merges} aria-label="Number of BPE merges learned"
              onChange={(e) => tick.setT(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            sentence
            <select className={s.select} value={choice} aria-label="Preset sentence"
              onChange={(e) => setChoice(Number(e.target.value))}>
              {TOKENIZER_SENTENCES.map((t, i) => <option key={t} value={i}>{t}</option>)}
            </select>
          </label>
          <label className={s.control}>
            or type your own
            <input type="text" value={custom} maxLength={60} aria-label="Your own sentence"
              onChange={(e) => setCustom(e.target.value)} />
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`${text}: ${rows.map((r) => `${r.name} ${r.tokens.length} tokens, fertility ${r.fertility.toFixed(2)}`).join('; ')}, with ${merges} BPE merges`}>
        {blocks.map((b, bi) => (
          <g key={b.row.name} transform={`translate(0 ${offsets[bi]})`}>
            <text x={0} y={14} fontSize={13} fontWeight={700} fill="currentColor">
              {`${b.row.name}: ${b.row.tokens.length} tokens`}
            </text>
            <text x={0} y={31} fontSize={11} fontFamily="monospace" fill="currentColor" opacity={0.8}>
              {`fertility ${b.row.fertility.toFixed(2)} per word, ${b.row.charsPerToken.toFixed(2)} characters per token, ${b.row.unknown} unknown, vocabulary ${vocabOf[b.row.name]}`}
            </text>
            {b.placed.map((p, i) => {
              const c = p.token === UNK ? unk : b.row.name === 'bpe' && Array.from(p.token).length > 1 ? colors[2] : colors[0];
              const cy = HEAD_H + p.line * LINE_H;
              return (
                <g key={i}>
                  <rect x={p.x} y={cy} width={p.w} height={CHIP_H} rx={4} fill={c} fillOpacity={0.18} stroke={c} strokeWidth={1.4} />
                  <text x={p.x + p.w / 2} y={cy + 14} textAnchor="middle" fontSize={12} fontFamily="monospace" fill="currentColor">
                    {p.token}
                  </text>
                </g>
              );
            })}
          </g>
        ))}
      </svg>
    </VizPanel>
  );
}
