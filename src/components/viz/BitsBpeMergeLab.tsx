import {useState} from 'react';

import {segment, startVocab, startWords, TEST_WORDS, trainBpe} from './bitsBpeMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const CHAR_PX = 7.4;
const CHIP_H = 20;

function chipWidth(text: string): number {
  return text.length * CHAR_PX + 12;
}

type ChipRowProps = {x: number; y: number; pieces: string[]; color: (p: string) => string; suffix?: string};

function ChipRow({x, y, pieces, color, suffix}: ChipRowProps) {
  let cx = x;
  const chips = pieces.map((p, i) => {
    const w = chipWidth(p);
    const el = (
      <g key={i}>
        <rect x={cx} y={y} width={w} height={CHIP_H} rx={4} fill={color(p)} fillOpacity={0.18}
          stroke={color(p)} strokeWidth={1.4} />
        <text x={cx + w / 2} y={y + 14} textAnchor="middle" fontSize={12} fontFamily="monospace"
          fill="currentColor">{p}</text>
      </g>
    );
    cx += w + 4;
    return el;
  });
  return (
    <g>
      {chips}
      {suffix && (
        <text x={cx + 6} y={y + 14} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.75}>
          {suffix}
        </text>
      )}
    </g>
  );
}

export default function BitsBpeMergeLab() {
  const dark = useDarkViz();
  const [minFreq, setMinFreq] = useState(0);
  const [mergesWanted, setMergesWanted] = useState(3);

  const all = trainBpe(minFreq);
  const available = all.length;
  const merges = Math.min(mergesWanted, available);
  const applied = all.slice(0, merges);
  const words = merges > 0 ? applied[merges - 1].words : startWords();
  const vocab = merges > 0 ? applied[merges - 1].vocab : startVocab();
  const rules = applied.map((st) => st.merged);
  const unlimited = trainBpe(0);
  const candidate = unlimited.length > merges ? unlimited[merges].ranked[0] : null;

  const base = seriesColor(0, dark);
  const merged = seriesColor(2, dark);
  const unk = seriesColor(1, dark);
  const colorOf = (p: string) => (p === '[UNK]' ? unk : p.length > 1 ? merged : base);

  let status: string;
  if (merges < available) {
    const next = all[merges].ranked[0];
    status = `next merge: (${next.a}, ${next.b}) ${next.count}`;
  } else if (candidate) {
    status = `stopped: best pair (${candidate.a}, ${candidate.b}) ${candidate.count} < min ${minFreq}`;
  } else {
    status = 'no pairs left: every word is one token';
  }

  const tableRows: (string | number)[][] = all.map((st, i) => [
    i + 1,
    `${st.merged.a} + ${st.merged.b} -> ${st.merged.a + st.merged.b}`,
    st.merged.count,
    st.ranked.slice(1).map((p) => `(${p.a}, ${p.b}) ${p.count}`).join(', ') || 'none',
    i < merges ? 'yes' : 'no',
  ]);
  TEST_WORDS.forEach((w) => {
    tableRows.push([`segment ${w}`, segment(w, rules, vocab).join(' '), '', '', '']);
  });

  return (
    <VizPanel
      title="Byte-pair encoding, one merge at a time"
      hint="Each merge glues the most frequent adjacent pair, counted with word frequencies, then the counts are redone on the rewritten words. Raise the minimum frequency to stop training early."
      legend={[
        {label: 'base character', color: base},
        {label: 'merged token', color: merged},
        {label: 'unknown [UNK]', color: unk},
      ]}
      table={{columns: ['step', 'merge', 'count', 'other top pairs', 'applied'], rows: tableRows}}
      controls={
        <>
          <label className={s.control}>
            merges applied: {merges} of {available}
            <input type="range" min={0} max={available} step={1} value={merges} aria-label="Number of BPE merges applied"
              onChange={(e) => setMergesWanted(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            min frequency: {minFreq}
            <input type="range" min={0} max={25} step={1} value={minFreq} aria-label="Minimum pair frequency"
              onChange={(e) => setMinFreq(Number(e.target.value))} />
          </label>
        </>
      }>
      <svg className={s.svg} viewBox="0 0 640 310" role="img"
        aria-label={`Corpus after ${merges} merges, vocabulary of ${vocab.length} symbols; ${TEST_WORDS.map(
          (w) => `${w} becomes ${segment(w, rules, vocab).join(' ')}`).join('; ')}`}>
        <text x={0} y={16} fontSize={13} fontWeight={700} fill="currentColor">corpus after {merges} merges</text>
        {words.map((w, i) => (
          <ChipRow key={i} x={0} y={28 + i * 27} pieces={w.symbols} color={colorOf} suffix={`x ${w.count}`} />
        ))}
        <text x={0} y={186} fontSize={13} fontWeight={700} fill="currentColor">new words, segmented</text>
        {TEST_WORDS.map((w, i) => (
          <g key={w}>
            <text x={0} y={212 + i * 27} fontSize={12} fontFamily="monospace" fill="currentColor">{w}</text>
            <ChipRow x={48} y={198 + i * 27} pieces={segment(w, rules, vocab)} color={colorOf} />
          </g>
        ))}
        <text x={330} y={16} fontSize={13} fontWeight={700} fill="currentColor">merge history (count, runners-up)</text>
        {applied.length === 0 && (
          <text x={330} y={40} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.75}>none yet</text>
        )}
        {applied.map((st, i) => (
          <text key={i} x={330} y={40 + i * 20} fontSize={12} fontFamily="monospace" fill="currentColor">
            {`${i + 1}. ${st.merged.a}+${st.merged.b} -> ${st.merged.a + st.merged.b}  ${st.merged.count}`}
            <tspan opacity={0.7}>{`  (${st.ranked.slice(1).map((p) => p.count).join(', ') || '-'})`}</tspan>
          </text>
        ))}
        <text x={330} y={200} fontSize={12} fontFamily="monospace" fill={merges < available ? merged : unk}>
          {status}
        </text>
        <text x={330} y={224} fontSize={12} fontFamily="monospace" fill="currentColor">
          vocabulary: {vocab.length} symbols
        </text>
        <text x={330} y={244} fontSize={11} fontFamily="monospace" fill="currentColor" opacity={0.8}>
          {vocab.slice(0, 9).join(' ')}
        </text>
        <text x={330} y={262} fontSize={11} fontFamily="monospace" fill="currentColor" opacity={0.8}>
          {vocab.slice(9).join(' ')}
        </text>
      </svg>
    </VizPanel>
  );
}
