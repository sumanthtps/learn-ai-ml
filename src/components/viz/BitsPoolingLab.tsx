import {useState} from 'react';

import {
  DIMS,
  SENTENCES,
  type Pooling,
  cosine,
  countedTokens,
  dot,
  isCounted,
  l2,
  pool,
  tokensFor,
} from './bitsPoolingMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {sequentialColor, seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const LABEL_W = 96;
const CELL_W = 74;
const ROW_H = 24;
const TOP = 40;
const POOLING_NAMES: Record<Pooling, string> = {
  cls: 'CLS pooling',
  mean: 'mean pooling',
  max: 'max pooling',
};

const fmt = (v: number) => v.toFixed(3);
const vec = (v: number[]) => `[${v.map((x) => x.toFixed(3)).join(', ')}]`;

export default function BitsPoolingLab() {
  const dark = useDarkViz();
  const [kind, setKind] = useState<Pooling>('mean');
  const [includeSpecial, setIncludeSpecial] = useState(false);
  const [padCount, setPadCount] = useState(0);
  const [maskPadding, setMaskPadding] = useState(true);
  const [otherIndex, setOtherIndex] = useState(1);

  const first = SENTENCES[0];
  const other = SENTENCES[otherIndex];
  const tokens = tokensFor({sentence: first, includeSpecial, padCount});
  const otherTokens = tokensFor({sentence: other, includeSpecial, padCount});
  const tick = useTicker(tokens.length, 800);
  const step = Math.min(tick.t, tokens.length);

  const running = pool(tokens, kind, includeSpecial, maskPadding, step);
  const finalA = pool(tokens, kind, includeSpecial, maskPadding);
  const finalB = pool(otherTokens, kind, includeSpecial, maskPadding);
  const cos = cosine(finalA, finalB);
  const dotAB = dot(finalA, finalB);
  const dist = l2(finalA, finalB);
  const counted = kind === 'cls' ? Math.min(step, 1) : countedTokens(tokens, includeSpecial, maskPadding, step);

  const used = seriesColor(2, dark);
  const skipped = seriesColor(1, dark);
  const pooledColour = seriesColor(0, dark);
  const gridTop = TOP;
  const poolY = gridTop + tokens.length * ROW_H + 16;
  const textY = poolY + ROW_H + 30;
  const height = textY + 96;
  const maxValue = 0.6;

  const select = (label: string, aria: string, value: number | string, set: (v: string) => void, options: [string, string][]) => (
    <label className={s.control}>
      {label}
      <select className={s.select} value={value} aria-label={aria} onChange={(e) => set(e.target.value)}>
        {options.map(([v, text]) => <option key={v} value={v}>{text}</option>)}
      </select>
    </label>
  );

  const rowNote = (i: number) => {
    if (i >= step) return 'waiting';
    if (kind === 'cls') return i === 0 ? 'used' : 'skipped';
    return isCounted(tokens[i], includeSpecial, maskPadding) ? 'used' : 'skipped';
  };

  const cell = (x: number, y: number, value: number, key: string, fill: string, ink: string, bold = false) => (
    <g key={key}>
      <rect x={x} y={y} width={CELL_W - 4} height={ROW_H - 4} rx={3} fill={fill} />
      <text x={x + (CELL_W - 4) / 2} y={y + 15} fontSize={11} textAnchor="middle" fill={ink}
        fontWeight={bold ? 700 : 400} fontFamily="monospace">
        {value.toFixed(3)}
      </text>
    </g>
  );

  return (
    <VizPanel
      title="From token vectors to one sentence vector: CLS, mean and max pooling"
      hint="Defaults: mean pooling of today, is, saturday gives [0.200, 0.200, 0.267, 0.233]. Press Step or Play to feed the tokens in one at a time."
      legend={[
        {label: 'token used by the pool', color: used},
        {label: 'token left out', color: skipped},
        {label: 'pooled vector', color: pooledColour},
      ]}
      table={{
        columns: ['pooling', 'sentence', 'pooled vector', 'cosine to first', 'dot with first', 'L2 to first'],
        rows: (['cls', 'mean', 'max'] as Pooling[]).flatMap((k) =>
          SENTENCES.map((sent) => {
            const a = pool(tokensFor({sentence: first, includeSpecial, padCount}), k, includeSpecial, maskPadding);
            const b = pool(tokensFor({sentence: sent, includeSpecial, padCount}), k, includeSpecial, maskPadding);
            return [POOLING_NAMES[k], sent.label, vec(b), fmt(cosine(a, b)), fmt(dot(a, b)), fmt(l2(a, b))];
          }),
        ),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          {select('pooling', 'Pooling strategy', kind, (v) => setKind(v as Pooling), [
            ['cls', 'CLS'], ['mean', 'mean'], ['max', 'max'],
          ])}
          <label className={s.control}>
            <input type="checkbox" checked={includeSpecial} aria-label="Include CLS and SEP in the pool"
              onChange={(e) => setIncludeSpecial(e.target.checked)} />
            include [CLS] and [SEP]
          </label>
          {select('padding slots', 'Number of padding slots', padCount, (v) => { tick.setT(0); setPadCount(Number(v)); },
            [['0', '0'], ['2', '2'], ['4', '4']])}
          <label className={s.control}>
            <input type="checkbox" checked={maskPadding} aria-label="Ignore padding with the attention mask"
              onChange={(e) => setMaskPadding(e.target.checked)} />
            ignore padding
          </label>
          {select('compare with', 'Second sentence', otherIndex, (v) => setOtherIndex(Number(v)),
            SENTENCES.slice(1).map((sent, i): [string, string] => [String(i + 1), sent.label]))}
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`${POOLING_NAMES[kind]} of ${first.label}: ${vec(finalA)}. Cosine to ${other.label} is ${fmt(cos)}, dot product ${fmt(dotAB)}.`}>
        {Array.from({length: DIMS}, (_, d) => (
          <text key={d} x={LABEL_W + d * CELL_W + (CELL_W - 4) / 2} y={TOP - 10} fontSize={11} textAnchor="middle"
            fill="currentColor">
            {`dim ${d + 1}`}
          </text>
        ))}
        <text x={LABEL_W + DIMS * CELL_W + 8} y={TOP - 10} fontSize={11} fill="currentColor">state</text>
        {tokens.map((token, i) => {
          const y = gridTop + i * ROW_H;
          const note = rowNote(i);
          const colour = note === 'used' ? used : note === 'skipped' ? skipped : 'transparent';
          return (
            <g key={`${token.text}-${i}`} opacity={note === 'waiting' ? 0.35 : 1}>
              <text x={LABEL_W - 8} y={y + 15} fontSize={12} textAnchor="end" fill="currentColor"
                fontWeight={i === step - 1 ? 700 : 400}>
                {token.text}
              </text>
              {token.vector.map((v, d) => cell(
                LABEL_W + d * CELL_W, y, v, `${i}-${d}`,
                sequentialColor(v / maxValue, dark), dark ? '#ffffff' : '#111111',
              ))}
              <rect x={LABEL_W + DIMS * CELL_W + 8} y={y + 3} width={12} height={12} rx={2}
                fill={colour} stroke="currentColor" strokeOpacity={0.25} />
              <text x={LABEL_W + DIMS * CELL_W + 26} y={y + 14} fontSize={11} fill="currentColor">{note}</text>
            </g>
          );
        })}
        <text x={LABEL_W - 8} y={poolY + 15} fontSize={12} textAnchor="end" fontWeight={700} fill="currentColor">
          {kind === 'cls' ? 'CLS' : kind}
        </text>
        {running.map((v, d) => cell(
          LABEL_W + d * CELL_W, poolY, v, `p-${d}`, pooledColour, '#ffffff', true,
        ))}
        <text x={LABEL_W + DIMS * CELL_W + 8} y={poolY + 15} fontSize={11} fill="currentColor">
          {`after ${step} of ${tokens.length}, ${counted} counted`}
        </text>
        <text x={0} y={textY} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${first.label}: ${vec(finalA)}`}
        </text>
        <text x={0} y={textY + 20} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`${other.label}: ${vec(finalB)}`}
        </text>
        <text x={0} y={textY + 46} fontSize={13} fontFamily="monospace" fill="currentColor" fontWeight={700}>
          {`cosine ${fmt(cos)}   dot ${fmt(dotAB)}   L2 ${fmt(dist)}`}
        </text>
        <text x={0} y={textY + 68} fontSize={11} fill="currentColor">
          {padCount > 0 && !maskPadding
            ? 'Padding is counted: mean shrinks towards zero, so dot product and L2 change while cosine stays.'
            : 'Cosine ignores the length of the pooled vector. Dot product and L2 do not.'}
        </text>
      </svg>
    </VizPanel>
  );
}
