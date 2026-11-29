import {useState} from 'react';

import {DIVERGING, seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';
import {layoutRows, onePerRow, packed} from './bitsPackingMath';

const W = 640;
const LEFT = 92;
const BAR = W - LEFT - 16;
const ROW_H = 22;

export default function BitsPackingLab() {
  const dark = useDarkViz();
  const [windowLen, setWindowLen] = useState(1000);
  const [lens, setLens] = useState([100, 250, 750, 0]);
  const docs = lens.filter((v) => v > 0);
  const plain = onePerRow(docs, windowLen);
  const pack = packed(docs, windowLen);
  const pad = DIVERGING[dark ? 'dark' : 'light'].mid;
  const eosColor = dark ? '#f1f3f5' : '#212529';
  const docIndex = lens.map((v, i) => (v > 0 ? i : -1)).filter((i) => i >= 0);

  const plainY = 40;
  const packY = plainY + plain.rows.length * ROW_H + 46;
  const height = packY + pack.rows.length * ROW_H + 16;
  const x = (t: number) => LEFT + (t / windowLen) * BAR;

  const setLen = (i: number, v: number) => setLens((old) => old.map((o, j) => (j === i ? v : o)));

  const drawRows = (rows: typeof plain.rows, y0: number, prefix: string) =>
    layoutRows(rows, windowLen).map((row, r) => (
      <g key={`${prefix}-${r}`}>
        <text className={s.tick} x={LEFT - 8} y={y0 + r * ROW_H + 13} textAnchor="end">
          row {r + 1}
        </text>
        {row.map((seg) => (
          <rect
            key={`${seg.kind}-${seg.start}`}
            x={x(seg.start)}
            y={y0 + r * ROW_H}
            width={Math.max(x(seg.start + seg.len) - x(seg.start), seg.kind === 'eos' ? 2 : 1)}
            height={ROW_H - 5}
            fill={seg.kind === 'pad' ? pad : seg.kind === 'eos' ? eosColor : seriesColor(docIndex[seg.doc], dark)}
            opacity={seg.kind === 'pad' ? 0.35 : 1}
          />
        ))}
      </g>
    ));

  return (
    <VizPanel
      title="How much of each context window is padding"
      hint="Each bar is one context window. Coloured blocks are document tokens, thin dark marks are end-of-document tokens, grey is padding. Packing moves all the padding to the end of the stream."
      legend={[
        ...docIndex.map((i) => ({label: `document ${i + 1}`, color: seriesColor(i, dark)})),
        {label: 'end-of-document token', color: eosColor},
        {label: 'padding', color: pad},
      ]}
      table={{
        columns: ['layout', 'rows', 'slots', 'padding', 'wasted', 'tokens cut off'],
        rows: [
          ['one document per row', plain.rows.length, plain.slots, plain.padding, `${(plain.wasted * 100).toFixed(1)}%`, plain.cut],
          ['packed with EOS', pack.rows.length, pack.slots, pack.padding, `${(pack.wasted * 100).toFixed(1)}%`, 0],
        ],
      }}
      controls={
        <>
          <label className={s.control}>
            context window: {windowLen}
            <input type="range" min={256} max={2048} step={8} value={windowLen} aria-label="Context window length in tokens"
              onChange={(e) => setWindowLen(Number(e.target.value))} />
          </label>
          {lens.map((v, i) => (
            <label className={s.control} key={i}>
              document {i + 1}: {v === 0 ? 'off' : `${v} tokens`}
              <input type="range" min={0} max={1500} step={10} value={v} aria-label={`Length of document ${i + 1} in tokens, 0 removes it`}
                onChange={(e) => setLen(i, Number(e.target.value))} />
            </label>
          ))}
          <span className={s.value} aria-live="polite">
            padding {plain.padding} unpacked, {pack.padding} packed
          </span>
        </>
      }>
      <svg
        className={s.svg}
        viewBox={`0 0 ${W} ${height}`}
        role="img"
        aria-label={`${docs.length} documents in windows of ${windowLen} tokens: ${plain.padding} padding slots with one document per row, ${pack.padding} when packed`}>
        <text className={s.axisLabel} x={LEFT} y={plainY - 12}>
          one document per row: {plain.rows.length} rows, {plain.padding} padding ({(plain.wasted * 100).toFixed(1)}%)
          {plain.cut > 0 ? `, ${plain.cut} tokens cut off` : ''}
        </text>
        {drawRows(plain.rows, plainY, 'plain')}
        <text className={s.axisLabel} x={LEFT} y={packY - 12}>
          packed with EOS: {pack.rows.length} rows, {pack.padding} padding ({(pack.wasted * 100).toFixed(1)}%)
        </text>
        {drawRows(pack.rows, packY, 'pack')}
      </svg>
    </VizPanel>
  );
}
