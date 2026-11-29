import {useState} from 'react';

import {POS_E, POS_TOKENS, buildInput} from './bitsPositionMath';
import {DIVERGING} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 44;
const TOP = 54;
const CELL = 40;
const GRID_X = 118;
const BLOCK_GAP = 14;
const MAX_ABS = 2.5;

const fmt = (v: number) => v.toFixed(4);

export default function BitsEmbeddingLookupLab() {
  const dark = useDarkViz();
  const [ids, setIds] = useState<number[]>([2, 3, 5, 2]);
  const [withPosition, setWithPosition] = useState(true);

  const {tokenRows, positionRows, inputRows} = buildInput(ids, withPosition);
  const d = POS_E[0].length;
  const pal = dark ? DIVERGING.dark : DIVERGING.light;
  const sameToken = ids[0] === ids[ids.length - 1];
  const identical = inputRows[0].every((v, j) => v === inputRows[ids.length - 1][j]);
  const height = TOP + ids.length * ROW + 50;
  const blockW = d * CELL;
  const x2 = GRID_X + blockW + BLOCK_GAP;
  const x3 = x2 + blockW + BLOCK_GAP;

  const setSlot = (slot: number, id: number) => setIds(ids.map((v, i) => (i === slot ? id : v)));

  const cells = (rows: number[][], x0: number, keyPrefix: string) =>
    rows.map((row, i) =>
      row.map((v, j) => {
        const t = Math.min(1, Math.abs(v) / MAX_ABS);
        return (
          <g key={`${keyPrefix}-${i}-${j}`}>
            <rect x={x0 + j * CELL} y={TOP + i * ROW} width={CELL - 4} height={ROW - 6} rx={3}
              fill={v >= 0 ? pal.positive : pal.negative} opacity={0.12 + 0.55 * t} />
            <text x={x0 + j * CELL + (CELL - 4) / 2} y={TOP + i * ROW + (ROW - 6) / 2 + 4} fontSize={10}
              fontFamily="monospace" textAnchor="middle" fill="currentColor">{v.toFixed(2)}</text>
          </g>
        );
      }),
    );

  return (
    <VizPanel
      title="Rows of the embedding table, with and without position"
      hint="Each slot picks one row of the table by its token ID. Switching position on adds the sinusoidal vector for that slot, so the same token no longer gives the same input row."
      legend={[
        {label: 'positive value', color: pal.positive},
        {label: 'negative value', color: pal.negative},
      ]}
      table={{
        columns: ['slot', 'token', 'ID', 'token row E[id]', 'position row p', 'input x = E[id] + p'],
        rows: ids.map((id, i) => [
          String(i),
          POS_TOKENS[id],
          String(id),
          `[${tokenRows[i].map(fmt).join(', ')}]`,
          `[${positionRows[i].map(fmt).join(', ')}]`,
          `[${inputRows[i].map(fmt).join(', ')}]`,
        ]),
      }}
      controls={
        <>
          {ids.map((id, slot) => (
            <label className={s.control} key={slot}>
              slot {slot}
              <select className={s.select} value={id} aria-label={`Token in slot ${slot}`}
                onChange={(e) => setSlot(slot, Number(e.target.value))}>
                {POS_TOKENS.map((t, k) => (
                  <option key={t} value={k}>{`${k} ${t}`}</option>
                ))}
              </select>
            </label>
          ))}
          <label className={s.control}>
            position
            <select className={s.select} value={withPosition ? 'on' : 'off'} aria-label="Add sinusoidal position vectors"
              onChange={(e) => setWithPosition(e.target.value === 'on')}>
              <option value="on">sinusoidal, added</option>
              <option value="off">none</option>
            </select>
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Input rows for ${ids.map((id) => POS_TOKENS[id]).join(' ')}, position ${withPosition ? 'added' : 'not added'}. First and last slot are ${identical ? 'identical' : 'different'}.`}>
        <text x={0} y={20} fontSize={12} fontWeight={700} fill="currentColor">slot token</text>
        <text x={GRID_X} y={20} fontSize={12} fontWeight={700} fill="currentColor">row E[id]</text>
        <text x={x2} y={20} fontSize={12} fontWeight={700} fill="currentColor">+ position p</text>
        <text x={x3} y={20} fontSize={12} fontWeight={700} fill="currentColor">= input x</text>
        {ids.map((id, i) => (
          <text key={`l-${i}`} x={0} y={TOP + i * ROW + 22} fontSize={13} fontFamily="monospace" fill="currentColor">
            {`${i} ${POS_TOKENS[id]} (${id})`}
          </text>
        ))}
        {cells(tokenRows, GRID_X, 'e')}
        {cells(positionRows, x2, 'p')}
        {cells(inputRows, x3, 'x')}
        <text x={0} y={height - 14} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.85}>
          {sameToken
            ? `slot 0 and slot ${ids.length - 1} are both ${POS_TOKENS[ids[0]]}: input rows ${identical ? 'identical' : 'different'}`
            : `slot 0 is ${POS_TOKENS[ids[0]]}, slot ${ids.length - 1} is ${POS_TOKENS[ids[ids.length - 1]]}`}
        </text>
      </svg>
    </VizPanel>
  );
}
