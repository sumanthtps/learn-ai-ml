import {useState} from 'react';

import {
  BITS_Q,
  BITS_SRC,
  BITS_TGT,
  type MaskKind,
  buildMask,
  maskedSoftmax,
  scores,
  visiblePairs,
} from './bitsMaskMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const KINDS: {value: MaskKind; label: string}[] = [
  {value: 'bidirectional', label: 'bidirectional (encoder self-attention)'},
  {value: 'causal', label: 'causal (decoder self-attention)'},
  {value: 'cross', label: 'cross (decoder looks at encoder)'},
  {value: 'triu', label: 'causal written with triu (a bug)'},
];
const CELL = 56;
const LEFT = 90;
const TOP = 46;
const SCORES = scores(BITS_Q, BITS_Q);

export default function BitsAttentionMaskLab() {
  const dark = useDarkViz();
  const [kind, setKind] = useState<MaskKind>('causal');
  const [query, setQuery] = useState(1);

  const rows = kind === 'cross' ? BITS_TGT : BITS_SRC;
  const cols = BITS_SRC;
  const mask = buildMask(kind, cols.length, BITS_TGT.length);
  const q = Math.min(query, rows.length - 1);
  const total = visiblePairs(mask);
  const weights = kind === 'cross' ? null : maskedSoftmax(SCORES[q], mask[q]);
  const seen = cols.filter((_, j) => mask[q][j]);
  const W = LEFT + cols.length * CELL + 230;
  const H = TOP + rows.length * CELL + 20;
  const on = seriesColor(0, dark);
  const sel = seriesColor(1, dark);
  const off = dark ? '#2b2f36' : '#f1f3f5';

  const tableRows = rows.map((r, i) => {
    const w = kind === 'cross' ? null : maskedSoftmax(SCORES[i], mask[i]);
    return [r, cols.filter((_, j) => mask[i][j]).join(', '), mask[i].filter(Boolean).length,
      w ? w.map((x) => x.toFixed(3)).join(', ') : 'no scores (visibility only)'];
  });

  return (
    <VizPanel
      title="Which positions can each token see?"
      hint="Pick a mask, then pick a query token. Filled cells are positions it may attend to. For self-attention the weights come from the four query vectors used in the code above, with keys equal to queries."
      legend={[
        {label: 'visible', color: on},
        {label: 'selected query row', color: sel},
      ]}
      table={{columns: ['query token', 'may see', 'count', 'softmax weights'], rows: tableRows}}
      controls={
        <>
          <label className={s.control}>
            mask
            <select className={s.select} value={kind} aria-label="Attention mask type"
              onChange={(e) => setKind(e.target.value as MaskKind)}>
              {KINDS.map((k) => (
                <option key={k.value} value={k.value}>{k.label}</option>
              ))}
            </select>
          </label>
          <span className={s.control} role="group" aria-label="Query token">
            query token
            <span style={{display: 'flex', gap: '0.3rem', flexWrap: 'wrap'}}>
              {rows.map((r, i) => (
                <button key={r} type="button" className={s.button} aria-pressed={i === q}
                  aria-label={`Query token ${r}`} onClick={() => setQuery(i)}
                  style={i === q ? {outline: `2px solid ${sel}`} : undefined}>
                  {r}
                </button>
              ))}
            </span>
          </span>
          <span className={s.value} aria-live="polite">
            visible pairs: {total} of {rows.length * cols.length} · “{rows[q]}” sees [{seen.join(', ')}]
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`${kind} mask with ${total} visible pairs of ${rows.length * cols.length}. Query ${rows[q]} sees ${seen.join(', ')}.`}>
        {cols.map((c, j) => (
          <text key={c} className={s.dataLabel} x={LEFT + j * CELL + CELL / 2} y={TOP - 12} textAnchor="middle">{c}</text>
        ))}
        {rows.map((r, i) => (
          <g key={r} onClick={() => setQuery(i)} style={{cursor: 'pointer'}}>
            <text className={s.dataLabel} x={LEFT - 12} y={TOP + i * CELL + CELL / 2 + 5} textAnchor="end"
              fill={i === q ? sel : undefined}>{r}</text>
            {cols.map((c, j) => (
              <g key={c}>
                <rect x={LEFT + j * CELL + 2} y={TOP + i * CELL + 2} width={CELL - 4} height={CELL - 4} rx={4}
                  fill={mask[i][j] ? on : off} opacity={i === q || !mask[i][j] ? 1 : 0.55}
                  stroke={i === q ? sel : 'none'} strokeWidth={3} />
                <text className={s.dataLabel} x={LEFT + j * CELL + CELL / 2} y={TOP + i * CELL + CELL / 2 + 5}
                  textAnchor="middle" fill={mask[i][j] ? '#ffffff' : undefined}>
                  {i === q && weights ? weights[j].toFixed(3) : mask[i][j] ? '1' : '0'}
                </text>
              </g>
            ))}
          </g>
        ))}
        <text className={s.axisLabel} x={LEFT + cols.length * CELL + 20} y={TOP + 16}>
          {total} of {rows.length * cols.length} visible
        </text>
        <text className={s.axisLabel} x={LEFT + cols.length * CELL + 20} y={TOP + 40}>
          row “{rows[q]}”: {mask[q].filter(Boolean).length} visible
        </text>
        <text className={s.axisLabel} x={LEFT + cols.length * CELL + 20} y={TOP + 64}>
          {weights ? 'selected row shows softmax weights' : 'cross: no scores, 1 = visible'}
        </text>
        {kind === 'triu' && (
          <text className={s.axisLabel} x={LEFT + cols.length * CELL + 20} y={TOP + 88} fill={sel}>
            same count as causal, wrong cells
          </text>
        )}
      </svg>
    </VizPanel>
  );
}
