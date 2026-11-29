import {PlayBar, useTicker} from './MlsoAnim';
import {mergeTrace, SORT_INPUT} from './mlsoMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 270;
const BOX = 44;

function Row({values, x0, y, color, dim = false}: {values: (number | null)[]; x0: number; y: number; color: string; dim?: boolean}) {
  return (
    <g opacity={dim ? 0.35 : 1}>
      {values.map((v, i) => (
        <g key={i}>
          <rect x={x0 + i * (BOX + 4)} y={y} width={BOX} height={30} rx={4} fill={v === null ? 'none' : color} stroke={color} />
          {v !== null && (
            <text x={x0 + i * (BOX + 4) + BOX / 2} y={y + 20} textAnchor="middle" fill="#fff" fontSize={14}>
              {v}
            </text>
          )}
        </g>
      ))}
    </g>
  );
}

export default function MlsoMergeSortLab() {
  const dark = useDarkViz();
  const left = SORT_INPUT.slice(0, 4);
  const right = SORT_INPUT.slice(4);
  const sl = [...left].sort((a, b) => a - b);
  const sr = [...right].sort((a, b) => a - b);
  const merged = mergeTrace(sl, sr);
  const tick = useTicker(2 + merged.length, 800);
  const t = tick.t;
  const out = t > 2 ? merged.slice(0, t - 2) : [];
  const outRow: (number | null)[] = Array.from({length: 8}, (_, i) => (i < out.length ? out[i] : null));
  const steps = t === 0 ? 0 : t === 1 ? 0 : 8 + Math.max(0, t - 2);
  const phase = t === 0 ? 'unsorted input' : t === 1 ? 'split into two halves of 4' : t === 2 ? 'both halves sorted at the same time' : t < 10 ? 'merging one output per step on one processor' : 'merged';
  const colA = seriesColor(0, dark);
  const colB = seriesColor(2, dark);
  const colM = seriesColor(1, dark);
  const x0 = 80;

  return (
    <VizPanel
      title="Parallel merge sort on two processors"
      hint="Play it: the two halves sort together (8 steps each at once), then the merge runs alone, one output per step. Total 16 steps against 24 serially."
      legend={[
        {label: 'processor 1', color: colA},
        {label: 'processor 2', color: colB},
        {label: 'merge (one processor)', color: colM},
      ]}
      table={{
        columns: ['stage', 'steps (k log2 k model)'],
        rows: [['serial sort of 8', 24], ['sort each half of 4, in parallel', 8], ['merge 8 outputs', 8], ['parallel total', 16], ['speedup', (24 / 16).toFixed(2)]],
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <span className={s.value} aria-live="polite">
            {phase} · steps so far {steps} of 16 · speedup at the end {(24 / 16).toFixed(2)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Merge sort phase: ${phase}`}>
        <text className={s.tick} x={8} y={44}>input</text>
        <Row values={SORT_INPUT} x0={x0} y={28} color={seriesColor(3, dark)} />
        {t >= 1 && (
          <>
            <text className={s.tick} x={8} y={104}>P1 / P2</text>
            <Row values={t >= 2 ? sl : left} x0={x0} y={88} color={colA} />
            <Row values={t >= 2 ? sr : right} x0={x0 + 4 * (BOX + 4) + 20} y={88} color={colB} />
          </>
        )}
        {t >= 3 && (
          <>
            <text className={s.tick} x={8} y={184}>merged</text>
            <Row values={outRow} x0={x0} y={168} color={colM} />
          </>
        )}
        {t >= 3 && t < 10 && (
          <text className={s.tick} x={x0} y={230}>
            compare the fronts of the two sorted halves, output the smaller
          </text>
        )}
      </svg>
    </VizPanel>
  );
}
