import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {
  bm25Example,
  curve,
  DEFAULTS,
  DOCS,
  fuse,
  lengthNorm,
  tfPart,
} from './bitsHybridFusionMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 660;
const H = 330;
const MAX_F = 20;
const PHASES = ['1 the dense list adds its terms', '2 the sparse list adds its terms', '3 totals decide the places'];

export default function BitsHybridFusionLab() {
  const dark = useDarkViz();
  const [k1, setK1] = useState(DEFAULTS.k1);
  const [b, setB] = useState(DEFAULTS.b);
  const [ratio, setRatio] = useState(DEFAULTS.ratio);
  const [freq, setFreq] = useState(DEFAULTS.freq);
  const [rrfK, setRrfK] = useState(DEFAULTS.rrfK);
  const [useDense, setUseDense] = useState(true);
  const [useSparse, setUseSparse] = useState(true);
  const tick = useTicker(PHASES.length - 1, 1000);
  const t = tick.t;

  const own = curve(k1, b, ratio, MAX_F);
  const avg = curve(k1, b, 1, MAX_F);
  const here = tfPart(freq, k1, b, ratio);
  const rows = fuse(rrfK, useDense, useSparse);
  const best = [...rows].sort((a, c) => a.place - c.place)[0];

  const px = 40;
  const py = 40;
  const pw = 250;
  const ph = 200;
  const yMax = Math.max(3.2, k1 + 1.1);
  const sx = (f: number) => px + (f / MAX_F) * pw;
  const sy = (v: number) => py + ph - (v / yMax) * ph;
  const path = (vals: number[]) => vals.map((v, f) => `${f === 0 ? 'M' : 'L'}${sx(f).toFixed(1)} ${sy(v).toFixed(1)}`).join(' ');

  const bx = 350;
  const bw = 290;
  const rowH = 30;
  const rMax = Math.max(...rows.map((r) => r.total), 1e-9);
  const barScale = (bw - 90) / rMax;

  const status = `tf part ${here.toFixed(3)} at f ${freq}, limit ${(k1 + 1).toFixed(2)}, length factor ${lengthNorm(b, ratio).toFixed(3)}; deck BM25 example ${bm25Example(k1, b).toFixed(3)}; fused first place ${best.id} with ${best.total.toFixed(6)} at k ${rrfK}`;

  return (
    <VizPanel
      title="BM25 saturation and reciprocal rank fusion"
      hint="Defaults (k1 1.5, b 0.75, length ratio 0.24, f 2, k 60) reproduce the chapter: the tf part of machine is 1.890, the BM25 score of the worked example is 4.160 (4.159 from rounded parts), and doc A wins the fusion with 0.032522 ahead of B with 0.032266."
      legend={[
        {label: 'tf part, this document length', color: seriesColor(0, dark)},
        {label: 'tf part, average length document', color: seriesColor(3, dark)},
        {label: 'dense list term', color: seriesColor(0, dark)},
        {label: 'sparse list term', color: seriesColor(1, dark)},
      ]}
      table={{
        columns: ['doc', 'dense rank', 'sparse rank', 'dense term', 'sparse term', 'total', 'place'],
        rows: rows.map((r, i) => [r.id, DOCS[i].dense ?? '-', DOCS[i].sparse ?? '-', r.dense.toFixed(6), r.sparse.toFixed(6), r.total.toFixed(6), r.place]),
      }}
      controls={
        <>
          <label className={s.control}>
            k1
            <input type="range" min={0.2} max={3} step={0.1} value={k1} aria-label="BM25 k1, term frequency saturation" onChange={(e) => setK1(Number(e.target.value))} />
            <span className={s.value}>{k1.toFixed(1)}</span>
          </label>
          <label className={s.control}>
            b
            <input type="range" min={0} max={1} step={0.05} value={b} aria-label="BM25 b, length normalisation" onChange={(e) => setB(Number(e.target.value))} />
            <span className={s.value}>{b.toFixed(2)}</span>
          </label>
          <label className={s.control}>
            length / average
            <input type="range" min={0.1} max={4} step={0.02} value={ratio} aria-label="Document length divided by average document length" onChange={(e) => setRatio(Number(e.target.value))} />
            <span className={s.value}>{ratio.toFixed(2)}</span>
          </label>
          <label className={s.control}>
            f
            <input type="range" min={1} max={MAX_F} value={freq} aria-label="Occurrences of the term in the document" onChange={(e) => setFreq(Number(e.target.value))} />
            <span className={s.value}>{freq}</span>
          </label>
          <label className={s.control}>
            RRF k
            <input type="range" min={1} max={100} value={rrfK} aria-label="Reciprocal rank fusion constant k" onChange={(e) => setRrfK(Number(e.target.value))} />
            <span className={s.value}>{rrfK}</span>
          </label>
          <label className={s.control}>
            <input type="checkbox" checked={useDense} aria-label="Include the dense ranking" onChange={(e) => setUseDense(e.target.checked)} /> dense list
          </label>
          <label className={s.control}>
            <input type="checkbox" checked={useSparse} aria-label="Include the sparse ranking" onChange={(e) => setUseSparse(e.target.checked)} /> sparse list
          </label>
          <PlayBar playing={tick.playing} toggle={tick.toggle} step={tick.step} reset={tick.reset} />
          <span className={s.value} aria-live="polite">
            {status}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`BM25 saturation curve and fusion bars. ${status}`}>
        <text className={s.dataLabel} x={px} y={22}>
          BM25 tf part against occurrences f
        </text>
        <line className={s.axis} x1={px} y1={py + ph} x2={px + pw} y2={py + ph} />
        <line className={s.axis} x1={px} y1={py} x2={px} y2={py + ph} />
        <line x1={px} y1={sy(k1 + 1)} x2={px + pw} y2={sy(k1 + 1)} stroke="#868e96" strokeDasharray="5 4" />
        <text className={s.tick} x={px + pw - 4} y={sy(k1 + 1) - 4} textAnchor="end">
          {`limit k1 + 1 = ${(k1 + 1).toFixed(2)}`}
        </text>
        <path d={path(avg)} fill="none" stroke={seriesColor(3, dark)} strokeWidth={2} strokeDasharray="4 3" />
        <path d={path(own)} fill="none" stroke={seriesColor(0, dark)} strokeWidth={2.5} />
        <circle cx={sx(freq)} cy={sy(here)} r={5} fill={seriesColor(1, dark)} />
        <text className={s.tick} x={sx(freq) + 8} y={sy(here) + 16}>
          {here.toFixed(3)}
        </text>
        {[0, 5, 10, 15, 20].map((f) => (
          <text key={f} className={s.tick} x={sx(f)} y={py + ph + 16} textAnchor="middle">
            {f}
          </text>
        ))}
        <text className={s.tick} x={px + pw / 2} y={py + ph + 34} textAnchor="middle">
          occurrences f
        </text>
        <text className={s.tick} x={px} y={py + ph + 54}>
          {`length factor 1 - b + b x ratio = ${lengthNorm(b, ratio).toFixed(3)}`}
        </text>
        <text className={s.tick} x={px} y={py + ph + 72}>
          {`worked example score ${bm25Example(k1, b).toFixed(3)}`}
        </text>
        <text className={s.dataLabel} x={bx} y={22}>
          {PHASES[t]}
        </text>
        {rows.map((r, i) => {
          const y = 40 + i * (rowH + 8);
          const dW = t >= 0 ? r.dense * barScale : 0;
          const sW = t >= 1 ? r.sparse * barScale : 0;
          return (
            <g key={r.id}>
              <text className={s.tick} x={bx} y={y + 19}>
                {`${r.id}  d${DOCS[i].dense ?? '-'} s${DOCS[i].sparse ?? '-'}`}
              </text>
              <rect x={bx + 82} y={y} width={Math.max(0, dW)} height={rowH} fill={seriesColor(0, dark)} />
              <rect x={bx + 82 + dW} y={y} width={Math.max(0, sW)} height={rowH} fill={seriesColor(1, dark)} />
              <text className={s.tick} x={bx + 86 + dW + sW} y={y + 19}>
                {t >= 2 ? `${r.total.toFixed(6)}  place ${r.place}` : (r.dense + (t >= 1 ? r.sparse : 0)).toFixed(6)}
              </text>
            </g>
          );
        })}
        <text className={s.tick} x={bx} y={H - 28}>
          d = dense rank, s = sparse rank, - = not in that list
        </text>
        <text className={s.tick} x={bx} y={H - 10}>
          {`each term is 1 / (${rrfK} + rank)`}
        </text>
      </svg>
    </VizPanel>
  );
}
