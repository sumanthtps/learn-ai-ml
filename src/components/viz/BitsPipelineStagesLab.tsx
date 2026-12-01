import {useMemo, useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {
  ageSlice,
  daysSlice,
  FULL_ROWS,
  fmtEdge,
  MODEL_RESULTS,
  runPipeline,
  STAGES,
} from './bitsPipelineMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 32;
const TOP = 12;
const PX = 292;
const PW = 340;
const PY = 120;
const PH = 150;

const NOTES: Record<number, string[]> = {
  0: ['Read the CSV and count rows, columns and gaps.', 'The table is not changed.'],
  1: ['One-hot: one 0/1 column per comorbidity.', 'Binary: Gender and Remdesivir become 0/1.', 'Label: severity becomes 0, 1, 2 in clinical order.'],
  2: ['Min-max scaling: (age - min) / (max - min).', 'One new column. The counts per age do not change.'],
  7: ['Four PNG files are written to the output folder.', 'The table is not changed.'],
};

function wrap(text: string, width: number): string[] {
  const words = text.split(' ');
  const lines: string[] = [];
  let line = '';
  words.forEach((w) => {
    if ((line + ' ' + w).trim().length > width) {
      lines.push(line);
      line = w;
    } else {
      line = (line + ' ' + w).trim();
    }
  });
  if (line) lines.push(line);
  return lines;
}

export default function BitsPipelineStagesLab() {
  const dark = useDarkViz();
  const [rows, setRows] = useState(FULL_ROWS);
  const [bins, setBins] = useState(5);
  const [alpha, setAlpha] = useState(0.05);
  const ticker = useTicker(STAGES.length - 1, 1100);
  const stage = ticker.t;

  const res = useMemo(() => runPipeline(rows, bins, alpha), [rows, bins, alpha]);
  const ages = useMemo(() => ageSlice(rows), [rows]);
  const days = useMemo(() => daysSlice(rows), [rows]);

  const c0 = seriesColor(0, dark);
  const c1 = seriesColor(1, dark);
  const c2 = seriesColor(2, dark);
  const height = TOP + STAGES.length * ROW + 30;

  const reset = () => ticker.reset();

  const detail = () => {
    if (stage === 3) {
      const all = [...res.width.counts, ...res.depth.counts];
      const mx = Math.max(...all, 1);
      const bw = Math.min(22, (PW - 20) / (bins * 2 + 1));
      return (
        <g>
          {res.width.counts.map((c, i) => {
            const h = (c / mx) * (PH - 20);
            const x = PX + 10 + i * (bw * 2 + 4);
            const hd = (res.depth.counts[i] ?? 0) / mx * (PH - 20);
            return (
              <g key={i}>
                <rect x={x} y={PY + PH - h} width={bw} height={h} fill={c0} />
                <rect x={x + bw} y={PY + PH - hd} width={bw} height={hd} fill={c1} />
                <text x={x} y={PY + PH + 12} fontSize={9} fill="currentColor">{`${c}`}</text>
                <text x={x + bw} y={PY + PH + 24} fontSize={9} fill="currentColor">{`${res.depth.counts[i] ?? ''}`}</text>
              </g>
            );
          })}
          <text x={PX + 10} y={PY - 6} fontSize={10} fill="currentColor">
            {`edges ${res.width.edges.map(fmtEdge).join(', ')}`}
          </text>
        </g>
      );
    }
    if (stage === 4) {
      const {table, expected} = res.chi;
      const mx = Math.max(...table.flat(), ...expected.flat(), 1);
      const labels = ['F Mild', 'F Mod', 'F Sev', 'M Mild', 'M Mod', 'M Sev'];
      const bw = 20;
      return (
        <g>
          {table.flat().map((o, i) => {
            const e = expected.flat()[i];
            const x = PX + 10 + i * 54;
            const ho = (o / mx) * (PH - 20);
            const he = (e / mx) * (PH - 20);
            return (
              <g key={i}>
                <rect x={x} y={PY + PH - ho} width={bw} height={ho} fill={c0} />
                <rect x={x + bw} y={PY + PH - he} width={bw} height={he} fill={c1} />
                <text x={x} y={PY + PH + 12} fontSize={9} fill="currentColor">{labels[i]}</text>
                <text x={x} y={PY + PH + 24} fontSize={9} fill="currentColor">{`${o} / ${e.toFixed(1)}`}</text>
              </g>
            );
          })}
          <text x={PX + 10} y={PY - 6} fontSize={10} fill="currentColor">
            {`need chi-square above ${res.chi.critical.toFixed(3)} to reject at ${alpha}`}
          </text>
        </g>
      );
    }
    if (stage === 5 || stage === 6) {
      const step = Math.max(1, Math.floor(rows / 300));
      const pts: [number, number][] = [];
      for (let i = 0; i < rows; i += step) pts.push([ages[i], days[i]]);
      return (
        <g>
          <rect x={PX + 10} y={PY - 10} width={PW - 20} height={PH + 10} fill="none" stroke="currentColor" opacity={0.25} />
          {pts.map(([a, d], i) => (
            <circle key={i} cx={PX + 10 + (a / 95) * (PW - 20)} cy={PY + PH - (d / 45) * (PH + 6)} r={1.8} fill={c2} opacity={0.6} />
          ))}
          <text x={PX + 14} y={PY + 4} fontSize={9} fill="currentColor">DaysOfStay up, Age right</text>
        </g>
      );
    }
    if (stage === 8) {
      const list = MODEL_RESULTS.forestImportance;
      return (
        <g>
          {list.map(([name, v], i) => (
            <g key={name}>
              <text x={PX + 10} y={PY + 6 + i * 22} fontSize={10} fill="currentColor">{name}</text>
              <rect x={PX + 110} y={PY - 4 + i * 22} width={v * 600} height={12} fill={c0} />
              <text x={PX + 114 + v * 600} y={PY + 6 + i * 22} fontSize={10} fill="currentColor">{v.toFixed(4)}</text>
            </g>
          ))}
        </g>
      );
    }
    const lines = NOTES[stage] ?? [];
    return (
      <g>
        {lines.map((l, i) => (
          <text key={i} x={PX + 10} y={PY + 10 + i * 20} fontSize={11} fill="currentColor">{l}</text>
        ))}
      </g>
    );
  };

  const statLines = wrap(res.stats[stage], 46);

  return (
    <VizPanel
      title="The nine pipeline stages over the synthetic Covid data"
      hint="Press Play or Step to move through the stages in order. Each row shows the table shape the stage produces. The panel on the right shows its statistic. Change the rows, the bins or the significance level and watch the later stages react."
      legend={[
        {label: 'observed or equal-width', color: c0},
        {label: 'expected or equal-depth', color: c1},
        {label: 'scatter points', color: c2},
      ]}
      table={{
        columns: ['stage', 'table shape', 'statistic'],
        rows: STAGES.map((name, i) => [`${i + 1} ${name}`, res.shapes[i], res.stats[i]]),
      }}
      controls={
        <>
          <label className={s.control}>
            rows used: {rows}
            <input type="range" min={200} max={FULL_ROWS} step={1} value={rows} aria-label="Number of rows used"
              onChange={(e) => { setRows(Number(e.target.value)); reset(); }} />
          </label>
          <label className={s.control}>
            bins: {bins}
            <input type="range" min={2} max={8} step={1} value={bins} aria-label="Number of age bins"
              onChange={(e) => { setBins(Number(e.target.value)); }} />
          </label>
          <label className={s.control}>
            significance level
            <select className={s.select} value={String(alpha)} aria-label="Significance level alpha"
              onChange={(e) => setAlpha(Number(e.target.value))}>
              <option value="0.01">0.01</option>
              <option value="0.05">0.05</option>
              <option value="0.1">0.10</option>
            </select>
          </label>
          <label className={s.control}>
            stage
            <select className={s.select} value={stage} aria-label="Pipeline stage"
              onChange={(e) => ticker.setT(Number(e.target.value))}>
              {STAGES.map((name, i) => <option key={name} value={i}>{`${i + 1} ${name}`}</option>)}
            </select>
          </label>
          <PlayBar playing={ticker.playing} toggle={ticker.toggle} step={ticker.step} reset={ticker.reset} />
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Stage ${stage + 1}, ${STAGES[stage]}. Table shape ${res.shapes[stage]}. ${res.stats[stage]}.`}>
        {STAGES.map((name, i) => {
          const y = TOP + i * ROW;
          const done = i <= stage;
          return (
            <g key={name}>
              <rect x={0} y={y} width={282} height={ROW - 4} rx={4} fill={i === stage ? c0 : 'currentColor'}
                opacity={i === stage ? 0.3 : done ? 0.12 : 0.05} />
              <text x={8} y={y + 14} fontSize={12} fontFamily="monospace" fill="currentColor"
                fontWeight={i === stage ? 700 : 400}>{`${i + 1} ${name}`}</text>
              <text x={8} y={y + 25} fontSize={9} fill="currentColor" opacity={0.8}>{res.shapes[i]}</text>
            </g>
          );
        })}
        <text x={PX} y={TOP + 14} fontSize={13} fontWeight={700} fill="currentColor">{`${stage + 1} ${STAGES[stage]}`}</text>
        <text x={PX} y={TOP + 32} fontSize={11} fill="currentColor">{`table shape: ${res.shapes[stage]}`}</text>
        {statLines.map((l, i) => (
          <text key={i} x={PX} y={TOP + 52 + i * 14} fontSize={11} fill="currentColor">{l}</text>
        ))}
        {detail()}
        <text x={0} y={height - 8} fontSize={11} fontFamily="monospace" fill="currentColor" opacity={0.85}>
          {`rows ${rows}  bins ${bins}  alpha ${alpha}  stage ${stage + 1} of ${STAGES.length}`}
        </text>
      </svg>
    </VizPanel>
  );
}
