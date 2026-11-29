import {useEffect, useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {
  NO_FAULTS,
  QUALITY_CHECKS,
  QualityFaults,
  runQuality,
} from './bitsQualityMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 34;
const TOP = 34;
const NAME_X = 0;
const BADGE_X = 130;
const DETAIL_X = 210;

const TOGGLES: {key: keyof QualityFaults; label: string; aria: string}[] = [
  {key: 'ageText', label: 'age arrives as text', aria: 'Inject a schema change: age arrives as text'},
  {key: 'nulls', label: 'null customer ids', aria: 'Inject null customer ids in two rows'},
  {key: 'negAge', label: 'negative age', aria: 'Inject a negative age in one row'},
  {key: 'dupKey', label: 'repeated order id', aria: 'Inject a repeated order id'},
  {key: 'drift', label: 'age drift', aria: 'Inject an age distribution drift'},
  {key: 'failFast', label: 'fail fast', aria: 'Stop at the first failing check'},
];

export default function BitsDataQualityLab() {
  const dark = useDarkViz();
  const [f, setF] = useState<QualityFaults>(NO_FAULTS);
  const report = runQuality(f);
  const tick = useTicker(QUALITY_CHECKS.length, 600);
  const {setT} = tick;
  useEffect(() => {
    setT(QUALITY_CHECKS.length);
  }, []);

  const update = (patch: Partial<QualityFaults>) => {
    setF((prev) => ({...prev, ...patch}));
    setT(QUALITY_CHECKS.length);
  };

  const good = seriesColor(2, dark);
  const bad = seriesColor(1, dark);
  const idle = seriesColor(0, dark);
  const height = TOP + QUALITY_CHECKS.length * ROW + 48;
  const shown = tick.t;

  const slider = (label: string, value: number, min: number, max: number, step: number, set: (v: number) => void, aria: string) => (
    <label className={s.control}>
      {label}: {value}
      <input type="range" min={min} max={max} step={step} value={value} aria-label={aria}
        onChange={(e) => set(Number(e.target.value))} />
    </label>
  );

  return (
    <VizPanel
      title="Eight data checks on a ten-row table"
      hint="Inject faults, then press Play to watch the checks run one at a time. Fail fast stops at the first failure; otherwise every check runs."
      legend={[
        {label: 'pass', color: good},
        {label: 'FAIL', color: bad},
        {label: 'not run', color: idle},
      ]}
      table={{
        columns: ['check', 'result', 'evidence'],
        rows: QUALITY_CHECKS.map((c, i) => [c, report.states[i], report.details[i]]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          {slider('arrival delay (min)', f.delay, 0, 180, 15, (v) => update({delay: v}), 'Arrival delay in minutes')}
          {slider('source sends fewer rows', f.srcMissing, 0, 5, 1, (v) => update({srcMissing: v}), 'Rows the source does not send')}
          {slider('load drops rows', f.loadLoss, 0, 5, 1, (v) => update({loadLoss: v}), 'Rows lost while loading')}
          {TOGGLES.map((t) => (
            <label key={t.key} className={s.control}>
              <input type="checkbox" checked={Boolean(f[t.key])} aria-label={t.aria}
                onChange={(e) => update({[t.key]: e.target.checked} as Partial<QualityFaults>)} />
              {t.label}
            </label>
          ))}
          <span className={s.value} aria-live="polite">
            verdict {report.verdict} · {report.rows} of {report.source} source rows loaded · mean age {report.meanAge.toFixed(1)} · quarantined {report.quarantined} · clean {report.clean}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Verdict ${report.verdict}: ${QUALITY_CHECKS.map((c, i) => `${c} ${report.states[i]}`).join(', ')}`}>
        <text x={NAME_X} y={18} fontSize={12} fontWeight={700} fill="currentColor">check</text>
        <text x={BADGE_X} y={18} fontSize={12} fontWeight={700} fill="currentColor">result</text>
        <text x={DETAIL_X} y={18} fontSize={12} fontWeight={700} fill="currentColor">evidence</text>
        {QUALITY_CHECKS.map((c, i) => {
          const y = TOP + i * ROW;
          const visible = i < shown;
          const st = report.states[i];
          const color = !visible || st === 'skipped' ? idle : st === 'pass' ? good : bad;
          const label = !visible ? '...' : st === 'skipped' ? 'not run' : st;
          return (
            <g key={c}>
              <text x={NAME_X} y={y + 18} fontSize={13} fontFamily="monospace" fill="currentColor">{c}</text>
              <rect x={BADGE_X} y={y + 3} width={70} height={22} rx={4} fill={color} opacity={visible ? 0.9 : 0.25} />
              <text x={BADGE_X + 35} y={y + 18} fontSize={12} fontFamily="monospace" textAnchor="middle"
                fill={dark ? '#111' : '#fff'} fontWeight={700}>{label}</text>
              <text x={DETAIL_X} y={y + 18} fontSize={12} fontFamily="monospace" fill="currentColor"
                opacity={visible ? 1 : 0.3}>{visible ? report.details[i] : ''}</text>
            </g>
          );
        })}
        <text x={0} y={height - 16} fontSize={13} fontFamily="monospace" fontWeight={700} fill="currentColor">
          {`verdict ${shown >= QUALITY_CHECKS.length ? report.verdict : '...'}   quarantined ${report.quarantined}   clean rows ${report.clean}`}
        </text>
      </svg>
    </VizPanel>
  );
}
