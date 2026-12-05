import {useMemo, useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {
  BIG_POINTS,
  BIG_QUERIES,
  SLIDE_CENTROIDS,
  SLIDE_POINTS,
  assign,
  ivfSearch,
  kmeans,
  recallAt,
  type Pt,
} from './bitsIvfProbeMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 360;
const PX = 34;
const OX = 10;
const OY = 345;
const STEPS = ['0 query arrives', '1 compare with every centroid', '2 pick the nprobe nearest cells', '3 scan only those lists', '4 return the top k'];

type Mode = 'slide' | 'big';

export default function BitsIvfProbeLab() {
  const dark = useDarkViz();
  const [mode, setMode] = useState<Mode>('slide');
  const [nlist, setNlist] = useState(6);
  const [nprobe, setNprobe] = useState(1);
  const [k, setK] = useState(3);
  const [qx, setQx] = useState(5);
  const [qy, setQy] = useState(5);
  const tick = useTicker(STEPS.length - 1, 1000);
  const t = tick.t;

  const model = useMemo(() => {
    if (mode === 'slide') {
      return {points: SLIDE_POINTS, cents: SLIDE_CENTROIDS, labels: assign(SLIDE_POINTS, SLIDE_CENTROIDS)};
    }
    const km = kmeans(BIG_POINTS, nlist);
    return {points: BIG_POINTS, cents: km.cents, labels: km.labels};
  }, [mode, nlist]);

  const kk = mode === 'slide' ? 1 : k;
  const np = Math.min(nprobe, model.cents.length);
  const q: Pt = [qx, qy];
  const res = ivfSearch(model.points, model.cents, model.labels, q, np, kk);
  const missed = res.truth.filter((i) => !res.found.includes(i));
  const hit = res.truth.length - missed.length;

  const table = useMemo(() => {
    const queries = mode === 'slide' ? [[5, 5] as Pt] : BIG_QUERIES;
    return Array.from({length: model.cents.length}, (_, i) => i + 1).map((p) => {
      const r = recallAt(model.points, model.cents, model.labels, queries, p, kk);
      return [p, r.recall.toFixed(3), r.scanned.toFixed(1), `${((r.scanned / model.points.length) * 100).toFixed(0)}%`];
    });
  }, [mode, model, kk]);
  const cur = table[np - 1];

  const px = (v: number) => OX + v * PX;
  const py = (v: number) => OY - v * PX;
  const change = (fn: () => void) => {
    fn();
    tick.reset();
  };

  const status = `${model.points.length} vectors, ${model.cents.length} cells, nprobe ${np}: ${res.scanned.length} vectors scanned, ${res.distanceComputations} distance computations against ${model.points.length} for a linear scan; ${hit} of ${res.truth.length} true neighbours found; recall over the fixed test queries ${cur[1]}`;

  return (
    <VizPanel
      title="IVF: partition, probe nprobe cells, miss what lies next door"
      hint="Defaults reproduce the six-vector example: query (5, 5), centroid distances 5.48, 0.27 and 5.44, only cell C2 searched, answer v3, 5 distance computations against 6. Switch to 120 points: nlist 6, nprobe 1, k 3 gives recall 0.817 while scanning 20.5 of 120 vectors; nprobe 2 gives 0.992."
      legend={[
        {label: 'scanned vector', color: seriesColor(0, dark)},
        {label: 'skipped vector', color: '#868e96'},
        {label: 'true neighbour missed', color: seriesColor(1, dark)},
        {label: 'centroid', color: seriesColor(2, dark)},
      ]}
      table={{columns: ['nprobe', 'recall', 'vectors scanned', 'share of data'], rows: table}}
      controls={
        <>
          <label className={s.control}>
            data
            <select className={s.select} value={mode} aria-label="Data set" onChange={(e) => change(() => { setMode(e.target.value as Mode); setQx(5); setQy(5); setNprobe(1); })}>
              <option value="slide">six vectors, three cells</option>
              <option value="big">120 vectors</option>
            </select>
          </label>
          <label className={s.control}>
            nlist
            <input type="range" min={2} max={8} value={nlist} disabled={mode === 'slide'} aria-label="Number of cells nlist" onChange={(e) => change(() => setNlist(Number(e.target.value)))} />
            <span className={s.value}>{model.cents.length}</span>
          </label>
          <label className={s.control}>
            nprobe
            <input type="range" min={1} max={model.cents.length} value={np} aria-label="Cells probed nprobe" onChange={(e) => change(() => setNprobe(Number(e.target.value)))} />
            <span className={s.value}>{np}</span>
          </label>
          <label className={s.control}>
            k
            <input type="range" min={1} max={5} value={kk} disabled={mode === 'slide'} aria-label="Neighbours wanted k" onChange={(e) => change(() => setK(Number(e.target.value)))} />
            <span className={s.value}>{kk}</span>
          </label>
          <label className={s.control}>
            query x
            <input type="range" min={0} max={10} step={0.05} value={qx} aria-label="Query x" onChange={(e) => change(() => setQx(Number(e.target.value)))} />
            <span className={s.value}>{qx.toFixed(2)}</span>
          </label>
          <label className={s.control}>
            query y
            <input type="range" min={0} max={10} step={0.05} value={qy} aria-label="Query y" onChange={(e) => change(() => setQy(Number(e.target.value)))} />
            <span className={s.value}>{qy.toFixed(2)}</span>
          </label>
          <PlayBar playing={tick.playing} toggle={tick.toggle} step={tick.step} reset={tick.reset} />
          <span className={s.value} aria-live="polite">
            {status}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`IVF search, step ${STEPS[t]}. ${status}`}>
        <rect x={px(0)} y={py(10)} width={10 * PX} height={10 * PX} fill="none" className={s.axis} stroke="#868e96" />
        {model.points.map((p, i) => {
          const scanned = res.scanned.includes(i);
          const lost = missed.includes(i);
          const show = t >= 3 ? scanned : true;
          const col = lost && t >= 4 ? seriesColor(1, dark) : scanned && t >= 2 ? seriesColor(0, dark) : '#868e96';
          return (
            <g key={i}>
              <circle cx={px(p[0])} cy={py(p[1])} r={lost && t >= 4 ? 6 : 4} fill={col} fillOpacity={show ? (scanned || lost ? 0.9 : 0.35) : 0.15} />
              {mode === 'slide' && (
                <text className={s.tick} x={px(p[0]) + 7} y={py(p[1]) - 6}>
                  {`v${i + 1}`}
                </text>
              )}
            </g>
          );
        })}
        {model.cents.map((c, j) => (
          <g key={j}>
            <rect x={px(c[0]) - 5} y={py(c[1]) - 5} width={10} height={10} fill={res.probed.includes(j) && t >= 2 ? seriesColor(2, dark) : 'none'} stroke={seriesColor(2, dark)} strokeWidth={2} />
            <text className={s.tick} x={px(c[0]) + 8} y={py(c[1]) + 14}>
              {`C${j + 1}`}
            </text>
            {t >= 1 && (
              <line x1={px(qx)} y1={py(qy)} x2={px(c[0])} y2={py(c[1])} stroke={res.probed.includes(j) && t >= 2 ? seriesColor(2, dark) : '#868e96'} strokeOpacity={0.5} strokeDasharray="4 3" />
            )}
          </g>
        ))}
        <polygon points={`${px(qx)},${py(qy) - 8} ${px(qx) + 7},${py(qy)} ${px(qx)},${py(qy) + 8} ${px(qx) - 7},${py(qy)}`} fill={seriesColor(3, dark)} />
        <text className={s.dataLabel} x={370} y={26}>
          {STEPS[t]}
        </text>
        {t >= 1 &&
          res.centroidDistances.map((dist, j) => (
            <text key={j} className={s.tick} x={370} y={54 + j * 16}>
              {`distance to C${j + 1}: ${dist.toFixed(2)}${res.probed.includes(j) && t >= 2 ? '  (probed)' : ''}`}
            </text>
          ))}
        <text className={s.tick} x={370} y={230}>
          {t >= 3 ? `scanned ${res.scanned.length} of ${model.points.length} vectors` : 'scanned: not yet'}
        </text>
        <text className={s.tick} x={370} y={250}>
          {t >= 3 ? `distance computations ${res.distanceComputations} (${model.cents.length} centroids plus ${res.scanned.length})` : ''}
        </text>
        <text className={s.tick} x={370} y={270}>
          {t >= 4 ? `top ${kk}: ${res.found.map((i) => `v${i + 1}`).join(' ')}` : ''}
        </text>
        <text className={s.tick} x={370} y={290}>
          {t >= 4 ? `true top ${kk}: ${res.truth.map((i) => `v${i + 1}`).join(' ')}` : ''}
        </text>
        <text className={s.dataLabel} x={370} y={320}>
          {t >= 4 ? (missed.length === 0 ? 'nothing missed for this query' : `missed ${missed.length}: ${missed.map((i) => `v${i + 1}`).join(' ')}`) : ''}
        </text>
      </svg>
    </VizPanel>
  );
}
