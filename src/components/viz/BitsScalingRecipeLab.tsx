import {useState} from 'react';

import {chinchilla, kaplan, optimalTokensB, overtrainRatio} from './bitsScalingRecipeMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const BAR_X = 190;
const BAR_W = 300;

export default function BitsScalingRecipeLab() {
  const dark = useDarkViz();
  const [compute, setCompute] = useState(10);
  const [paramsB, setParamsB] = useState(8);
  const [trainedT, setTrainedT] = useState(15);

  const k = kaplan(compute);
  const c = chinchilla(compute);
  const optB = optimalTokensB(paramsB, 20);
  const ratio = overtrainRatio(trainedT * 1000, optB);
  const top = Math.max(k.model, k.data, c.model, c.data);
  const rows = [
    {name: 'Kaplan: model', v: k.model, color: seriesColor(0, dark)},
    {name: 'Kaplan: data', v: k.data, color: seriesColor(1, dark)},
    {name: 'Chinchilla: model', v: c.model, color: seriesColor(0, dark)},
    {name: 'Chinchilla: data', v: c.data, color: seriesColor(1, dark)},
  ];

  return (
    <VizPanel
      title="Spend 10 times more compute: Kaplan or Chinchilla?"
      hint="Defaults: 10 times the compute. Kaplan grows the model 5 times and the data 2 times. Chinchilla grows both 3.16 times. For an 8B model, 20 tokens per parameter is 160B tokens, and 15T tokens is 93.75 times that."
      legend={[
        {label: 'model size', color: seriesColor(0, dark)},
        {label: 'data size', color: seriesColor(1, dark)},
      ]}
      table={{
        columns: ['recipe', 'model grows by', 'data grows by'],
        rows: [
          ['Kaplan', k.model.toFixed(2), k.data.toFixed(2)],
          ['Chinchilla', c.model.toFixed(2), c.data.toFixed(2)],
          [`20 tokens per parameter, ${paramsB}B`, `${optB} B tokens`, `trained on ${trainedT} T: ${ratio.toFixed(2)}x`],
        ],
      }}
      controls={
        <>
          <label className={s.control}>
            compute multiple: {compute}x
            <input type="range" min={2} max={100} step={1} value={compute} aria-label="Compute multiple"
              onChange={(e) => setCompute(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            model size
            <select className={s.select} value={paramsB} aria-label="Model size in billions"
              onChange={(e) => setParamsB(Number(e.target.value))}>
              {[1, 8, 70, 175].map((v) => <option key={v} value={v}>{v} B</option>)}
            </select>
          </label>
          <label className={s.control}>
            tokens trained on: {trainedT} T
            <input type="range" min={1} max={30} step={1} value={trainedT} aria-label="Training tokens in trillions"
              onChange={(e) => setTrainedT(Number(e.target.value))} />
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} 250`} role="img"
        aria-label={`Kaplan grows the model ${k.model.toFixed(1)} times and data ${k.data.toFixed(1)} times. Chinchilla grows both ${c.model.toFixed(1)} times.`}>
        {rows.map((r, i) => {
          const y = 14 + i * 40;
          return (
            <g key={r.name}>
              <text x={0} y={y + 18} fontSize={13} fill="currentColor">{r.name}</text>
              <rect x={BAR_X} y={y} width={BAR_W} height={24} rx={3} fill="currentColor" opacity={0.08} />
              <rect x={BAR_X} y={y} width={Math.max(2, (r.v / top) * BAR_W)} height={24} rx={3} fill={r.color} />
              <text x={BAR_X + BAR_W + 8} y={y + 17} fontSize={13} fontFamily="monospace" fill="currentColor">{`${r.v.toFixed(2)}x`}</text>
            </g>
          );
        })}
        <text x={0} y={200} fontSize={13} fontFamily="monospace" fill="currentColor">
          {`${paramsB} B parameters x 20 = ${optB} B tokens (compute-optimal)`}
        </text>
        <text x={0} y={224} fontSize={13} fontFamily="monospace" fill="currentColor" fontWeight={700}>
          {`trained on ${trainedT} T = ${ratio.toFixed(2)} times the Chinchilla number`}
        </text>
      </svg>
    </VizPanel>
  );
}
