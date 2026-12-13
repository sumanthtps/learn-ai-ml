import {useState} from 'react';

import {KV_DEFAULTS, KV_SCHEMES, cacheMiB, shrink, validGroups, valuesPerToken, type KvScheme} from './bitsKvHeadsMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const ROW = 46;
const TOP = 28;
const BAR_X = 150;
const BAR_W = 360;

export default function BitsKvHeadsLab() {
  const dark = useDarkViz();
  const [heads, setHeads] = useState(KV_DEFAULTS.heads);
  const [headDim, setHeadDim] = useState(KV_DEFAULTS.headDim);
  const [groups, setGroups] = useState(KV_DEFAULTS.groups);
  const [latent, setLatent] = useState(KV_DEFAULTS.latent);
  const [layers, setLayers] = useState(KV_DEFAULTS.layers);
  const [tokens, setTokens] = useState(KV_DEFAULTS.tokens);

  const options = validGroups(heads);
  const g = options.includes(groups) ? groups : options[Math.min(1, options.length - 1)];
  const cfg = {heads, headDim, groups: g, latent, layers, tokens, bytes: 2};
  const max = cacheMiB('MHA', cfg);
  const height = TOP + KV_SCHEMES.length * ROW + 40;
  const label = (k: KvScheme) => (k === 'GQA' ? `GQA (${g} groups)` : k === 'MLA' ? `MLA (r = ${latent})` : k);

  return (
    <VizPanel
      title="How many numbers does each token keep in the cache?"
      hint="Defaults: 8 heads of width 64. MHA keeps 2 x 8 x 64 = 1024 numbers per token per layer, GQA with 2 groups keeps 256 (4 times fewer), MQA keeps 128 (8 times fewer)."
      legend={KV_SCHEMES.map((k, i) => ({label: k, color: seriesColor(i, dark)}))}
      table={{
        columns: ['scheme', 'numbers per token per layer', 'cache (MiB)', 'smaller than MHA by'],
        rows: KV_SCHEMES.map((k) => [
          label(k),
          valuesPerToken(k, cfg),
          cacheMiB(k, cfg).toFixed(2),
          `${shrink(k, cfg).toFixed(2)}x`,
        ]),
      }}
      controls={
        <>
          <label className={s.control}>
            query heads
            <select className={s.select} value={heads} aria-label="Number of query heads"
              onChange={(e) => setHeads(Number(e.target.value))}>
              {[4, 8, 16, 32, 64].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
          <label className={s.control}>
            head width
            <select className={s.select} value={headDim} aria-label="Width of one head"
              onChange={(e) => setHeadDim(Number(e.target.value))}>
              {[64, 128].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
          <label className={s.control}>
            GQA groups
            <select className={s.select} value={g} aria-label="Number of key and value groups"
              onChange={(e) => setGroups(Number(e.target.value))}>
              {options.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
          <label className={s.control}>
            MLA latent width r: {latent}
            <input type="range" min={32} max={512} step={32} value={latent} aria-label="MLA latent width"
              onChange={(e) => setLatent(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            layers
            <select className={s.select} value={layers} aria-label="Number of layers"
              onChange={(e) => setLayers(Number(e.target.value))}>
              {[16, 32, 64].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
          <label className={s.control}>
            tokens kept
            <select className={s.select} value={tokens} aria-label="Tokens kept in the cache"
              onChange={(e) => setTokens(Number(e.target.value))}>
              {[1024, 4096, 16384, 32768].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`Cache size for ${tokens} tokens: ${KV_SCHEMES.map((k) => `${k} ${cacheMiB(k, cfg).toFixed(1)} MiB`).join(', ')}`}>
        <text x={0} y={16} fontSize={12} fontWeight={700} fill="currentColor">scheme</text>
        <text x={BAR_X} y={16} fontSize={12} fontWeight={700} fill="currentColor">cache for one sequence, 2 bytes per number</text>
        {KV_SCHEMES.map((k, i) => {
          const y = TOP + i * ROW;
          const mib = cacheMiB(k, cfg);
          return (
            <g key={k}>
              <text x={0} y={y + 20} fontSize={13} fontFamily="monospace" fill="currentColor">{label(k)}</text>
              <rect x={BAR_X} y={y + 4} width={BAR_W} height={24} rx={3} fill="currentColor" opacity={0.08} />
              <rect x={BAR_X} y={y + 4} width={Math.max(2, (mib / max) * BAR_W)} height={24} rx={3} fill={seriesColor(i, dark)} />
              <text x={BAR_X + BAR_W + 8} y={y + 21} fontSize={13} fontFamily="monospace" fill="currentColor">
                {`${mib.toFixed(1)} MiB`}
              </text>
            </g>
          );
        })}
        <text x={0} y={height - 12} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.85}>
          {`MHA keeps ${valuesPerToken('MHA', cfg)} numbers per token per layer; GQA ${valuesPerToken('GQA', cfg)}; MQA ${valuesPerToken('MQA', cfg)}; MLA ${valuesPerToken('MLA', cfg)}`}
        </text>
      </svg>
    </VizPanel>
  );
}
