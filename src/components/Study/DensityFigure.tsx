import {useMemo, useState} from 'react';
import {downloadFile} from '@site/src/lib/study';
import styles from './density.module.css';

const samples = {
  'Two clusters': [
    -2.4, -2, -1.9, -1.8, -1.6, -1.4, -1.3, 0.7, 0.95, 1.1, 1.2, 1.4, 1.6, 1.9,
  ],
  'Single cluster': [
    -1.5, -1.1, -0.8, -0.55, -0.35, -0.2, -0.05, 0.1, 0.22, 0.4, 0.62, 0.9, 1.2,
    1.45,
  ],
  'With outlier': [
    -1.6, -1.2, -1, -0.8, -0.65, -0.5, -0.4, -0.32, -0.1, 0.08, 0.25, 0.4, 0.6,
    3.2,
  ],
};

export function density(x: number, values: number[], width: number) {
  const sum = values.reduce(
    (total, v) => total + Math.exp(-0.5 * ((x - v) / width) ** 2),
    0,
  );
  return sum / (values.length * width * Math.sqrt(2 * Math.PI));
}

export default function DensityFigure() {
  const [shape, setShape] = useState<keyof typeof samples>('Two clusters');
  const [width, setWidth] = useState(0.42);
  const [rug, setRug] = useState(false);
  const values = samples[shape];
  const slices = useMemo(
    () =>
      Array.from({length: 33}, (_, row) => {
        const bandwidth = width + (32 - row) * 0.024;
        return Array.from({length: 101}, (_, col) => {
          const x = -4 + col * 0.08;
          return {x, y: density(x, values, bandwidth)};
        });
      }),
    [values, width],
  );
  const active = slices[slices.length - 1];
  const peak = Math.max(...active.map((point) => point.y));
  return (
    <figure className={styles.figure}>
      <figcaption>
        <span className={styles.mark}>∿</span> Density explorer{' '}
        <span className={styles.kind}>Interactive lab</span>
      </figcaption>
      <svg
        viewBox="0 0 500 245"
        role="img"
        aria-label={`Density estimate for ${shape.toLowerCase()}. The front curve has bandwidth ${width.toFixed(2)} and peak density ${peak.toFixed(3)}.`}
      >
        <defs>
          <linearGradient
            id="ridge-fill"
            x1="0%"
            y1="0%"
            x2="0%"
            y2="100%"
            gradientUnits="objectBoundingBox"
          >
            <stop stopColor="#22746e" />
            <stop offset="1" stopColor="#102d32" />
          </linearGradient>
        </defs>
        <g stroke="#356365" opacity=".45" fill="none">
          {Array.from({length: 11}, (_, i) => (
            <path key={i} d={`M${22 + i * 36} 224l98 -87`} />
          ))}
          {Array.from({length: 6}, (_, i) => (
            <path key={i} d={`M${22 + i * 19.6} ${224 - i * 17.4}h360`} />
          ))}
        </g>
        {slices.map((points, row) => {
          const left = 24 + (32 - row) * 2.9;
          const base = 217 - (32 - row) * 2.6;
          const line = points
            .map(
              ({y}, i) =>
                `${(left + i * 3.6).toFixed(1)},${(base - y * 244).toFixed(1)}`,
            )
            .join(' ');
          return (
            <g key={row}>
              <polygon
                points={`${left},${base} ${line} ${left + 360},${base}`}
                fill="url(#ridge-fill)"
              />
              <polyline
                points={line}
                fill="none"
                stroke={row === 32 ? '#d7ff99' : '#74d6be'}
                strokeWidth={row === 32 ? 2.4 : 1}
              />
            </g>
          );
        })}
        {rug &&
          values.map((x) => (
            <path
              key={x}
              stroke="#ffcb87"
              strokeWidth="2.5"
              d={`M${24 + (x + 4) * 45} 218v7`}
            />
          ))}
        <g fill="#c4dbd7" fontFamily="monospace" fontSize="12">
          <text x="20" y="241">
            −4
          </text>
          <text x="201" y="241">
            0
          </text>
          <text x="378" y="241">
            4
          </text>
        </g>
      </svg>
      <div className={styles.controls}>
        <label>
          Sample
          <select
            value={shape}
            onChange={(e) => setShape(e.target.value as keyof typeof samples)}
          >
            {Object.keys(samples).map((label) => (
              <option key={label}>{label}</option>
            ))}
          </select>
        </label>
        <label>
          Bandwidth <output>{width.toFixed(2)}</output>
          <input
            aria-label="Bandwidth"
            type="range"
            min="0.25"
            max="1.25"
            step="0.01"
            value={width}
            onChange={(e) => setWidth(Number(e.target.value))}
          />
        </label>
      </div>
      <details>
        <summary>Inspect the data</summary>
        <p>
          Each ridge smooths the same {values.length} observations. The front
          ridge uses your bandwidth. Wider kernels blend nearby peaks.
        </p>
        <p>
          Peak density <strong>{peak.toFixed(3)}</strong> on the plotted grid.
        </p>
        <label>
          <input
            type="checkbox"
            checked={rug}
            onChange={(e) => setRug(e.target.checked)}
          />{' '}
          Show sample positions
        </label>
        <button
          type="button"
          onClick={() =>
            downloadFile(
              'density-curve.csv',
              [
                'x,density',
                ...active.map((p) => `${p.x.toFixed(2)},${p.y.toFixed(6)}`),
              ].join('\n'),
              'text/csv',
            )
          }
        >
          Download curve
        </button>
      </details>
    </figure>
  );
}
