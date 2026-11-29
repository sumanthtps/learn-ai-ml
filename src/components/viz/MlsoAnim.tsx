import {useEffect, useState} from 'react';

import {vizStyles as s} from './VizPanel';

export function useTicker(max: number, ms: number) {
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing) return undefined;
    const id = setInterval(() => {
      setT((v) => {
        if (v >= max) {
          setPlaying(false);
          return v;
        }
        return v + 1;
      });
    }, ms);
    return () => clearInterval(id);
  }, [playing, max, ms]);

  const toggle = () => {
    if (!playing && t >= max) setT(0);
    setPlaying((p) => !p);
  };
  const step = () => {
    setPlaying(false);
    setT((v) => (v >= max ? 0 : v + 1));
  };
  const reset = () => {
    setPlaying(false);
    setT(0);
  };
  return {t, setT: (v: number) => { setPlaying(false); setT(Math.max(0, Math.min(max, v))); }, playing, toggle, step, reset};
}

type BarProps = {playing: boolean; toggle: () => void; step: () => void; reset: () => void};

export function PlayBar({playing, toggle, step, reset}: BarProps) {
  return (
    <>
      <button type="button" className={s.button} onClick={toggle} aria-label={playing ? 'Pause animation' : 'Play animation'}>
        {playing ? 'Pause' : 'Play'}
      </button>
      <button type="button" className={s.button} onClick={step} aria-label="Advance one step">
        Step
      </button>
      <button type="button" className={s.button} onClick={reset} aria-label="Reset animation">
        Reset
      </button>
    </>
  );
}
