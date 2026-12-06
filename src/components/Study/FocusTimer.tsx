import {useEffect, useState} from 'react';

type Timer = {minutes: number; remaining: number; end: number};
const KEY = 'learn-ai-ml:focus-timer';
const initial: Timer = {minutes: 25, remaining: 25 * 60, end: 0};

function load(): Timer {
  try {
    const t = JSON.parse(localStorage.getItem(KEY) || 'null');
    if (
      t &&
      [5, 15, 25, 45].includes(t.minutes) &&
      Number.isFinite(t.end) &&
      t.end >= 0 &&
      Number.isFinite(t.remaining) &&
      t.remaining >= 0 &&
      t.remaining <= t.minutes * 60
    )
      return t;
  } catch {}
  return initial;
}

export default function FocusTimer() {
  const [timer, setTimer] = useState(initial);
  const [now, setNow] = useState(0);
  useEffect(() => {
    const restore = () => {
      setNow(Date.now());
      setTimer(load());
    };
    restore();
    const sync = (e: StorageEvent) => {
      if (e.key === KEY || e.key === null) restore();
    };
    window.addEventListener('storage', sync);
    return () => window.removeEventListener('storage', sync);
  }, []);
  useEffect(() => {
    if (!timer.end || timer.end <= Date.now()) return;
    const id = window.setInterval(() => {
      const t = Date.now();
      setNow(t);
      if (t >= timer.end) window.clearInterval(id);
    }, 500);
    return () => window.clearInterval(id);
  }, [timer.end]);
  const save = (next: Timer) => {
    setNow(Date.now());
    setTimer(next);
    try {
      localStorage.setItem(KEY, JSON.stringify(next));
    } catch {}
  };
  const remaining = timer.end
    ? Math.max(0, Math.ceil((timer.end - now) / 1000))
    : timer.remaining;
  const running = Boolean(timer.end && remaining);
  const reset = (minutes: number) =>
    save({minutes, remaining: minutes * 60, end: 0});
  return (
    <section className="study-panel">
      <h2>Focus timer</h2>
      <label>
        Session length{' '}
        <select
          disabled={running}
          value={timer.minutes}
          onChange={(e) => reset(Number(e.target.value))}
        >
          {[5, 15, 25, 45].map((n) => (
            <option key={n} value={n}>
              {n} minutes
            </option>
          ))}
        </select>
      </label>
      <p className="desk-time" role="timer" aria-label="Time remaining">
        {String(Math.floor(remaining / 60)).padStart(2, '0')}:
        {String(remaining % 60).padStart(2, '0')}
      </p>
      <div className="study-actions">
        <button
          className="study-action"
          onClick={() =>
            running
              ? save({...timer, remaining, end: 0})
              : save({
                  ...timer,
                  end: Date.now() + 1000 * (remaining || timer.minutes * 60),
                })
          }
        >
          {running
            ? 'Pause timer'
            : remaining && remaining < timer.minutes * 60
              ? 'Resume timer'
              : 'Start timer'}
        </button>
        <button className="study-action" onClick={() => reset(timer.minutes)}>
          Reset timer
        </button>
      </div>
      <span role="status">{remaining === 0 ? 'Session complete.' : ''}</span>
    </section>
  );
}
