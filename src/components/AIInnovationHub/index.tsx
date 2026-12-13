import {useCallback, useEffect, useMemo, useRef, useState} from 'react';

import AISettingsDialog from '@site/src/components/AISettingsDialog';
import {loadAISettings, type AISettings} from '@site/src/lib/aiSettings';

import {fetchAllDiscoveries, ITEMS_PER_SOURCE} from './fetchers';
import {analyseDiscoveries} from './GeminiAnalyzer';
import {addBatch, discoveryKeys, emptyHistory, HISTORY_KEY, readHistory, type UpdateHistory} from './history';
import NewsCard from './NewsCard';
import type {Discovery, DiscoveryCategory} from './types';
import styles from './styles.module.css';

const CATEGORIES: Array<{key: DiscoveryCategory; label: string; blurb: string}> = [
  {key: 'papers', label: 'Papers', blurb: 'New research worth knowing about'},
  {key: 'models', label: 'Models', blurb: 'Models people are using this week'},
  {key: 'tools', label: 'Tools', blurb: 'Fast-rising open-source projects'},
  {key: 'videos', label: 'Videos', blurb: 'Talks and explainers from the last 90 days'},
];
const STALE_AFTER_MS = 2 * 60 * 60 * 1000;
const SECTION_PREVIEW = 6;

function ago(time: number, now: number) {
  const minutes = Math.round((now - time) / 60000);
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return new Date(time).toLocaleDateString(undefined, {day: 'numeric', month: 'short'});
}

export default function AIInnovationHub() {
  const [settings, setSettings] = useState<AISettings>(() => loadAISettings());
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [history, setHistory] = useState<UpdateHistory>(emptyHistory);
  const [ready, setReady] = useState(false);
  const [category, setCategory] = useState<DiscoveryCategory | 'all'>('all');
  const [loading, setLoading] = useState(false);
  const [stage, setStage] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [storageError, setStorageError] = useState('');
  const [now, setNow] = useState(() => Date.now());
  const abortRef = useRef<AbortController | null>(null);
  const autoRef = useRef(false);
  const historyRef = useRef(history);
  historyRef.current = history;

  const selected = history.batches.find((batch) => batch.createdAt === history.selectedAt) ?? history.batches[0];
  const items = selected?.items ?? [];
  const reports = selected?.reports ?? [];

  useEffect(() => {
    try {
      setHistory(readHistory(localStorage));
    } catch {
      setStorageError('Browser storage is unavailable. Updates are kept only while this page is open.');
    }
    setReady(true);
    const timer = window.setInterval(() => setNow(Date.now()), 60_000);
    return () => {
      window.clearInterval(timer);
      abortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!ready) return;
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
      setStorageError('');
    } catch {
      setStorageError('Updates could not be saved in this browser.');
    }
  }, [history, ready]);

  const discover = useCallback(async (automatic = false) => {
    if (abortRef.current) return;
    const current = historyRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setError('');
    setNotice('');
    setStage('Checking papers, models, tools and videos…');
    try {
      const result = await fetchAllDiscoveries(settings, controller.signal, current.seen, current.batches.flatMap((batch) => batch.items));
      if (result.items.length === 0) {
        const failures = result.reports.filter((report) => report.status === 'error');
        if (failures.length) setError(failures.map((report) => `${report.source}: ${report.message}`).join(' '));
        setNotice(automatic ? 'Sources could not be reached just now. Showing your last check.' : 'No updates came back from the sources. Try again in a little while.');
        return;
      }
      setStage(settings.geminiApiKey || settings.groqApiKey ? 'Turning records into short learning notes…' : 'Preparing summaries…');
      let discoveries: Discovery[];
      try {
        discoveries = await analyseDiscoveries(result.items, settings, controller.signal);
      } catch (analysisError) {
        controller.signal.throwIfAborted();
        discoveries = await analyseDiscoveries(result.items, {...settings, geminiApiKey: '', groqApiKey: ''}, controller.signal);
        setError(`Sources loaded, but AI summaries were skipped: ${(analysisError as Error).message}`);
      }
      controller.signal.throwIfAborted();
      const seen = new Set(current.seen);
      const marked = discoveries.map((item) => ({...item, fresh: !discoveryKeys(item).some((key) => seen.has(key))}));
      const createdAt = Math.max(Date.now(), (current.batches[0]?.createdAt ?? 0) + 1);
      setHistory((previous) => addBatch(previous, {createdAt, items: marked, reports: result.reports, topics: result.topics}));
      setCategory('all');
      setNow(Date.now());
      const fresh = marked.filter((item) => item.fresh).length;
      setNotice(fresh ? `${fresh} new since your last check.` : 'Nothing new since your last check. Showing the latest anyway.');
    } catch (caught) {
      if ((caught as Error).name !== 'AbortError') setError((caught as Error).message);
    } finally {
      if (abortRef.current === controller) {
        setLoading(false);
        setStage('');
        abortRef.current = null;
      }
    }
  }, [settings]);

  useEffect(() => {
    if (!ready || autoRef.current) return;
    autoRef.current = true;
    const latest = historyRef.current.batches[0];
    if (!latest || Date.now() - latest.createdAt > STALE_AFTER_MS) void discover(true);
  }, [ready, discover]);

  const counts = useMemo(() => new Map(CATEGORIES.map(({key}) => [key, items.filter((item) => item.category === key).length])), [items]);
  const freshCount = items.filter((item) => item.fresh).length;
  const visible = category === 'all' ? items : items.filter((item) => item.category === category);
  const problems = reports.filter((report) => report.status === 'error' || report.status === 'partial');

  return (
    <div className={styles.hub}>
      <header className={styles.head}>
        <div className={styles.headText}>
          <p className={styles.kicker}><i aria-hidden="true" /> AI updates</p>
          <h1>What’s new in AI</h1>
          <p className={styles.sub}>
            {selected
              ? <>Checked {ago(selected.createdAt, now)}{selected.topics?.length ? <> · focus: {selected.topics.join(', ')}</> : null}{freshCount ? <> · <b>{freshCount} new</b></> : null}</>
              : 'Papers, models, open-source tools and videos, checked live from public sources.'}
          </p>
        </div>
        <div className={styles.actions}>
          <button type="button" className={styles.iconButton} onClick={() => setSettingsOpen(true)} aria-label="AI and API settings" title="AI and API settings">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true"><circle cx="12" cy="12" r="3" /><path d="M12 2v3m0 14v3M2 12h3m14 0h3M4.9 4.9 7 7m10 10 2.1 2.1M4.9 19.1 7 17m10-10 2.1-2.1" /></svg>
          </button>
          <button type="button" className={styles.refresh} onClick={() => void discover()} disabled={loading || !ready}>
            <span aria-hidden="true" className={loading ? styles.spinning : ''}>↻</span>
            {loading ? 'Checking…' : 'Check for new'}
          </button>
        </div>
      </header>

      {loading && <div className={styles.stage} role="status"><span /><p>{stage}</p></div>}
      {error && <div className={styles.error} role="alert">{error}</div>}
      {storageError && <div className={styles.error} role="alert">{storageError}</div>}
      {notice && !loading && <div className={styles.notice} role="status">{notice}</div>}

      {items.length > 0 && (
        <nav className={styles.tabs} aria-label="Update types">
          <button type="button" aria-pressed={category === 'all'} onClick={() => setCategory('all')}>All <span>{items.length}</span></button>
          {CATEGORIES.map(({key, label}) => (
            <button type="button" key={key} aria-pressed={category === key} onClick={() => setCategory(key)}>
              {label} <span>{counts.get(key) ?? 0}</span>
            </button>
          ))}
        </nav>
      )}

      {items.length > 0 && category === 'all' && CATEGORIES.filter(({key}) => (counts.get(key) ?? 0) > 0).map(({key, label, blurb}) => {
        const list = items.filter((item) => item.category === key);
        return (
          <section key={key} className={styles.section}>
            <div className={styles.sectionHead}>
              <div>
                <h2>{label}</h2>
                <p>{blurb}</p>
              </div>
              {list.length > SECTION_PREVIEW && (
                <button type="button" onClick={() => setCategory(key)}>All {list.length} {label.toLowerCase()} →</button>
              )}
            </div>
            <div className={styles.grid}>{list.slice(0, SECTION_PREVIEW).map((item) => <NewsCard key={item.id} item={item} />)}</div>
          </section>
        );
      })}

      {items.length > 0 && category !== 'all' && (
        visible.length > 0
          ? <div className={styles.grid}>{visible.map((item) => <NewsCard key={item.id} item={item} />)}</div>
          : <div className={styles.empty}>Nothing in this category from the last check.</div>
      )}

      {!loading && items.length === 0 && ready && (
        <div className={styles.empty}>
          <p>No updates yet.</p>
          <button type="button" className={styles.refresh} onClick={() => void discover()}>Check for new</button>
        </div>
      )}

      {(reports.length > 0 || history.batches.length > 1) && (
        <footer className={styles.foot}>
          {reports.length > 0 && (
            <div className={styles.sources}>
              {reports.map((report) => (
                <span key={report.source} data-status={report.status} title={report.message}>
                  {report.source} <b>{report.count}/{ITEMS_PER_SOURCE}</b>
                </span>
              ))}
            </div>
          )}
          {problems.length > 0 && (
            <details className={styles.problems}>
              <summary>Source notes ({problems.length})</summary>
              {problems.map((report) => <p key={report.source}><strong>{report.source}:</strong> {report.message}</p>)}
              {!settings.youtubeApiKey && <button type="button" onClick={() => setSettingsOpen(true)}>Add a YouTube key for more videos</button>}
            </details>
          )}
          {history.batches.length > 1 && (
            <label className={styles.history}>
              Earlier checks
              <select value={history.selectedAt ?? ''} onChange={(event) => {
                setHistory((previous) => ({...previous, selectedAt: Number(event.target.value)}));
                setCategory('all');
                setNotice('');
              }}>
                {history.batches.map((batch, index) => (
                  <option key={batch.createdAt} value={batch.createdAt}>
                    {index === 0 ? 'Latest' : ago(batch.createdAt, now)} · {batch.items.length} updates{batch.topics?.length ? ` · ${batch.topics.join(', ')}` : ''}
                  </option>
                ))}
              </select>
            </label>
          )}
          <p className={styles.disclaimer}>Summaries are a reading shortlist. Check details in the linked source.</p>
        </footer>
      )}

      <AISettingsDialog open={settingsOpen} onClose={() => setSettingsOpen(false)} onSave={setSettings} />
    </div>
  );
}
