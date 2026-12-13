import Link from '@docusaurus/Link';
import {useHistory, useLocation} from '@docusaurus/router';
import useIsBrowser from '@docusaurus/useIsBrowser';
import Layout from '@theme/Layout';
import {useMemo, useRef, useState, type ReactNode} from 'react';

import {STAGES} from '@site/src/data/learningPath';
import {FORMATS, normalise, orderNotes, searchWords} from '@site/src/lib/catalogue';
import {SECTIONS, sectionOf, useCourses, useDocsIndex, type DocSection, type IndexedDoc} from '@site/src/lib/docsIndex';
import {setRead, useReadDocs} from '@site/src/lib/progress';
import {toggleQueue, useStudy} from '@site/src/lib/study';

import styles from './explore.module.css';

const SHELVES: Array<{key: string; label: string; sections?: string[]}> = [
  {key: '', label: 'Everything'},
  {key: 'courses', label: 'Courses', sections: ['bits']},
  {key: 'foundations', label: 'Foundations', sections: ['stats', 'ml', 'dnn', 'cv', 'nlp', 'ir', 'specialised', 'drl']},
  {key: 'engineering', label: 'Engineering', sections: ['genai', 'agentic-ai', 'mcp', 'llm-engineering', 'llm-evals', 'mlops', 'agentic-frontier', 'governance', 'seml', 'senior', 'research-papers', 'scaler']},
  {key: 'practice', label: 'Practice', sections: ['code', 'cheatsheets', 'interviews', 'projects']},
  {key: 'notes', label: 'Notes and more', sections: ['daily', 'misc', 'start']},
];
const SORTS: Record<string, string> = {order: 'Best match', title: 'A to Z', reverse: 'Z to A', shortest: 'Shortest first', updated: 'Recently updated'};
const STATUSES: Record<string, string> = {all: 'All', unread: 'Unread', read: 'Read', queued: 'Queued', annotated: 'My notes'};
const BUDGETS: Record<string, string> = {'': 'Any', '10': '≤ 10 min', '20': '≤ 20 min', '45': '≤ 45 min'};
const LEGACY_BUDGETS = ['5', '15', '30', '60', '90'];
const GROUPS: Record<string, string> = {collection: 'Collection', course: 'Course', stage: 'Path stage', none: 'List'};
const PAGE = 24;
const PREVIEW = 5;

type Row = {doc: IndexedDoc; section: DocSection; title: string; haystack: string};
type Group = {key: string; label: string; rows: Row[]; read: number};

const trim = (permalink: string) => permalink.replace(/\/+$/, '');

function Icon({name}: {name: 'search' | 'bookmark' | 'check' | 'filter' | 'close'}) {
  const paths = {
    search: <><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" /></>,
    bookmark: <path d="M6 4h12v16l-6-4-6 4z" />,
    check: <path d="m5 12.5 4.5 4.5L19 7.5" />,
    filter: <path d="M4 6h16M7 12h10M10 18h4" />,
    close: <path d="M6 6l12 12M18 6 6 18" />,
  };
  return <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>;
}

function Facet({title, children}: {title: string; children: ReactNode}) {
  return (
    <fieldset className={styles.facet}>
      <legend>{title}</legend>
      {children}
    </fieldset>
  );
}

export default function Explore() {
  const docs = useDocsIndex();
  const courses = useCourses();
  const read = useReadDocs();
  const study = useStudy();
  const history = useHistory();
  const location = useLocation();
  const isBrowser = useIsBrowser();
  const params = new URLSearchParams(isBrowser ? location.search : '');
  const get = (key: string, fallback = '') => params.get(key) || fallback;
  const pick = (key: string, options: Record<string, unknown>, fallback = '') => (Object.hasOwn(options, get(key)) ? get(key) : fallback);

  const query = get('q');
  const tag = get('tag');
  const shelf = pick('shelf', Object.fromEntries(SHELVES.map((s) => [s.key, s])));
  const format = pick('format', FORMATS);
  const minutes = BUDGETS[get('minutes')] !== undefined || LEGACY_BUDGETS.includes(get('minutes')) ? get('minutes') : '';
  const status = pick('status', STATUSES, 'all');
  const sort = pick('sort', SORTS, 'order');
  const compact = get('view') === 'compact';
  const group = pick('group', GROUPS, query || tag ? 'none' : 'collection');
  const shown = Math.max(1, Math.floor(Number(get('page'))) || 1) * PAGE;

  const [openGroups, setOpenGroups] = useState<Set<string>>(new Set());
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [copied, setCopied] = useState('');
  const searchRef = useRef<HTMLInputElement>(null);

  const update = (changes: Record<string, string>, replace = false) => {
    const next = new URLSearchParams(location.search);
    for (const [key, value] of Object.entries(changes)) {
      if (value) next.set(key, value);
      else next.delete(key);
    }
    if (!('page' in changes)) next.delete('page');
    history[replace ? 'replace' : 'push']({pathname: location.pathname, search: next.toString()});
    setCopied('');
  };

  const rows = useMemo<Row[]>(() => docs.map((doc) => {
    const section = sectionOf(doc);
    return {doc, section, title: normalise(doc.title), haystack: normalise([doc.title, doc.description, ...doc.tags, section.label, doc.dir].join(' '))};
  }), [docs]);

  const shelfSections = SHELVES.find((s) => s.key === shelf)?.sections;
  const topicOptions = useMemo(() => SECTIONS.filter((s) => !shelfSections || shelfSections.includes(s.key)), [shelfSections]);
  const topic = topicOptions.some((s) => s.key === get('topic')) ? get('topic') : '';
  const stage = STAGES.some((s) => s.id === get('stage')) ? get('stage') : '';
  const words = searchWords(query);

  const matches = (row: Row, skip?: 'topic' | 'format' | 'status' | 'minutes' | 'shelf') => {
    const {doc, section, haystack} = row;
    return (skip === 'shelf' || !shelfSections || shelfSections.includes(section.key))
      && (skip === 'topic' || !topic || section.key === topic)
      && (!stage || doc.stage === stage)
      && (skip === 'format' || !format || doc.formats.includes(format))
      && (!tag || doc.tags.includes(tag))
      && (skip === 'minutes' || !minutes || doc.minutes <= Number(minutes))
      && words.every((word) => haystack.includes(word))
      && (skip === 'status' || status === 'all'
        || (status === 'read' && Boolean(read[doc.permalink]))
        || (status === 'unread' && !read[doc.permalink])
        || (status === 'queued' && study.queue.includes(doc.permalink))
        || (status === 'annotated' && Boolean(study.notes[doc.permalink])));
  };

  const results = useMemo(() => {
    const list = rows.filter((row) => matches(row));
    const score = (row: Row) => words.reduce((sum, word) => sum + (row.title.includes(word) ? 3 : 0) + (row.title.startsWith(word) ? 2 : 0), 0);
    return list.sort((a, b) => (words.length && sort === 'order' ? score(b) - score(a) : 0) || orderNotes(a.doc, b.doc, sort));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows, query, shelf, topic, stage, format, tag, minutes, status, sort, read, study]);

  const count = (skip: Parameters<typeof matches>[1], test: (row: Row) => boolean) => rows.filter((row) => matches(row, skip) && test(row)).length;
  const shelfCounts = useMemo(() => new Map(SHELVES.map((s) => [s.key, count('shelf', (row) => !s.sections || s.sections.includes(row.section.key))])),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [rows, query, topic, stage, format, tag, minutes, status, read, study]);
  const topicCounts = new Map(topicOptions.map((s) => [s.key, count('topic', (row) => row.section.key === s.key)]));
  const formatCounts = new Map(Object.keys(FORMATS).map((key) => [key, count('format', (row) => row.doc.formats.includes(key))]));

  const courseOf = useMemo(() => {
    const map = new Map<string, string>();
    courses.forEach((course) => course.sessions.forEach((session) => session.lectures.forEach((lecture) =>
      [...lecture.parts.map((part) => part.permalink), lecture.overview, lecture.revision, lecture.questions]
        .forEach((link) => link && map.set(trim(link), course.title)))));
    return map;
  }, [courses]);

  const groups = useMemo<Group[]>(() => {
    if (group === 'none') return [];
    const byKey = new Map<string, Group>();
    const order: string[] = [];
    const add = (key: string, label: string, row: Row) => {
      const entry = byKey.get(key) ?? {key, label, rows: [], read: 0};
      entry.rows.push(row);
      if (read[row.doc.permalink]) entry.read += 1;
      byKey.set(key, entry);
    };
    if (group === 'collection') {
      order.push(...SECTIONS.map((s) => s.key));
      results.forEach((row) => add(row.section.key, row.section.label, row));
    } else if (group === 'stage') {
      order.push(...STAGES.map((s) => s.id), 'none');
      results.forEach((row) => {
        const found = STAGES.find((s) => s.id === row.doc.stage);
        if (found) add(found.id, found.number ? `${found.number} · ${found.title}` : found.title, row);
        else add('none', 'Not on the path', row);
      });
    } else {
      order.push(...courses.map((c) => c.title), 'none');
      results.forEach((row) => {
        const title = courseOf.get(trim(row.doc.permalink));
        add(title ?? 'none', title ?? 'Not part of a course', row);
      });
    }
    return [...byKey.values()].sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key));
  }, [group, results, read, courses, courseOf]);

  const active: Array<[string, string]> = [
    ['q', query && `“${query}”`],
    ['topic', topic && (SECTIONS.find((s) => s.key === topic)?.label ?? topic)],
    ['stage', stage && (STAGES.find((s) => s.id === stage)?.title ?? stage)],
    ['format', format && FORMATS[format]],
    ['minutes', minutes && `≤ ${minutes} min`],
    ['tag', tag && `#${tag}`],
    ['status', status !== 'all' ? STATUSES[status] : ''],
  ].filter((entry): entry is [string, string] => Boolean(entry[1]));
  const clearAll = () => {
    const next = new URLSearchParams();
    if (shelf) next.set('shelf', shelf);
    history.push({pathname: location.pathname, search: next.toString()});
    searchRef.current?.focus();
  };

  const best = words.length && sort === 'order' && results.length ? results[0] : null;
  const labs = docs.filter((doc) => doc.formats.includes('lab')).length;

  const renderRow = (row: Row, featured = false) => {
    const {doc, section} = row;
    const isRead = Boolean(read[doc.permalink]);
    const queued = study.queue.includes(doc.permalink);
    return (
      <li key={doc.permalink} className={styles.row} data-read={isRead} data-featured={featured || undefined}>
        <div className={styles.rowMain}>
          <div className={styles.rowMeta}>
            <span>{section.label}</span>
            <span>{doc.minutes} min</span>
            {doc.formats.filter((f) => f !== 'diagram').map((f) => <span key={f} className={styles.badge} data-format={f}>{f === 'lab' ? 'Lab' : f === 'python' ? 'Code' : f === 'practice' ? 'Practice' : 'Project'}</span>)}
            {isRead && <span className={styles.readMark}><Icon name="check" /> Read</span>}
          </div>
          <Link to={doc.permalink} className={styles.rowTitle}>{doc.title}</Link>
          {!compact && doc.description && <p className={styles.rowText}>{doc.description}</p>}
          {!compact && doc.tags.length > 0 && (
            <div className={styles.tags}>
              {doc.tags.slice(0, 4).map((t) => <button type="button" key={t} onClick={() => update({tag: t})}>#{t}</button>)}
            </div>
          )}
        </div>
        <div className={styles.rowActions}>
          <button type="button" aria-pressed={queued} title={queued ? 'Remove from reading queue' : 'Add to reading queue'}
            aria-label={`${queued ? 'Remove from' : 'Add to'} reading queue: ${doc.title}`} onClick={() => toggleQueue(doc.permalink)}>
            <Icon name="bookmark" />
          </button>
          <button type="button" aria-pressed={isRead} title={isRead ? 'Mark unread' : 'Mark read'}
            aria-label={`${isRead ? 'Mark unread' : 'Mark read'}: ${doc.title}`} onClick={() => setRead(doc.permalink, !isRead)}>
            <Icon name="check" />
          </button>
        </div>
      </li>
    );
  };

  const listRows = best ? results.slice(1) : results;

  return (
    <Layout title="Library" description="Search and browse every note, lab, course session and project by shelf, collection, format and reading time.">
      <main className={styles.page}>
        <header className={styles.head}>
          <h1>Library</h1>
          <p>{docs.length} notes · {courses.length} courses · {labs} with interactive labs</p>
          <label className={styles.search}>
            <Icon name="search" />
            <span className={styles.srOnly}>Search the library</span>
            <input
              ref={searchRef}
              type="search"
              value={query}
              placeholder="Search notes, topics, tags…"
              onChange={(event) => update({q: event.target.value}, true)}
            />
            {query && <button type="button" aria-label="Clear search" onClick={() => update({q: ''}, true)}><Icon name="close" /></button>}
          </label>
          <nav className={styles.shelves} aria-label="Shelves">
            {SHELVES.map((s) => (
              <button type="button" key={s.key} aria-pressed={shelf === s.key} onClick={() => update({shelf: s.key, topic: ''})}>
                {s.label} <span>{shelfCounts.get(s.key) ?? 0}</span>
              </button>
            ))}
          </nav>
        </header>

        <div className={styles.layout}>
          <aside className={styles.rail} data-open={filtersOpen} aria-label="Filters">
            <div className={styles.railHead}>
              <strong>Filters</strong>
              <button type="button" className={styles.railClose} aria-label="Close filters" onClick={() => setFiltersOpen(false)}><Icon name="close" /></button>
            </div>
            <Facet title="Collection">
              <ul className={styles.topicList}>
                <li><button type="button" aria-pressed={!topic} onClick={() => update({topic: ''})}>All collections</button></li>
                {topicOptions.filter((s) => (topicCounts.get(s.key) ?? 0) > 0 || s.key === topic).map((s) => (
                  <li key={s.key}>
                    <button type="button" aria-pressed={topic === s.key} onClick={() => update({topic: topic === s.key ? '' : s.key})}>
                      {s.label}<span>{topicCounts.get(s.key) ?? 0}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </Facet>
            <Facet title="Format">
              <div className={styles.chips}>
                {Object.entries(FORMATS).map(([key, label]) => (
                  <button type="button" key={key} aria-pressed={format === key} disabled={!formatCounts.get(key) && format !== key}
                    onClick={() => update({format: format === key ? '' : key})}>
                    {label} <span>{formatCounts.get(key) ?? 0}</span>
                  </button>
                ))}
              </div>
            </Facet>
            <Facet title="Reading time">
              <div className={styles.segmented}>
                {Object.entries(BUDGETS).map(([key, label]) => (
                  <button type="button" key={key || 'any'} aria-pressed={minutes === key} onClick={() => update({minutes: key})}>{label}</button>
                ))}
              </div>
            </Facet>
            <Facet title="Show">
              <div className={styles.segmented}>
                {Object.entries(STATUSES).map(([key, label]) => (
                  <button type="button" key={key} aria-pressed={status === key} onClick={() => update({status: key === 'all' ? '' : key})}>{label}</button>
                ))}
              </div>
            </Facet>
            <Facet title="Learning path stage">
              <select value={stage} onChange={(event) => update({stage: event.target.value})} aria-label="Learning path stage">
                <option value="">Any stage</option>
                {STAGES.filter((s) => docs.some((d) => d.stage === s.id)).map((s) => (
                  <option key={s.id} value={s.id}>{s.number ? `${s.number} · ` : ''}{s.title}</option>
                ))}
              </select>
            </Facet>
            {active.length > 0 && <button type="button" className={styles.clearAll} onClick={clearAll}>Clear all filters</button>}
          </aside>

          <section className={styles.results} aria-labelledby="results-heading">
            <div className={styles.toolbar}>
              <h2 id="results-heading" role="status">
                {results.length ? `${results.length} ${results.length === 1 ? 'note' : 'notes'}` : 'No notes match'}
              </h2>
              <button type="button" className={styles.filterButton} onClick={() => setFiltersOpen(true)}>
                <Icon name="filter" /> Filters{active.length ? ` · ${active.length}` : ''}
              </button>
              <div className={styles.segmented} role="group" aria-label="Group by">
                {Object.entries(GROUPS).map(([key, label]) => (
                  <button type="button" key={key} aria-pressed={group === key} onClick={() => update({group: key})}>{label}</button>
                ))}
              </div>
              <label className={styles.sort}>
                <span className={styles.srOnly}>Sort</span>
                <select value={sort} onChange={(event) => update({sort: event.target.value === 'order' ? '' : event.target.value})}>
                  {Object.entries(SORTS).filter(([key]) => key !== 'updated' || docs.some((d) => d.updatedAt)).map(([key, label]) => (
                    <option key={key} value={key}>{key === 'order' && !words.length ? 'Course order' : label}</option>
                  ))}
                </select>
              </label>
              <button type="button" className={styles.textButton} aria-pressed={compact} onClick={() => update({view: compact ? '' : 'compact'})}>
                {compact ? 'Detailed' : 'Compact'}
              </button>
              <button type="button" className={styles.textButton} onClick={async () => {
                try { await navigator.clipboard.writeText(window.location.href); setCopied('Link copied'); }
                catch { setCopied('Copy the address bar to share'); }
              }}>{copied || 'Share'}</button>
            </div>

            {active.length > 0 && (
              <div className={styles.active}>
                {active.map(([key, label]) => (
                  <button type="button" key={key} onClick={() => update({[key]: ''})} aria-label={`Remove filter ${label}`}>
                    {label} <Icon name="close" />
                  </button>
                ))}
                <button type="button" className={styles.clearLink} onClick={clearAll}>Clear all</button>
              </div>
            )}

            {best && (
              <div className={styles.best}>
                <p className={styles.bestLabel}>Best match</p>
                <ul className={styles.list}>{renderRow(best, true)}</ul>
              </div>
            )}

            {results.length > 0 && group !== 'none' && (
              <>
                {groups.length > 1 && (
                  <nav className={styles.jump} aria-label="Jump to a group">
                    {groups.map((g) => <a key={g.key} href={`#group-${g.key}`}>{g.label} <span>{g.rows.length}</span></a>)}
                  </nav>
                )}
                {groups.map((g) => {
                  const open = openGroups.has(g.key) || groups.length === 1;
                  const visible = open ? g.rows : g.rows.slice(0, PREVIEW);
                  const percent = Math.round((g.read / g.rows.length) * 100);
                  return (
                    <section key={g.key} id={`group-${g.key}`} className={styles.group}>
                      <header className={styles.groupHead}>
                        <h3>{g.label}</h3>
                        <span>{g.rows.length} notes · {g.read} read</span>
                        <span className={styles.bar} role="progressbar" aria-label={`${g.label} progress`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}><span style={{width: `${percent}%`}} /></span>
                      </header>
                      <ul className={styles.list} data-compact={compact}>{visible.map((row) => renderRow(row))}</ul>
                      {g.rows.length > PREVIEW && groups.length > 1 && (
                        <button type="button" className={styles.more} aria-expanded={open} onClick={() => setOpenGroups((current) => {
                          const next = new Set(current);
                          if (next.has(g.key)) next.delete(g.key); else next.add(g.key);
                          return next;
                        })}>
                          {open ? 'Show fewer' : `Show all ${g.rows.length}`}
                        </button>
                      )}
                    </section>
                  );
                })}
              </>
            )}

            {listRows.length > 0 && group === 'none' && (
              <>
                <ul className={styles.list} data-compact={compact}>{listRows.slice(0, shown).map((row) => renderRow(row))}</ul>
                {listRows.length > shown && (
                  <button type="button" className={styles.more} onClick={() => update({page: String(shown / PAGE + 1)}, true)}>
                    Show {Math.min(PAGE, listRows.length - shown)} more · {listRows.length - shown} left
                  </button>
                )}
              </>
            )}

            {!results.length && (
              <div className={styles.empty}>
                <h3>Nothing matches yet</h3>
                <p>Try fewer words, another shelf, or remove a filter.</p>
                <button type="button" className={styles.more} onClick={() => { history.push({pathname: location.pathname, search: ''}); searchRef.current?.focus(); }}>
                  Show the whole library
                </button>
              </div>
            )}
          </section>
        </div>
        {filtersOpen && <button type="button" className={styles.scrim} aria-label="Close filters" onClick={() => setFiltersOpen(false)} />}
      </main>
    </Layout>
  );
}
