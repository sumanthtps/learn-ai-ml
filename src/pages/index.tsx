import Link from '@docusaurus/Link';
import Layout from '@theme/Layout';
import {useState} from 'react';
import {useLastVisited} from '@site/src/lib/progress';
import DensityFigure from '@site/src/components/Study/DensityFigure';
import {MAIN_STAGES} from '@site/src/data/learningPath';
import {useDocsIndex, useSectionCounts} from '@site/src/lib/docsIndex';
import {
  BrainIcon,
  CodeIcon,
  SigmaIcon,
  LayersIcon,
  BoltIcon,
  ChatIcon,
  BoxIcon,
  ChartIcon,
  SparkIcon,
} from '@site/src/components/Icons';
import styles from './index.module.css';

const collections = [
  {
    key: 'stats',
    title: 'Statistics & probability',
    group: 'Foundations',
    text: 'Measure uncertainty and make sense of data.',
    Icon: SigmaIcon,
  },
  {
    key: 'ml',
    title: 'Machine learning',
    group: 'Foundations',
    text: 'Fit models, test predictions and explain errors.',
    Icon: ChartIcon,
  },
  {
    key: 'dnn',
    title: 'Deep learning',
    group: 'Foundations',
    text: 'Build neural networks from the first gradient.',
    Icon: BrainIcon,
  },
  {
    key: 'code',
    title: 'Code tracks',
    group: 'Practice',
    text: 'Work through Python, PyTorch and the data stack.',
    Icon: CodeIcon,
  },
  {
    key: 'cheatsheets',
    title: 'Cheatsheets',
    group: 'Practice',
    text: 'Look up a command, formula or library call.',
    Icon: BoltIcon,
  },
  {
    key: 'interviews',
    title: 'Interview prep',
    group: 'Practice',
    text: 'Practise explaining engineering decisions.',
    Icon: ChatIcon,
  },
  {
    key: 'research-papers',
    title: 'Research papers',
    group: 'Engineering',
    text: 'Recreate the ideas behind published results.',
    Icon: LayersIcon,
  },
  {
    key: 'scaler',
    title: 'Engineering & systems',
    group: 'Engineering',
    text: 'Study algorithms and the systems that run them.',
    Icon: BoxIcon,
  },
  {
    key: 'genai',
    title: 'Generative AI',
    group: 'Engineering',
    text: 'Build applications with language models.',
    Icon: SparkIcon,
  },
];

export default function Home() {
  const docs = useDocsIndex();
  const counts = useSectionCounts();
  const last = useLastVisited();
  const resume =
    last &&
    docs.find((doc) => doc.permalink === last.permalink.replace(/\/+$/, ''));
  const [group, setGroup] = useState('Foundations');
  return (
    <Layout
      title="AI & ML field notes"
      description="Explore AI and machine learning with interactive experiments, worked examples and a structured learning path."
    >
      <main className={styles.home}>
        <header className={styles.hero}>
          <div className={styles.heroInner}>
            <div className={styles.copy}>
              <p className={styles.eyebrow}>
                <span className={styles.rule} /> The learning library
              </p>
              <h1>
                Learn AI by
                <br />
                <em>experiment.</em>
              </h1>
              <p className={styles.intro}>
                Work through the maths, change a parameter and see what happens.
                Field notes and hands-on labs for learning machine intelligence.
              </p>
              <div className={styles.actions}>
                <Link
                  className={styles.primary}
                  to={resume?.permalink ?? '/path'}
                  title={resume?.title}
                >
                  {resume ? 'Continue reading' : 'Start the learning path'}
                </Link>
                <Link className={styles.secondary} to="/explore">
                  Explore the library
                </Link>
              </div>
            </div>
            <DensityFigure />
          </div>
        </header>
        <nav className={styles.stats} aria-label="Browse the library">
          {[
            [docs.length, 'Field notes', '/explore'],
            [
              docs.filter((d) => d.formats.includes('lab')).length,
              'Notes with labs',
              '/explore?format=lab',
            ],
            [MAIN_STAGES.length, 'Path stages', '/path'],
            [
              docs.filter((d) => d.formats.includes('project')).length,
              'Project notes',
              '/explore?format=project',
            ],
          ].map(([n, label, to]) => (
            <Link key={to} to={String(to)}>
              <strong>{n}</strong>
              <span>{label}</span>
            </Link>
          ))}
        </nav>
        <section className={styles.directory}>
          <div className={styles.sectionHead}>
            <div>
              <p className={styles.eyebrow}>Subject index</p>
              <h2>Choose a collection</h2>
            </div>
            <Link to="/explore">Browse all topics</Link>
          </div>
          <div
            className={styles.groups}
            role="group"
            aria-label="Collection group"
          >
            {['Foundations', 'Practice', 'Engineering'].map((g) => (
              <button
                key={g}
                aria-pressed={group === g}
                onClick={() => setGroup(g)}
              >
                {g}
              </button>
            ))}
          </div>
          <div className={styles.cards}>
            {collections
              .filter((c) => c.group === group)
              .map(({key, title, text, Icon}, i) => (
                <Link
                  className={styles.card}
                  key={key}
                  to={`/explore?topic=${key}`}
                >
                  <div className={styles.cardTop}>
                    <span className={styles.icon} data-colour={i}>
                      <Icon />
                    </span>
                    <span>{counts.get(key) ?? 0} notes</span>
                  </div>
                  <h3>{title}</h3>
                  <p>{text}</p>
                </Link>
              ))}
          </div>
        </section>
        <section className={styles.workspace}>
          <div>
            <h2>Your study desk</h2>
            <p>
              Line up your next reads, keep chapter notes and revisit your
              recall cards.
            </p>
          </div>
          <Link className={styles.primary} to="/desk">
            Open study desk
          </Link>
        </section>
      </main>
    </Layout>
  );
}
