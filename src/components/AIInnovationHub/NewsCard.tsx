import type {Discovery} from './types';
import styles from './styles.module.css';

const LABELS = {papers: 'Paper', models: 'Model', tools: 'Tool', videos: 'Video'};

function formatDate(value: string) {
  if (!value) return '';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleDateString(undefined, {day: 'numeric', month: 'short'});
}

export default function NewsCard({item}: {item: Discovery}) {
  const date = item.sharedAt && !item.publishedAt ? `Shared ${formatDate(item.sharedAt)}` : formatDate(item.publishedAt);
  const extras = item.useCases.length > 0 || item.prerequisites.length > 0 || item.projectIdeas.length > 0;
  return (
    <article className={styles.card} data-category={item.category}>
      {item.image && (
        <a href={item.url} target="_blank" rel="noreferrer" className={styles.thumb} tabIndex={-1} aria-hidden="true">
          <img src={item.image} alt="" loading="lazy" />
        </a>
      )}
      <div className={styles.cardBody}>
        <div className={styles.cardMeta}>
          <span className={styles.type}>{LABELS[item.category]}</span>
          {item.fresh && <span className={styles.fresh}>New</span>}
          <span className={styles.source}>{item.source}{date ? ` · ${date}` : ''}</span>
        </div>
        <h3><a href={item.url} target="_blank" rel="noreferrer">{item.title}</a></h3>
        {item.authors && item.authors.length > 0 && <p className={styles.authors}>{item.authors.join(', ')}</p>}
        <p className={styles.explanation}>{item.simpleExplanation}</p>
        {item.whyImportant && <p className={styles.why}><strong>Why it matters.</strong> {item.whyImportant}</p>}
        {extras && (
          <details className={styles.more}>
            <summary>Use it and learn more</summary>
            {item.useCases.length > 0 && <p><b>Useful for</b> {item.useCases.join(' · ')}</p>}
            {item.prerequisites.length > 0 && <p><b>Know first</b> {item.prerequisites.join(' · ')}</p>}
            {item.projectIdeas.length > 0 && <p><b>Try building</b> {item.projectIdeas.join(' · ')}</p>}
          </details>
        )}
        <footer className={styles.cardFoot}>
          <span className={styles.metrics}>{item.metrics?.slice(0, 2).join(' · ')}</span>
          <a href={item.url} target="_blank" rel="noreferrer">Open <span aria-hidden="true">↗</span></a>
        </footer>
      </div>
    </article>
  );
}
