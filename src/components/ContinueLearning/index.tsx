import Link from '@docusaurus/Link';
import {useHistory} from '@docusaurus/router';
import {useDocsIndex} from '@site/src/lib/docsIndex';
import {clearRead, useLastVisited, useReadDocs} from '@site/src/lib/progress';

export default function ContinueLearning() {
  const docs = useDocsIndex();
  const history = useHistory();
  const read = useReadDocs();
  const last = useLastVisited();
  const resume =
    last &&
    docs.find((doc) => doc.permalink === last.permalink.replace(/\/+$/, ''));
  const completed = docs
    .filter((doc) => read[doc.permalink])
    .sort((a, b) => read[b.permalink] - read[a.permalink]);
  const recent = docs
    .filter((doc) => doc.updatedAt)
    .sort((a, b) => b.updatedAt! - a.updatedAt!)
    .slice(0, 5);
  const unread = docs.filter((doc) => !read[doc.permalink]);
  const pool = unread.length ? unread : docs;
  return (
    <section className="study-panel">
      <h2>Reading history</h2>
      {resume && (
        <p>
          Continue reading <Link to={resume.permalink}>{resume.title}</Link>
        </p>
      )}
      <p>
        {completed.length} of {docs.length} notes completed
      </p>
      <progress
        aria-label="Library completion"
        value={completed.length}
        max={docs.length || 1}
      />
      {completed.length > 0 && (
        <>
          <h3>Recently completed</h3>
          <ul>
            {completed.slice(0, 5).map((doc) => (
              <li key={doc.id}>
                <Link to={doc.permalink}>{doc.title}</Link>
              </li>
            ))}
          </ul>
        </>
      )}
      {recent.length > 0 && (
        <>
          <h3>Recently updated</h3>
          <ul>
            {recent.map((doc) => (
              <li key={doc.id}>
                <Link to={doc.permalink}>{doc.title}</Link>
              </li>
            ))}
          </ul>
        </>
      )}
      <div className="study-actions">
        <Link to="/explore?status=read">View completed notes</Link>
        <button
          className="study-link"
          disabled={!pool.length}
          onClick={() =>
            history.push(
              pool[Math.floor(Math.random() * pool.length)].permalink,
            )
          }
        >
          Surprise me
        </button>
      </div>
      {completed.length > 0 && (
        <details>
          <summary>Manage reading progress</summary>
          <button
            className="study-action"
            onClick={() => {
              if (window.confirm('Clear all reading progress in this browser?'))
                clearRead();
            }}
          >
            Reset reading progress
          </button>
        </details>
      )}
    </section>
  );
}
