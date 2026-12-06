import Link from '@docusaurus/Link';
import {useMemo, useState} from 'react';
import {useDocsIndex} from '@site/src/lib/docsIndex';
import {useReadDocs} from '@site/src/lib/progress';
import {useStudy} from '@site/src/lib/study';

export default function ChapterLinks({path}: {path: string}) {
  const [open, setOpen] = useState(false);
  const docs = useDocsIndex();
  const read = useReadDocs();
  const {queue} = useStudy();
  const next = queue.find(
    (p) => p !== path && !read[p] && docs.some((d) => d.permalink === p),
  );
  const related = useMemo(() => {
    if (!open) return [];
    const chapter = docs.find((d) => d.permalink === path);
    if (!chapter) return [];
    const tags = new Set(chapter.tags);
    return docs
      .filter((d) => d.permalink !== path && !read[d.permalink])
      .map((doc) => ({doc, shared: doc.tags.filter((t) => tags.has(t))}))
      .filter((match) => match.shared.length)
      .sort(
        (a, b) =>
          b.shared.length - a.shared.length ||
          (a.doc.order ?? Infinity) - (b.doc.order ?? Infinity),
      )
      .slice(0, 3);
  }, [docs, open, path, read]);
  return (
    <details
      className="study-panel study-tools"
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary>Keep studying</summary>
      {next && (
        <p>
          Next in your queue ·{' '}
          <Link to={next}>{docs.find((d) => d.permalink === next)?.title}</Link>
        </p>
      )}
      {open && !next && !related.length && (
        <Link to="/explore?status=unread">
          Find an unread chapter in the library
        </Link>
      )}
      {!!related.length && (
        <>
          <h3>Related unread notes</h3>
          <ul>
            {related.map(({doc, shared}) => (
              <li key={doc.permalink}>
                <Link to={doc.permalink}>{doc.title}</Link> ·{' '}
                {shared.slice(0, 2).join(', ')}
              </li>
            ))}
          </ul>
        </>
      )}
    </details>
  );
}
