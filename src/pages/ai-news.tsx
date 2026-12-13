import Layout from '@theme/Layout';
import type {ReactNode} from 'react';

import AIInnovationHub from '@site/src/components/AIInnovationHub';

import styles from './ai-news.module.css';

export default function AINewsPage(): ReactNode {
  return (
    <Layout title="AI updates" description="What is new in AI: recent papers, trending models, fast-rising open-source tools and videos, checked live from public sources.">
      <main className={styles.page}>
        <AIInnovationHub />
      </main>
    </Layout>
  );
}
