import type {ReactNode} from 'react';

import {AccountProvider} from '@site/src/components/Account/AccountProvider';
import {FloatingToolsProvider} from '@site/src/components/Study/FloatingTools';
import SiteChrome from '@site/src/components/SiteChrome';

/**
 * Docusaurus renders <Root> once, above the router-driven page tree — the right
 * place for chrome that must survive navigation (reading progress, shortcuts).
 */
export default function Root({children}: {children: ReactNode}): ReactNode {
  return (
    <AccountProvider>
      <FloatingToolsProvider>
        <SiteChrome />
        {children}
      </FloatingToolsProvider>
    </AccountProvider>
  );
}
