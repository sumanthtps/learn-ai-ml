import {useState} from 'react';

import type {AskAIProvider} from '@site/src/lib/aiSettings';

import type {BridgeState} from './useBridge';
import styles from './bridge.module.css';

type CLIProvider = Exclude<AskAIProvider, 'auto'>;

const NAMES: Record<CLIProvider, string> = {'codex-cli': 'Codex CLI', 'claude-cli': 'Claude Code'};
const LOGIN: Record<CLIProvider, string> = {'codex-cli': 'codex login', 'claude-cli': 'claude auth login'};

export function BridgeStatus({bridge, provider}: {bridge: BridgeState; provider: CLIProvider}) {
  const installed = bridge.providers?.[provider];
  let status: string = bridge.status;
  let label = 'Looking for the bridge…';
  if (bridge.status === 'connected') {
    status = installed === false ? 'warn' : 'connected';
    label = installed === false ? `Connected · ${NAMES[provider]} not found` : 'Connected';
  } else if (bridge.status === 'offline') {
    label = 'Bridge off';
  }
  return (
    <span className={styles.statusGroup}>
      <span className={styles.pill} data-status={status} role="status" title={bridge.error}>{label}</span>
      {bridge.status === 'offline' && (
        <button type="button" className={styles.retry} onClick={bridge.retry}>Retry</button>
      )}
    </span>
  );
}

function Command({text}: {text: string}) {
  const [copied, setCopied] = useState(false);
  return (
    <span className={styles.command}>
      <code>{text}</code>
      <button
        type="button"
        className={styles.copy}
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(text);
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1500);
          } catch {
            setCopied(false);
          }
        }}>
        {copied ? 'Copied' : 'Copy'}
      </button>
    </span>
  );
}

export function BridgeSetup({provider, bridge}: {provider: CLIProvider; bridge: BridgeState}) {
  const missing = bridge.status === 'connected' && bridge.providers?.[provider] === false;
  return (
    <ol className={styles.steps}>
      <li>
        <span>
          {missing ? `The bridge is running, but ${NAMES[provider]} is not on its PATH. Install it, then sign in once:` : `Sign in to ${NAMES[provider]} once:`}
          <Command text={LOGIN[provider]} />
        </span>
      </li>
      <li>
        <span>
          In the site project folder, start the bridge and leave that terminal open:
          <Command text="npm run ai:bridge" />
        </span>
      </li>
      <li>
        <span>
          This page finds the bridge on its own and fills in the token. Nothing to paste.
          {bridge.error && bridge.status === 'offline' && !bridge.error.startsWith('Cannot reach') && (
            <em className={styles.reason}>{bridge.error}</em>
          )}
        </span>
      </li>
    </ol>
  );
}
