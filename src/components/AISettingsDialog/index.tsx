import {useCallback, useEffect, useState, type ReactNode} from 'react';

import {
  clearAISettings,
  ASK_AI_PROVIDERS,
  DEFAULT_AI_SETTINGS,
  loadAISettings,
  saveAISettings,
  type AISettings,
  type AskAIProvider,
} from '@site/src/lib/aiSettings';

import {BridgeSetup, BridgeStatus} from './BridgeSetup';
import {useBridge} from './useBridge';
import bridgeStyles from './bridge.module.css';
import styles from './styles.module.css';

type Props = {
  open: boolean;
  onClose: () => void;
  onSave?: (settings: AISettings) => void;
};

type SecretField = {key: keyof AISettings; label: string; placeholder: string; badge?: string; secret?: boolean};

const GEMINI_GROQ: SecretField[] = [
  {key: 'geminiApiKey', label: 'Gemini API key', placeholder: 'AIza…', secret: true},
  {key: 'geminiModel', label: 'Gemini model', placeholder: 'gemini-3.6-flash'},
  {key: 'groqApiKey', label: 'Groq API key', placeholder: 'gsk_…', badge: 'Fallback', secret: true},
  {key: 'groqModel', label: 'Groq model', placeholder: 'openai/gpt-oss-20b'},
];

const DISCOVERY: SecretField[] = [
  {key: 'youtubeApiKey', label: 'YouTube Data API key', placeholder: 'Optional', badge: 'Optional', secret: true},
  {key: 'githubToken', label: 'GitHub fine-grained token', placeholder: 'Optional', secret: true},
];

function Group({title, summary, open, children}: {title: string; summary: string; open?: boolean; children: ReactNode}) {
  return (
    <details className={styles.group} open={open}>
      <summary><strong>{title}</strong><span>{summary}</span></summary>
      <div className={styles.groupBody}>{children}</div>
    </details>
  );
}

export default function AISettingsDialog({open, onClose, onSave}: Props) {
  const [settings, setSettings] = useState<AISettings>(DEFAULT_AI_SETTINGS);
  const [showSecrets, setShowSecrets] = useState(false);

  useEffect(() => {
    if (open) setSettings(loadAISettings());
  }, [open]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const update = useCallback((patch: Partial<AISettings>) => setSettings((current) => ({...current, ...patch})), []);

  const cli = settings.askAIProvider !== 'auto';
  const bridge = useBridge({
    enabled: open && cli,
    url: settings.cliBridgeUrl || DEFAULT_AI_SETTINGS.cliBridgeUrl,
    token: settings.cliBridgeToken,
    onToken: (cliBridgeToken) => update({cliBridgeToken}),
  });

  if (!open) return null;

  const renderField = ({key, label, placeholder, badge, secret}: SecretField) => (
    <label className={styles.field} key={key}>
      <span>{label}{badge && <b>{badge}</b>}</span>
      <input
        type={secret && !showSecrets ? 'password' : 'text'}
        value={String(settings[key])}
        onChange={(event) => update({[key]: event.target.value} as Partial<AISettings>)}
        placeholder={placeholder}
        autoComplete="off"
        spellCheck={false}
      />
    </label>
  );

  return (
    <div className={styles.overlay} role="dialog" aria-modal="true" aria-labelledby="ai-settings-title" onMouseDown={onClose}>
      <section className={styles.dialog} onMouseDown={(event) => event.stopPropagation()}>
        <header className={styles.head}>
          <div>
            <span className={styles.eyebrow}>Ask AI</span>
            <h2 id="ai-settings-title" className={styles.title}>How should AI answer?</h2>
          </div>
          <button type="button" className={styles.close} onClick={onClose} aria-label="Close settings">✕</button>
        </header>

        <div className={styles.body}>
          <fieldset className={styles.providers}>
            <legend>Answer with</legend>
            {ASK_AI_PROVIDERS.map(({value, label, hint}) => (
              <label key={value} className={styles.providerCard} data-active={settings.askAIProvider === value}>
                <input
                  type="radio"
                  name="ask-ai-provider"
                  value={value}
                  checked={settings.askAIProvider === value}
                  onChange={() => update({askAIProvider: value as AskAIProvider})}
                />
                <strong>{label}</strong>
                <span>{hint}</span>
              </label>
            ))}
          </fieldset>

          {cli && (
            <section className={bridgeStyles.card} aria-label="Local bridge">
              <div className={bridgeStyles.cardHead}>
                <strong>Local bridge</strong>
                <BridgeStatus bridge={bridge} provider={settings.askAIProvider as Exclude<AskAIProvider, 'auto'>} />
              </div>
              {bridge.status === 'connected' && bridge.providers?.[settings.askAIProvider as 'codex-cli' | 'claude-cli'] !== false ? (
                <p className={bridgeStyles.done}>
                  The token was filled in for you. Keep the bridge terminal open while you chat.
                  Your question, the page and recent messages go through it to your signed-in CLI; no API key is needed.
                </p>
              ) : (
                <BridgeSetup provider={settings.askAIProvider as Exclude<AskAIProvider, 'auto'>} bridge={bridge} />
              )}
              <details className={styles.advanced}>
                <summary>Address and token</summary>
                <label className={styles.field}>
                  <span>Bridge address</span>
                  <input type="url" value={settings.cliBridgeUrl} onChange={(event) => update({cliBridgeUrl: event.target.value})} placeholder={DEFAULT_AI_SETTINGS.cliBridgeUrl} spellCheck={false} />
                </label>
                <label className={styles.field}>
                  <span>Bridge token <b>Auto</b></span>
                  <input
                    type={showSecrets ? 'text' : 'password'}
                    value={settings.cliBridgeToken}
                    onChange={(event) => update({cliBridgeToken: event.target.value})}
                    autoComplete="off"
                    spellCheck={false}
                    placeholder="Filled in when the bridge is running"
                  />
                </label>
                <p className={styles.hint}>Every bridge restart makes a new token. This page picks it up again by itself; paste one here only if you changed the address.</p>
              </details>
            </section>
          )}

          <Group title="Gemini and Groq keys" summary={cli ? 'Not used while a CLI is selected' : 'Used for answers and the AI news editor'} open={!cli}>
            <div className={styles.notice}>
              Keys go straight from this browser to their provider and never to this site. Any key used in frontend code can be inspected, so use restricted, low-quota keys.
            </div>
            {GEMINI_GROQ.map(renderField)}
            <p className={styles.hint}>If Gemini is missing or fails, the tutor and news editor retry with Groq automatically.</p>
          </Group>

          <Group title="Discovery keys" summary="Optional, for search and rate limits">
            <p className={styles.hint}>Everything works without these. A YouTube key gives Google's official search; a GitHub token raises rate limits.</p>
            {DISCOVERY.map(renderField)}
          </Group>

          <div className={styles.checks}>
            <label><input type="checkbox" checked={showSecrets} onChange={(event) => setShowSecrets(event.target.checked)} /> Show keys</label>
            <label><input type="checkbox" checked={settings.remember} onChange={(event) => update({remember: event.target.checked})} /> Remember on this device</label>
          </div>
          <p className={styles.storageHint}>
            {settings.remember ? 'Saved in localStorage until you clear it.' : 'Saved in sessionStorage and cleared when the browser session ends.'}
          </p>
        </div>

        <footer className={styles.actions}>
          <button
            type="button"
            className={styles.clear}
            onClick={() => {
              clearAISettings();
              setSettings(DEFAULT_AI_SETTINGS);
              onSave?.(DEFAULT_AI_SETTINGS);
            }}>
            Reset settings
          </button>
          <div className={styles.actionRight}>
            <button type="button" className={styles.cancel} onClick={onClose}>Cancel</button>
            <button
              type="button"
              className={styles.save}
              onClick={() => {
                const cleaned = {
                  ...settings,
                  cliBridgeUrl: settings.cliBridgeUrl.trim() || DEFAULT_AI_SETTINGS.cliBridgeUrl,
                  cliBridgeToken: settings.cliBridgeToken.trim(),
                  geminiApiKey: settings.geminiApiKey.trim(),
                  geminiModel: settings.geminiModel.trim() || DEFAULT_AI_SETTINGS.geminiModel,
                  groqApiKey: settings.groqApiKey.trim(),
                  groqModel: settings.groqModel.trim() || DEFAULT_AI_SETTINGS.groqModel,
                  youtubeApiKey: settings.youtubeApiKey.trim(),
                  githubToken: settings.githubToken.trim(),
                };
                saveAISettings(cleaned);
                onSave?.(cleaned);
                onClose();
              }}>
              Save settings
            </button>
          </div>
        </footer>
      </section>
    </div>
  );
}
