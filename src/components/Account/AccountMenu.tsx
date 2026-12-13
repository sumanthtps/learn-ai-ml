import {useEffect, useRef, useState} from 'react';

import {useAccount} from './AccountProvider';
import styles from './styles.module.css';

function since(at?: number) {
  if (!at) return 'not yet';
  const seconds = Math.round((Date.now() - at) / 1000);
  if (seconds < 60) return 'just now';
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? `${minutes} min ago` : `${Math.round(minutes / 60)} h ago`;
}

function GoogleMark() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
      <path fill="#4285F4" d="M23.5 12.3c0-.8-.1-1.6-.2-2.3H12v4.4h6.5a5.6 5.6 0 0 1-2.4 3.6v3h3.9c2.2-2.1 3.5-5.1 3.5-8.7Z" />
      <path fill="#34A853" d="M12 24c3.2 0 6-1.1 8-2.9l-3.9-3a7.2 7.2 0 0 1-10.7-3.8H1.4v3.1A12 12 0 0 0 12 24Z" />
      <path fill="#FBBC05" d="M5.4 14.3a7.2 7.2 0 0 1 0-4.6V6.6h-4a12 12 0 0 0 0 10.8l4-3.1Z" />
      <path fill="#EA4335" d="M12 4.8c1.8 0 3.3.6 4.6 1.8l3.4-3.4A12 12 0 0 0 1.4 6.6l4 3.1A7.2 7.2 0 0 1 12 4.8Z" />
    </svg>
  );
}

export default function AccountMenu() {
  const {status, user, sync, signIn, signOut, syncNow, deleteCloudData} = useAccount();
  const [open, setOpen] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [busy, setBusy] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return undefined;
    const onPointer = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { setOpen(false); buttonRef.current?.focus(); }
    };
    document.addEventListener('pointerdown', onPointer);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onPointer);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  useEffect(() => { if (!open) setConfirmDelete(false); }, [open]);

  if (status === 'unavailable') return null;

  const signedIn = status === 'signed-in' && user;
  const initial = (user?.name || user?.email || '?').trim().charAt(0).toUpperCase();
  const run = (action: () => Promise<void>) => async () => {
    setBusy(true);
    try { await action(); } finally { setBusy(false); }
  };

  return (
    <div className={styles.root} ref={rootRef}>
      <button
        ref={buttonRef}
        type="button"
        className={styles.trigger}
        data-signed-in={Boolean(signedIn)}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={signedIn ? `Account: ${user.email}` : 'Browsing as a guest. Sign in options'}
        onClick={() => setOpen((current) => !current)}>
        {signedIn ? (
          user.avatar
            ? <img src={user.avatar} alt="" width={26} height={26} referrerPolicy="no-referrer" className={styles.avatar} />
            : <span className={styles.initial} aria-hidden="true">{initial}</span>
        ) : status === 'loading' ? <span className={styles.label}>Signing in…</span> : <span className={styles.label}>Guest</span>}
        {signedIn && sync.state === 'error' && <span className={styles.alert} aria-hidden="true" />}
      </button>

      {open && (
        <div className={styles.panel} role="dialog" aria-label="Account">
          {signedIn ? (
            <>
              <div className={styles.who}>
                <strong>{user.name}</strong>
                <span>{user.email}</span>
              </div>
              <p className={styles.status} role="status">
                {sync.state === 'syncing' ? 'Saving to your account…'
                  : sync.state === 'error' ? sync.error
                    : `Notes and progress saved ${since(sync.at)}.`}
              </p>
              <button type="button" className={styles.item} disabled={busy || sync.state === 'syncing'} onClick={run(syncNow)}>Sync now</button>
              <button type="button" className={styles.item} disabled={busy} onClick={run(signOut)}>Sign out</button>
              <p className={styles.fine}>Signing out keeps a copy in this browser.</p>
              {confirmDelete ? (
                <div className={styles.danger}>
                  <p>Delete the notes and progress saved to your account? This browser keeps its copy. This cannot be undone.</p>
                  <div>
                    <button type="button" onClick={() => setConfirmDelete(false)}>Cancel</button>
                    <button type="button" className={styles.deleteButton} disabled={busy} onClick={run(async () => { await deleteCloudData(); await signOut(); setOpen(false); })}>Delete and sign out</button>
                  </div>
                </div>
              ) : (
                <button type="button" className={styles.linkDanger} onClick={() => setConfirmDelete(true)}>Delete my saved data</button>
              )}
            </>
          ) : (
            <>
              <h2 className={styles.title}>You’re reading as a guest</h2>
              <p className={styles.copy}>Your notes, queue and progress stay in this browser. Sign in to keep them across devices.</p>
              <button type="button" className={styles.google} disabled={busy || status === 'loading'} onClick={run(signIn)}>
                <GoogleMark /> Continue with Google
              </button>
              <button type="button" className={styles.item} onClick={() => setOpen(false)}>Keep reading as a guest</button>
              <p className={styles.fine}>Signing in adds what this browser has to your account. API keys and AI settings never leave this device.</p>
              {sync.state === 'error' && <p className={styles.error} role="alert">{sync.error}</p>}
            </>
          )}
        </div>
      )}
    </div>
  );
}
