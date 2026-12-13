import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import type {SupabaseClient, User} from '@supabase/supabase-js';
import {createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode} from 'react';

import {deleteCloudState, localSnapshot, syncOnce, type CloudClient} from '@site/src/lib/cloud/sync';

export type AccountStatus = 'unavailable' | 'guest' | 'loading' | 'signed-in';
export type SyncState = {state: 'idle' | 'syncing' | 'error'; at?: number; error?: string};
export type AccountUser = {id: string; email: string; name: string; avatar?: string};

type AccountContext = {
  status: AccountStatus;
  user: AccountUser | null;
  sync: SyncState;
  signIn: () => Promise<void>;
  signOut: () => Promise<void>;
  syncNow: () => Promise<void>;
  deleteCloudData: () => Promise<void>;
};

const SESSION_KEY = 'learn-ai-ml:auth';
const LOCAL_CHECK_MS = 15_000;
const REMOTE_CHECK_MS = 120_000;

const Context = createContext<AccountContext | null>(null);

let clientPromise: Promise<SupabaseClient> | null = null;

function loadClient(url: string, key: string): Promise<SupabaseClient> {
  clientPromise ??= import('@supabase/supabase-js').then(({createClient}) => createClient(url, key, {
    auth: {flowType: 'pkce', persistSession: true, autoRefreshToken: true, detectSessionInUrl: true, storageKey: SESSION_KEY},
  }));
  return clientPromise;
}

function hasStoredSession(): boolean {
  try {
    return Object.keys(window.localStorage).some((key) => key.startsWith(SESSION_KEY));
  } catch {
    return false;
  }
}

function returningFromGoogle(): boolean {
  const params = new URLSearchParams(window.location.search);
  return params.has('code') || params.has('error_description');
}

function cleanAuthParams() {
  const url = new URL(window.location.href);
  if (!['code', 'error', 'error_code', 'error_description', 'state'].some((name) => url.searchParams.has(name))) return;
  for (const name of ['code', 'error', 'error_code', 'error_description', 'state']) url.searchParams.delete(name);
  window.history.replaceState(window.history.state, '', url.toString());
}

function toUser(user: User): AccountUser {
  const meta = user.user_metadata ?? {};
  return {
    id: user.id,
    email: user.email ?? '',
    name: String(meta.full_name ?? meta.name ?? user.email ?? 'Signed in'),
    avatar: typeof meta.avatar_url === 'string' ? meta.avatar_url : undefined,
  };
}

function announceStorageChange() {
  window.dispatchEvent(new StorageEvent('storage', {key: null}));
}

export function AccountProvider({children}: {children: ReactNode}) {
  const {siteConfig} = useDocusaurusContext();
  const url = String(siteConfig.customFields?.supabaseUrl ?? '');
  const key = String(siteConfig.customFields?.supabaseAnonKey ?? '');
  const configured = Boolean(url && key);

  const [status, setStatus] = useState<AccountStatus>(configured ? 'guest' : 'unavailable');
  const [user, setUser] = useState<AccountUser | null>(null);
  const [sync, setSync] = useState<SyncState>({state: 'idle'});
  const clientRef = useRef<SupabaseClient | null>(null);
  const runningRef = useRef<Promise<void> | null>(null);
  const snapshotRef = useRef('');

  const runSync = useCallback(async () => {
    const client = clientRef.current;
    if (!client || !user) return;
    if (runningRef.current) return runningRef.current;
    setSync((current) => ({...current, state: 'syncing'}));
    runningRef.current = syncOnce(client as unknown as CloudClient, user.id, window.localStorage, announceStorageChange)
      .then(() => {
        snapshotRef.current = localSnapshot(window.localStorage);
        setSync({state: 'idle', at: Date.now()});
      })
      .catch((error: Error) => setSync((current) => ({...current, state: 'error', error: error.message})))
      .finally(() => { runningRef.current = null; });
    return runningRef.current;
  }, [user]);

  const connect = useCallback(async () => {
    const client = await loadClient(url, key);
    clientRef.current = client;
    const {data, error} = await client.auth.getSession();
    cleanAuthParams();
    if (error) setSync({state: 'error', error: error.message});
    const sessionUser = data.session?.user;
    setUser(sessionUser ? toUser(sessionUser) : null);
    setStatus(sessionUser ? 'signed-in' : 'guest');
    client.auth.onAuthStateChange((_event, session) => {
      setUser(session?.user ? toUser(session.user) : null);
      setStatus(session?.user ? 'signed-in' : 'guest');
    });
    return client;
  }, [url, key]);

  useEffect(() => {
    if (!configured || !(hasStoredSession() || returningFromGoogle())) return;
    setStatus('loading');
    connect().catch((error: Error) => {
      setStatus('guest');
      setSync({state: 'error', error: error.message});
    });
  }, [configured, connect]);

  useEffect(() => {
    if (status !== 'signed-in' || !user) return undefined;
    void runSync();
    const local = window.setInterval(() => {
      if (document.visibilityState === 'visible' && localSnapshot(window.localStorage) !== snapshotRef.current) void runSync();
    }, LOCAL_CHECK_MS);
    const remote = window.setInterval(() => {
      if (document.visibilityState === 'visible') void runSync();
    }, REMOTE_CHECK_MS);
    const onFocus = () => void runSync();
    const onHide = () => {
      if (document.visibilityState === 'hidden' && localSnapshot(window.localStorage) !== snapshotRef.current) void runSync();
    };
    window.addEventListener('focus', onFocus);
    document.addEventListener('visibilitychange', onHide);
    return () => {
      window.clearInterval(local);
      window.clearInterval(remote);
      window.removeEventListener('focus', onFocus);
      document.removeEventListener('visibilitychange', onHide);
    };
  }, [status, user, runSync]);

  const value = useMemo<AccountContext>(() => ({
    status,
    user,
    sync,
    async signIn() {
      if (!configured) return;
      const client = clientRef.current ?? await connect();
      const redirectTo = `${window.location.origin}${window.location.pathname}`;
      const {error} = await client.auth.signInWithOAuth({provider: 'google', options: {redirectTo}});
      if (error) setSync({state: 'error', error: error.message});
    },
    async signOut() {
      await runSync().catch(() => undefined);
      await clientRef.current?.auth.signOut({scope: 'local'});
      setUser(null);
      setStatus('guest');
      setSync({state: 'idle'});
    },
    syncNow: runSync,
    async deleteCloudData() {
      if (!clientRef.current || !user) return;
      await deleteCloudState(clientRef.current as unknown as CloudClient, user.id, window.localStorage);
      setSync({state: 'idle', at: Date.now()});
    },
  }), [status, user, sync, configured, connect, runSync]);

  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export function useAccount(): AccountContext {
  const context = useContext(Context);
  if (!context) throw new Error('useAccount must be used inside AccountProvider.');
  return context;
}
