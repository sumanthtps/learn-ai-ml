import {useCallback, useEffect, useRef, useState} from 'react';

import {pairBridge, type BridgeProviders} from '@site/src/lib/askAI';

export type BridgeStatus = 'idle' | 'checking' | 'connected' | 'offline';

export type BridgeState = {
  status: BridgeStatus;
  providers?: BridgeProviders;
  error?: string;
  retry: () => void;
};

type Options = {
  enabled: boolean;
  url: string;
  token: string;
  onToken: (token: string) => void;
};

const OFFLINE_POLL_MS = 3_000;
const CONNECTED_POLL_MS = 20_000;

export function useBridge({enabled, url, token, onToken}: Options): BridgeState {
  const [state, setState] = useState<Omit<BridgeState, 'retry'>>({status: 'idle'});
  const [attempt, setAttempt] = useState(0);
  const tokenRef = useRef(token);
  const onTokenRef = useRef(onToken);
  tokenRef.current = token;
  onTokenRef.current = onToken;

  useEffect(() => {
    if (!enabled) {
      setState({status: 'idle'});
      return undefined;
    }
    const controller = new AbortController();
    let timer: number | undefined;

    const check = async () => {
      setState((current) => current.status === 'connected' ? current : {status: 'checking'});
      let delay = OFFLINE_POLL_MS;
      try {
        const pairing = await pairBridge(url.trim(), controller.signal);
        if (controller.signal.aborted) return;
        if (pairing.token !== tokenRef.current.trim()) onTokenRef.current(pairing.token);
        setState({status: 'connected', providers: pairing.providers});
        delay = CONNECTED_POLL_MS;
      } catch (error) {
        if (controller.signal.aborted) return;
        setState({status: 'offline', error: (error as Error).message});
      }
      timer = window.setTimeout(check, delay);
    };

    timer = window.setTimeout(check, 200);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [enabled, url, attempt]);

  useEffect(() => {
    if (!enabled) return undefined;
    const onFocus = () => setAttempt((current) => current + 1);
    window.addEventListener('focus', onFocus);
    return () => window.removeEventListener('focus', onFocus);
  }, [enabled]);

  const retry = useCallback(() => setAttempt((current) => current + 1), []);
  return {...state, retry};
}
