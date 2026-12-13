import {reconcile, stableStringify, SYNCED_KEYS, type SyncedKey} from './merge';

export const TABLE = 'learner_state';

type Row = {key: string; value: unknown};
type Result<T> = PromiseLike<{data: T | null; error: {message: string} | null}>;

export type CloudTable = {
  select(columns: string): {eq(column: string, value: string): Result<Row[]>};
  upsert(rows: (Row & {user_id: string})[], options: {onConflict: string}): Result<unknown>;
  delete(): {eq(column: string, value: string): Result<unknown>};
};

export type CloudClient = {from(table: string): CloudTable};

type Store = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;

export function baseKey(userId: string) {
  return `learn-ai-ml:cloud:base:${userId}`;
}

function parse(raw: string | null): unknown {
  if (raw === null) return undefined;
  try {
    const value = JSON.parse(raw);
    return value === null ? undefined : value;
  } catch {
    return undefined;
  }
}

export function localSnapshot(storage: Store): string {
  return stableStringify(SYNCED_KEYS.map((key) => parse(storage.getItem(key)) ?? null));
}

export type SyncReport = {pulled: SyncedKey[]; pushed: SyncedKey[]};

export async function syncOnce(
  client: CloudClient,
  userId: string,
  storage: Store,
  onPulled: () => void = () => {},
): Promise<SyncReport> {
  const {data, error} = await client.from(TABLE).select('key,value').eq('user_id', userId);
  if (error) throw new Error(`Could not load your saved progress: ${error.message}`);

  const remote = new Map((data ?? []).map((row) => [row.key, row.value]));
  const savedBase = parse(storage.getItem(baseKey(userId)));
  const base = savedBase && typeof savedBase === 'object' ? savedBase as Record<string, unknown> : {};
  const nextBase: Record<string, unknown> = {};
  const rows: (Row & {user_id: string})[] = [];
  const report: SyncReport = {pulled: [], pushed: []};

  for (const key of SYNCED_KEYS) {
    const decision = reconcile(key, base[key], parse(storage.getItem(key)), remote.get(key));
    if (decision.pull && decision.value !== undefined) {
      storage.setItem(key, JSON.stringify(decision.value));
      report.pulled.push(key);
    }
    if (decision.push && decision.value !== undefined) {
      rows.push({user_id: userId, key, value: decision.value});
      report.pushed.push(key);
    }
    if (decision.value !== undefined) nextBase[key] = decision.value;
  }

  if (report.pulled.length) onPulled();
  if (rows.length) {
    const {error: saveError} = await client.from(TABLE).upsert(rows, {onConflict: 'user_id,key'});
    if (saveError) throw new Error(`Could not save your progress: ${saveError.message}`);
  }
  storage.setItem(baseKey(userId), JSON.stringify(nextBase));
  return report;
}

export async function deleteCloudState(client: CloudClient, userId: string, storage: Store) {
  const {error} = await client.from(TABLE).delete().eq('user_id', userId);
  if (error) throw new Error(`Could not delete your saved data: ${error.message}`);
  storage.removeItem(baseKey(userId));
}
