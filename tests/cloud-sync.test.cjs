const {test, after} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const ts = require('typescript');

const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'cloud-sync-tests-'));
for (const name of ['merge', 'sync']) {
  const source = fs.readFileSync(path.join(__dirname, '../src/lib/cloud', `${name}.ts`), 'utf8');
  fs.writeFileSync(path.join(temp, `${name}.js`), ts.transpileModule(source, {
    compilerOptions: {module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022},
  }).outputText);
}
after(() => fs.rmSync(temp, {recursive: true, force: true}));
const {SYNCED_KEYS, reconcile, mergeValues, same} = require(path.join(temp, 'merge.js'));
const {syncOnce, deleteCloudState, baseKey, localSnapshot} = require(path.join(temp, 'sync.js'));

const READ = 'learn-ai-ml:read';
const STUDY = 'learn-ai-ml:study:v1';
const study = (patch = {}) => ({version: 1, queue: [], notes: {}, cards: [], dailyGoal: 2, ...patch});

function memoryStorage(initial = {}) {
  const data = new Map(Object.entries(initial));
  return {data, getItem: key => data.get(key) ?? null, setItem: (key, value) => data.set(key, String(value)), removeItem: key => data.delete(key)};
}

function fakeClient(rows = []) {
  const table = new Map(rows.map(row => [row.key, row.value]));
  const calls = {upserts: [], deletes: 0};
  const client = {
    table, calls,
    failSelect: null, failUpsert: null,
    from(name) {
      assert.equal(name, 'learner_state');
      return {
        select: () => ({eq: async (column, id) => {
          assert.deepEqual([column, id], ['user_id', 'user-1']);
          return client.failSelect ? {data: null, error: {message: client.failSelect}} : {data: [...table].map(([key, value]) => ({key, value})), error: null};
        }}),
        upsert: async (upserted, options) => {
          assert.equal(options.onConflict, 'user_id,key');
          if (client.failUpsert) return {data: null, error: {message: client.failUpsert}};
          calls.upserts.push(upserted);
          for (const row of upserted) { assert.equal(row.user_id, 'user-1'); table.set(row.key, row.value); }
          return {data: null, error: null};
        },
        delete: () => ({eq: async () => { calls.deletes++; table.clear(); return {data: null, error: null}; }}),
      };
    },
  };
  return client;
}

test('the database allows exactly the synced keys and never AI settings', () => {
  const sql = fs.readFileSync(path.join(__dirname, '../supabase/migrations/20261206000000_learner_state.sql'), 'utf8');
  const listed = [...sql.matchAll(/'(learn-ai-ml:[^']+)'/g)].map(match => match[1]);
  assert.deepEqual(listed.sort(), [...SYNCED_KEYS].sort());
  assert(!SYNCED_KEYS.some(key => /ai-settings|chat|auth/.test(key)));
  assert.match(sql, /enable row level security/);
  for (const action of ['select', 'insert', 'update', 'delete']) assert.match(sql, new RegExp(`for ${action} to authenticated`));
  assert.match(sql, /revoke all on public\.learner_state from anon/);
});

test('first sign-in merges guest data with the account', () => {
  const merged = mergeValues(READ, {'/docs/a': 5, '/docs/b': 9}, {'/docs/a': 7, '/docs/c': 1});
  assert.deepEqual(merged, {'/docs/a': 7, '/docs/b': 9, '/docs/c': 1});
  const decision = reconcile(READ, undefined, {'/docs/b': 9}, {'/docs/c': 1});
  assert.deepEqual(decision, {value: {'/docs/b': 9, '/docs/c': 1}, pull: true, push: true});
});

test('a one-sided change wins, so marking a chapter unread is not undone', () => {
  const base = {'/docs/a': 5, '/docs/b': 6};
  const local = {'/docs/a': 5};
  assert.deepEqual(reconcile(READ, base, local, base), {value: local, pull: false, push: true});
  const remote = {'/docs/a': 5, '/docs/b': 6, '/docs/c': 8};
  assert.deepEqual(reconcile(READ, base, base, remote), {value: remote, pull: true, push: false});
});

test('study desks merge queues, notes and cards without losing text', () => {
  const local = study({queue: ['/docs/a', '/docs/b'], notes: {'/docs/a': 'mine', '/docs/x': 'only here'}, cards: [{id: 'c1', path: '/docs/a', question: 'q', answer: 'a', due: 10, interval: 1}], dailyGoal: 3});
  const remote = study({queue: ['/docs/b', '/docs/c'], notes: {'/docs/a': 'theirs'}, cards: [{id: 'c1', path: '/docs/a', question: 'q', answer: 'a', due: 50, interval: 4}, {id: 'c2', path: '/docs/c', question: 'q2', answer: 'a2', due: 1, interval: 0}]});
  const merged = mergeValues(STUDY, local, remote);
  assert.deepEqual(merged.queue, ['/docs/a', '/docs/b', '/docs/c']);
  assert.equal(merged.notes['/docs/a'], 'mine\n\ntheirs');
  assert.equal(merged.notes['/docs/x'], 'only here');
  assert.deepEqual(merged.cards.map(card => [card.id, card.interval]).sort(), [['c1', 4], ['c2', 0]]);
  assert.equal(merged.dailyGoal, 3);
  assert.equal(mergeValues(STUDY, study({notes: {'/docs/a': 'short'}}), study({notes: {'/docs/a': 'short and longer'}})).notes['/docs/a'], 'short and longer');
});

test('key order from Postgres does not count as a change', () => {
  assert(same({b: 1, a: {d: 2, c: 3}}, {a: {c: 3, d: 2}, b: 1}));
  assert.deepEqual(reconcile(READ, undefined, {x: 1, y: 2}, {y: 2, x: 1}), {value: {x: 1, y: 2}, pull: false, push: false});
});

test('syncOnce pulls, pushes, records a base and only notifies when local data changed', async () => {
  const storage = memoryStorage({[READ]: JSON.stringify({'/docs/a': 1}), 'learn-ai-ml:ai-settings:v1': JSON.stringify({geminiApiKey: 'secret'}), 'learn-ai-ml:last-visited': 'not json'});
  const client = fakeClient([{key: STUDY, value: study({queue: ['/docs/q']})}]);
  let notified = 0;
  const report = await syncOnce(client, 'user-1', storage, () => notified++);
  assert.deepEqual(report, {pulled: [STUDY], pushed: [READ]});
  assert.equal(notified, 1);
  assert.deepEqual(JSON.parse(storage.getItem(STUDY)).queue, ['/docs/q']);
  assert.deepEqual(client.table.get(READ), {'/docs/a': 1});
  assert(!JSON.stringify(client.calls.upserts).includes('secret'));
  assert(!client.table.has('learn-ai-ml:last-visited'));
  const base = JSON.parse(storage.getItem(baseKey('user-1')));
  assert.deepEqual(Object.keys(base).sort(), [READ, STUDY].sort());

  const again = await syncOnce(client, 'user-1', storage, () => notified++);
  assert.deepEqual(again, {pulled: [], pushed: []});
  assert.equal(notified, 1);
  assert.equal(client.calls.upserts.length, 1);
});

test('a failed save keeps the old base so the next sync retries', async () => {
  const storage = memoryStorage({[READ]: JSON.stringify({'/docs/a': 1})});
  const client = fakeClient();
  client.failUpsert = 'network down';
  await assert.rejects(syncOnce(client, 'user-1', storage), /Could not save your progress: network down/);
  assert.equal(storage.getItem(baseKey('user-1')), null);
  client.failUpsert = null;
  assert.deepEqual((await syncOnce(client, 'user-1', storage)).pushed, [READ]);
  client.failSelect = 'expired';
  await assert.rejects(syncOnce(client, 'user-1', storage), /Could not load your saved progress: expired/);
});

test('deleting cloud data removes the rows and the sync base but keeps this browser', async () => {
  const storage = memoryStorage({[READ]: '{"/docs/a":1}', [baseKey('user-1')]: '{}'});
  const client = fakeClient([{key: READ, value: {'/docs/a': 1}}]);
  await deleteCloudState(client, 'user-1', storage);
  assert.equal(client.table.size, 0);
  assert.equal(storage.getItem(baseKey('user-1')), null);
  assert.equal(storage.getItem(READ), '{"/docs/a":1}');
  assert.equal(localSnapshot(storage), localSnapshot(memoryStorage({[READ]: '{"/docs/a":1}'})));
});
