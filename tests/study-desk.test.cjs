const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {Module} = require('node:module');
const ts = require('typescript');
const {lessonFacts} = require('../plugins/learn-index/lesson-facts');

function loadLibrary(name) {
  const filename = path.resolve(__dirname, '../src/lib', name + '.ts');
  const compiled = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
    },
  }).outputText;
  const mod = new Module(filename, module);
  mod.filename = filename;
  mod.paths = module.paths;
  mod._compile(compiled, filename);
  return mod.exports;
}

const {parseStudy, mergeBackup} = loadLibrary('study');
const {orderNotes, searchWords} = loadLibrary('catalogue');
const pathA = '/docs/a';
const pathB = '/project/docs/b';
const card = {
  id: 'q',
  path: pathA,
  question: 'Question?',
  answer: 'Answer.',
  due: 100,
  interval: 0,
};
const desk = {
  version: 1,
  queue: [pathA],
  notes: {[pathA]: 'Local'},
  cards: [card],
  dailyGoal: 2,
};

test('backup round-trip keeps paths under a deployment prefix and queue order', () => {
  const data = {...desk, queue: [pathB, pathA, pathB]};
  assert.deepEqual(parseStudy(JSON.parse(JSON.stringify(data))), {
    ...data,
    queue: [pathB, pathA],
  });
});

test('a bad backup fails before any data can merge', () => {
  for (const change of [
    {version: 2},
    {queue: ['//another.example/docs/a']},
    {notes: []},
    {notes: {'/docs/a': []}},
    {cards: [{...card, due: null}]},
    {cards: [{...card, question: ' '}]},
    {dailyGoal: 0},
  ]) {
    assert.throws(() => parseStudy({...desk, ...change}));
  }
});

test('merging twice keeps local edits, review dates and queue order', () => {
  const older = {
    ...desk,
    queue: [pathB, pathA],
    notes: {[pathA]: 'Old', [pathB]: 'Imported'},
    cards: [{...card, due: 1}],
  };
  const merged = mergeBackup(desk, older);
  assert.deepEqual(merged.queue, [pathA, pathB]);
  assert.deepEqual(merged.notes, {[pathA]: 'Local', [pathB]: 'Imported'});
  assert.equal(merged.cards[0].due, 100);
  assert.deepEqual(mergeBackup(merged, older), merged);
});

test('course order honours the sidebar, including zero and unplaced notes', () => {
  const docs = [
    {title: 'Alpha', order: 3},
    {title: 'Beta', order: null},
    {title: 'Gamma', order: 0},
  ];
  assert.deepEqual(
    docs.sort((a, b) => orderNotes(a, b, 'order')).map((d) => d.title),
    ['Gamma', 'Alpha', 'Beta'],
  );
});

test('library searches accept accents, case differences and extra spaces', () => {
  assert.deepEqual(searchWords('  NAÏVE    Bayés  '), ['naive', 'bayes']);
});

test('catalogue facts come from chapter content and include actual lab and Python examples', () => {
  const info = lessonFacts(path.resolve(__dirname, '..'), {
    source:
      '@site/docs/theory/ml/02-supervised-learning/01-regression-and-gradient-descent.md',
  });
  assert(info.minutes > 0);
  assert(info.formats.includes('lab'));
  assert(info.formats.includes('python'));
  assert(info.formats.includes('diagram'));
});

test('published reading time takes precedence over prose length and excludes the extra exercise time', () => {
  const info = lessonFacts(path.resolve(__dirname, '..'), {source: '@site/docs/mlops/data/04-data-in-production/01-orchestration-and-recovery.md'});
  assert.equal(info.minutes, 40);
  assert.equal(info.timeSource, 'chapter');
});

test('read estimates ignore fences, markup, comments and link destinations', t => {
  const temp = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'lesson-facts-'));
  t.after(() => fs.rmSync(temp, {recursive: true, force: true}));
  const long = 'word '.repeat(500);
  const source = ['---', 'title: Test', '---', '<!-- Reading time: about 70 minutes -->',
    '~~~python', 'Reading time: about 15 minutes', long, '~~~',
    'Read [the example](/'+long.trim().replaceAll(' ','/')+') here.',
    'import Graph from "graph";','<Graph title="'+long+'" />', 'prose '.repeat(216)].join('\n');
  fs.writeFileSync(path.join(temp,'sample.md'),source);
  const info = lessonFacts(temp,{source:'@site/sample.md'});
  assert.equal(info.timeSource,'estimate');
  assert.equal(info.minutes,1);
  assert.deepEqual(info.formats,['python']);
  fs.appendFileSync(path.join(temp,'sample.md'),' extra');
  assert.equal(lessonFacts(temp,{source:'@site/sample.md'}).minutes,2);
});
