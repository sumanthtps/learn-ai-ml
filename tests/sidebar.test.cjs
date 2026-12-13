const {test, after} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const ts = require('typescript');

const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'sidebar-tests-'));
fs.mkdirSync(path.join(temp, 'lib'));
fs.mkdirSync(path.join(temp, 'data'));
for (const [source, target] of [['src/lib/stageSidebar.ts', 'lib/stageSidebar.js'], ['src/data/learningPath.ts', 'data/learningPath.js']]) {
  fs.writeFileSync(path.join(temp, target), ts.transpileModule(fs.readFileSync(path.join(__dirname, '..', source), 'utf8'), {
    compilerOptions: {module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022},
  }).outputText);
}
after(() => fs.rmSync(temp, {recursive: true, force: true}));
const {groupIntoStages} = require(path.join(temp, 'lib/stageSidebar.js'));

const doc = (id) => ({type: 'doc', id});
const category = (label, ids, link = {type: 'generated-index'}) => ({type: 'category', label, link, items: ids.map(doc)});
const items = [
  doc('intro'),
  {type: 'category', label: 'Theory', items: [
    category('Statistics', ['theory/statistics/a']),
    category('Machine Learning', ['theory/ml/a', 'theory/ml/b']),
    category('Deep Reinforcement Learning', ['theory/drl/a']),
  ]},
  category('Coding', ['code/a']),
  category('BITS', ['BITS/llm/a']),
  category('Interview Preparation', ['interviews/a'], {type: 'generated-index', slug: '/category/interview', title: 'Interview prep'}),
  category('Daily', ['daily/a']),
];

test('stages are numbered in order with BITS as stage 3, under section headings', () => {
  const sidebar = groupIntoStages(items);
  const labels = sidebar.map((item) => item.type === 'html' ? `# ${item.value}` : item.label);
  assert.deepEqual(labels, [
    'Start here', '# Learning path', '1 · Foundations', '2 · Machine learning', '3 · BITS courses', '11 · Interview-ready',
    '# Electives and reference', 'Elective · RL', 'Reference shelf',
  ]);
});

test('a stage with one folder shows its notes directly and keeps the folder overview address', () => {
  const sidebar = groupIntoStages(items);
  const ml = sidebar.find((item) => item.label === '2 · Machine learning');
  assert.deepEqual(ml.items.map((item) => item.id), ['theory/ml/a', 'theory/ml/b']);
  assert.deepEqual(ml.link, {slug: '/category/machine-learning', title: 'Machine Learning', type: 'generated-index'});
  assert(ml.items.every((item) => item.customProps.unit === 'theory/ml' && item.customProps.unitLabel === 'Machine Learning'));
  const interviews = sidebar.find((item) => item.label === '11 · Interview-ready');
  assert.equal(interviews.link.slug, '/category/interview');
  assert.equal(interviews.link.title, 'Interview prep');
  const rl = sidebar.find((item) => item.label === 'Elective · RL');
  assert.equal(rl.link.slug, '/category/deep-reinforcement-learning');
});

test('a stage with several folders keeps them as nested groups', () => {
  const foundations = groupIntoStages(items).find((item) => item.label === '1 · Foundations');
  assert.deepEqual(foundations.items.map((item) => item.label), ['Statistics', 'Coding']);
  assert.equal(foundations.link, undefined);
});
