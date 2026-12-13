const {test} = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {buildCourses, categoryLabel, categoryPosition} = require('../plugins/learn-index/courses');

const labels = {
  'bits/llm': 'LLM for Gen AI',
  'bits/llm/session-1': 'Session 1 · Introduction to LLMs',
  'bits/llm/session-6': 'Session 6 · LLM inference optimisation',
  'bits/llm/session-6-by-ram': 'Session 6 by Ram · LLM inference optimisation',
  'bits/llm/webinar': 'Webinars',
  'bits/opt': 'ML System Optimization',
  'bits/opt/chokkalingam': 'Prof. S P Chokkalingam',
  'bits/opt/madhusudhanan': 'Prof. Madhusudhanan B',
  'bits/opt/chokkalingam/session-1': 'Session 1 · Performance metrics',
  'bits/opt/madhusudhanan/session-1': 'Session 1 · Performance metrics and tools',
};
const read = dir => labels[dir] ?? null;
const position = dir => ({'bits/llm': 1, 'bits/opt': 4})[dir] ?? 999;
const doc = (dir, file, title, minutes = 10) => ({dir, file, title, description: '', permalink: `/docs/${dir}/${file.replace(/\.mdx?$/, '')}`, minutes});

const docs = [
  doc('bits/llm', '00-course-map.md', 'Large Language Models for Generative AI: course map'),
  doc('bits/llm/session-6', '02-prefill.md', 'Prefill and KV cache', 14),
  doc('bits/llm/session-6', '00-before-you-start.md', 'Before you start'),
  doc('bits/llm/session-6', '01-decoding.md', 'Decoding recap', 10),
  doc('bits/llm/session-6', '99-cheatsheet.md', 'Cheatsheet'),
  doc('bits/llm/session-6-by-ram', '01-decoding-and-prefill.md', 'From the next token', 14),
  doc('bits/llm/session-1', '04-questions.md', 'Questions'),
  doc('bits/llm/session-1', '01-intro.md', 'Intro to LLMs'),
  doc('bits/llm/webinar/webinar-1', '01-talk.md', 'Webinar talk'),
  doc('bits/opt/madhusudhanan/session-1', '01-a.md', 'Metrics A'),
  doc('bits/opt/chokkalingam/session-1', '01-b.md', 'Metrics B'),
  doc('bits/opt/chokkalingam', '00-course-map.md', 'Chokkalingam course map'),
  doc('genai', '01-roadmap.md', 'Not a course'),
];

test('courses group sessions, merge two lectures of one session and keep extras apart', () => {
  const [llm, opt] = buildCourses(docs, read, position);
  assert.equal(llm.title, 'Large Language Models for Generative AI');
  assert.equal(llm.permalink, '/docs/bits/llm/00-course-map');
  assert.deepEqual(llm.sessions.map(s => [s.number, s.title]), [[1, 'Introduction to LLMs'], [6, 'LLM inference optimisation']]);

  const six = llm.sessions[1];
  assert.deepEqual(six.lectures.map(l => [l.key, l.label]), [['notes', 'Section notes'], ['by-ram', 'Ram’s lecture']]);
  assert.deepEqual(six.lectures[0].parts.map(p => p.title), ['Decoding recap', 'Prefill and KV cache']);
  assert.equal(six.lectures[0].overview, '/docs/bits/llm/session-6/00-before-you-start');
  assert.equal(six.lectures[0].revision, '/docs/bits/llm/session-6/99-cheatsheet');
  assert.equal(llm.sessions[0].lectures[0].questions, '/docs/bits/llm/session-1/04-questions');
  assert.deepEqual(llm.sessions[0].lectures[0].parts.map(p => p.title), ['Intro to LLMs']);
  assert.deepEqual(llm.extras.map(e => [e.label, e.count]), [['Webinars', 1]]);

  assert.equal(opt.title, 'ML System Optimization');
  assert.deepEqual(opt.sessions[0].lectures.map(l => l.label), ['Prof. Madhusudhanan B', 'Prof. S P Chokkalingam']);
  assert.equal(opt.sessions[0].title, 'Performance metrics and tools');
  assert.deepEqual(opt.extras, []);
});

test('the course root folder is matched in any letter case, as git stores BITS in capitals', () => {
  const upper = {'BITS/llm': 'LLM for Gen AI', 'BITS/llm/session-1': 'Session 1 · Intro'};
  const [course] = buildCourses([doc('BITS/llm/session-1', '01-a.md', 'Part A')], dir => upper[dir] ?? null, () => 1);
  assert.equal(course.id, 'llm');
  assert.equal(course.title, 'LLM for Gen AI');
  assert.equal(course.sessions[0].title, 'Intro');
});

test('folders with no sessions produce no course', () => {
  assert.deepEqual(buildCourses([doc('bits/empty', '00-course-map.md', 'Empty: course map')], read, position), []);
});

test('the real docs folder yields every BITS course with labelled sessions', () => {
  const siteDir = path.join(__dirname, '..');
  assert.equal(categoryLabel(siteDir, 'bits/llm-for-gen-ai'), 'LLM for Gen AI');
  assert.equal(categoryPosition(siteDir, 'bits/llm-for-gen-ai'), 1);
  assert.equal(categoryLabel(siteDir, 'bits/missing-folder'), null);
});
