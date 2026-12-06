const fs = require('node:fs');
const path = require('node:path');

function splitFences(markdown) {
  const prose = [];
  const languages = new Set();
  let fence;
  for (const line of markdown.split(/\r?\n/)) {
    const marker = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
    if (fence) {
      if (
        marker &&
        marker[1][0] === fence[0] &&
        marker[1].length >= fence.length &&
        !marker[2].trim()
      )
        fence = undefined;
    } else if (marker) {
      fence = marker[1];
      languages.add(marker[2].trim().split(/\s+/)[0].toLowerCase());
    } else {
      prose.push(line);
    }
  }
  return {narrative: prose.join('\n'), languages};
}

function readingTime(narrative) {
  const introduction = narrative.split(/\n/).slice(0, 80).join('\n');
  const declaration = introduction
    .replace(/\*/g, '')
    .match(
      /^\s*(?:[-+]\s+)?(reading time|time)\s*[:.]?\s*(?:allow\s+)?(?:about\s+|approximately\s+|~)?(\d+(?:\.\d+)?|an?)\s*(hours?|hrs?|minutes?|mins?)\b([^\n]*)/im,
    );
  if (
    declaration &&
    (declaration[1].toLowerCase() === 'reading time' ||
      /\bto read\b/i.test(declaration[4]))
  ) {
    const quantity = /^an?$/i.test(declaration[2]) ? 1 : Number(declaration[2]);
    if (quantity > 0) {
      return {
        minutes: Math.ceil(quantity * (/^h/i.test(declaration[3]) ? 60 : 1)),
        timeSource: 'chapter',
      };
    }
  }
  const prose = narrative
    .replace(/^\s*(?:import|export)\s+.*$/gm, '')
    .replace(/^\s*:::+.*$/gm, '')
    .replace(/!?\[([^\]]*)\]\(\s*(?:[^()\n]|\([^()\n]*\))*\)/g, '$1')
    .replace(
      /<\/?[A-Za-z][\w.:-]*(?:\s+(?:"[^"]*"|'[^']*'|[^>"'])*)?\s*\/?>/g,
      ' ',
    )
    .replace(/https?:\/\/[^\s<>]+/g, '');
  const words =
    prose.match(/[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu)?.length ?? 0;
  return {minutes: Math.max(1, Math.ceil(words / 220)), timeSource: 'estimate'};
}

function lessonFacts(siteDir, doc) {
  const source = fs.readFileSync(
    path.join(siteDir, doc.source.replace(/^@site\//, '')),
    'utf8',
  );
  const body = source
    .replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, '')
    .replace(/<!--[\s\S]*?-->|\{\/\*[\s\S]*?\*\/\}/g, '');
  const {narrative, languages} = splitFences(body);
  const formats = [];
  if (/<[A-Z][\w.]*Lab\b/.test(narrative)) formats.push('lab');
  if (languages.has('python')) formats.push('python');
  if (/<Infographic\b/.test(narrative) || languages.has('mermaid'))
    formats.push('diagram');
  if (
    /<details\b/i.test(narrative) &&
    /practice questions|check yourself/i.test(narrative)
  )
    formats.push('practice');
  if (
    doc.tags?.some((tag) => (tag.label ?? tag) === 'project') ||
    /\/examples\/projects\/[^)\s]+\.zip/i.test(narrative)
  )
    formats.push('project');
  return {...readingTime(narrative), formats};
}

module.exports = {lessonFacts};
