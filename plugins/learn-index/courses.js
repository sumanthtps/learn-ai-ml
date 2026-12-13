const fs = require("fs");
const path = require("path");

const SESSION = /^session-(\d+)(?:-by-([a-z0-9-]+))?$/i;

function categoryLabel(siteDir, dir) {
  try {
    const raw = fs.readFileSync(path.join(siteDir, "docs", dir, "_category_.json"), "utf8");
    const label = JSON.parse(raw).label;
    return typeof label === "string" ? label : null;
  } catch {
    return null;
  }
}

function categoryPosition(siteDir, dir) {
  try {
    const position = JSON.parse(fs.readFileSync(path.join(siteDir, "docs", dir, "_category_.json"), "utf8")).position;
    return Number.isFinite(position) ? position : 999;
  } catch {
    return 999;
  }
}

function titleCase(slug) {
  return slug.split("-").map((word) => word.charAt(0).toUpperCase() + word.slice(1)).join(" ");
}

function kindOf(file) {
  if (/^00[-_]/.test(file)) return "overview";
  if (/^99[-_]|cheat-?sheet/i.test(file)) return "revision";
  if (/questions/i.test(file)) return "questions";
  return "part";
}

function sessionTitle(label) {
  if (!label) return null;
  const cleaned = label.replace(/^Session\s*\d+\s*(?:by\s+[^·]+?)?\s*·\s*/i, "").trim();
  return cleaned && cleaned !== label ? cleaned : null;
}

function byName(label, slug) {
  const match = label && label.match(/\bby\s+([^·]+?)\s*·/i);
  return match ? match[1].trim() : titleCase(slug);
}

function buildCourses(docs, readLabel, readPosition) {
  const courses = new Map();

  const courseOf = (id, root) => {
    if (!courses.has(id)) {
      courses.set(id, {
        id,
        title: readLabel(`${root}/${id}`) || titleCase(id),
        code: null,
        description: "",
        permalink: null,
        position: readPosition(`${root}/${id}`),
        sessions: new Map(),
        extras: new Map(),
      });
    }
    return courses.get(id);
  };

  for (const doc of docs) {
    const segments = (doc.dir || "").split("/");
    if (segments[0].toLowerCase() !== "bits" || segments.length < 2) continue;
    const root = segments[0];
    const course = courseOf(segments[1], root);
    const rest = segments.slice(2);
    const file = doc.file || "";

    if (rest.length === 0) {
      if (/course-map/i.test(file) || /course map/i.test(doc.title)) {
        course.title = doc.title.replace(/\s*:\s*course map\s*$/i, "") || course.title;
        course.permalink = doc.permalink;
        course.description = doc.description || "";
        const code = `${doc.title} ${doc.description}`.match(/\b[A-Z]{4,}[A-Z]*\d{3,}\b/);
        if (code) course.code = code[0];
      }
      continue;
    }

    const index = rest.findIndex((segment) => SESSION.test(segment));
    if (index < 0) {
      const key = rest[0];
      const extraDir = `${root}/${segments[1]}/${key}`;
      const extra = course.extras.get(key) ?? {key, label: readLabel(extraDir) || titleCase(key), permalink: doc.permalink, count: 0, position: readPosition(extraDir)};
      extra.count += 1;
      if (/^00[-_]/.test(file)) extra.permalink = doc.permalink;
      course.extras.set(key, extra);
      continue;
    }

    const [, number, by] = rest[index].match(SESSION);
    const sessionDir = [root, segments[1], ...rest.slice(0, index + 1)].join("/");
    const label = readLabel(sessionDir);
    let lectureKey = "notes";
    let lectureLabel = "Section notes";
    if (index > 0) {
      lectureKey = rest[0];
      lectureLabel = readLabel(`${root}/${segments[1]}/${rest[0]}`) || titleCase(rest[0]);
    } else if (by) {
      lectureKey = `by-${by}`;
      lectureLabel = `${byName(label, by)}’s lecture`;
    }

    const session = course.sessions.get(Number(number)) ?? {number: Number(number), title: null, lectures: new Map()};
    if (!session.title || lectureKey === "notes") session.title = sessionTitle(label) || session.title;
    const lecture = session.lectures.get(lectureKey) ?? {key: lectureKey, label: lectureLabel, overview: null, revision: null, questions: null, parts: []};
    const kind = kindOf(file);
    const entry = {title: doc.title, permalink: doc.permalink, minutes: doc.minutes ?? null, file};
    if (kind === "part") lecture.parts.push(entry);
    else lecture[kind] = lecture[kind] ?? entry.permalink;
    session.lectures.set(lectureKey, lecture);
    course.sessions.set(Number(number), session);
  }

  for (const course of courses.values()) {
    const lecturers = new Set([...course.sessions.values()].flatMap((session) => [...session.lectures.keys()]));
    for (const key of [...course.extras.keys()]) if (lecturers.has(key)) course.extras.delete(key);
  }

  return [...courses.values()]
    .filter((course) => course.sessions.size > 0)
    .sort((a, b) => a.position - b.position || a.title.localeCompare(b.title))
    .map((course) => ({
      id: course.id,
      title: course.title,
      code: course.code,
      description: course.description,
      permalink: course.permalink,
      sessions: [...course.sessions.values()]
        .sort((a, b) => a.number - b.number)
        .map((session) => ({
          number: session.number,
          title: session.title || `Session ${session.number}`,
          lectures: [...session.lectures.values()]
            .sort((a, b) => (a.key === "notes" ? -1 : b.key === "notes" ? 1 : a.label.localeCompare(b.label)))
            .map((lecture) => ({
              ...lecture,
              parts: lecture.parts.sort((a, b) => a.file.localeCompare(b.file, "en", {numeric: true}))
                .map(({file, ...part}) => part),
            })),
        })),
      extras: [...course.extras.values()]
        .sort((a, b) => a.position - b.position || a.label.localeCompare(b.label))
        .map(({position, ...extra}) => extra),
    }));
}

module.exports = {buildCourses, categoryLabel, categoryPosition};
