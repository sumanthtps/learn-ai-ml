import collections
import glob
import os
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "docs/BITS"
slugs = collections.defaultdict(list)
ids = collections.defaultdict(list)
for f in glob.glob("docs/**/*.md", recursive=True):
    if "/_" in f:
        continue
    t = open(f, encoding="utf8").read()
    m = re.search(r"^slug:\s*(\S+)", t, re.M)
    i = re.search(r"^id:\s*(\S+)", t, re.M)
    if m:
        slugs[m.group(1)].append(f)
    if i:
        ids[i.group(1)].append(f)

bad = 0
for kind, table in (("slug", slugs), ("id", ids)):
    for k, v in table.items():
        if len(v) > 1 and any(root in x for x in v):
            print("DUPLICATE", kind, k, v)
            bad += 1

files = [f for f in glob.glob(root + "/**/*.md", recursive=True) if "/_" not in f]
for f in files:
    s = open(f, encoding="utf8").read()
    for link in re.findall(r"\]\((/docs/[^)#\s]+)", s):
        if link[5:] not in slugs:
            print("BROKEN LINK", f, link)
            bad += 1
    for img in re.findall(r'src="(/img/[^"]+)"', s) + re.findall(r"\]\((/img/[^)\s]+)", s):
        if not os.path.exists("static" + img):
            print("MISSING IMAGE", f, img)
            bad += 1
    for lab in re.findall(r"from '@site/src/components/viz/(\w+)'", s):
        if not os.path.exists("src/components/viz/%s.tsx" % lab):
            print("MISSING LAB", f, lab)
            bad += 1
print(len(files), "files checked,", bad, "problems")
sys.exit(1 if bad else 0)
