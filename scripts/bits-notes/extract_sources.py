import json
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def docx_text(path):
    import docx

    d = docx.Document(path)
    return "\n".join(p.text for p in d.paragraphs)


def transcript_rows(text):
    rows = []
    for i, line in enumerate(text.split("\n"), 1):
        if line.strip() and not re.match(r"^.+ \.\s+\d+:\d+", line):
            rows.append("%d: %s" % (i, line))
    return "\n".join(rows)


def pptx_text(path):
    z = zipfile.ZipFile(path)
    names = [n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)]
    names.sort(key=lambda n: int(re.findall(r"\d+", n)[0]))
    parser = etree.XMLParser(recover=True)
    out = []
    for i, n in enumerate(names, 1):
        root = etree.fromstring(z.read(n), parser)
        out.append("=== SLIDE %d ===" % i)
        for para in root.iter("{%s}p" % A):
            t = "".join(x.text or "" for x in para.iter("{%s}t" % A))
            if t.strip():
                out.append(t)
        pics = len(root.findall(".//{%s}pic" % P))
        if pics:
            out.append("[PICTURE x%d]" % pics)
    return "\n".join(out)


def pdf_text(path):
    import pymupdf

    d = pymupdf.open(path)
    return "\n".join("=== PAGE %d ===\n%s" % (i + 1, p.get_text()) for i, p in enumerate(d))


def ipynb_text(path):
    nb = json.load(open(path, encoding="utf8"))
    out = []
    for i, c in enumerate(nb["cells"]):
        out.append("--- cell %d [%s]" % (i, c["cell_type"]))
        out.append("".join(c["source"]))
        for op in c.get("outputs", []) if c["cell_type"] == "code" else []:
            tx = "".join(op.get("text", [])) or "".join(op.get("data", {}).get("text/plain", []))
            if tx:
                out.append("OUT: " + tx[:500])
    return "\n".join(out)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    ext = src.suffix.lower()
    if ext == ".docx":
        raw = docx_text(src)
        dst.with_suffix(".full.txt").write_text(raw)
        text = transcript_rows(raw)
    elif ext == ".pptx":
        text = pptx_text(src)
    elif ext == ".pdf":
        text = pdf_text(src)
    elif ext == ".ipynb":
        text = ipynb_text(src)
    else:
        raise SystemExit("unsupported file type: " + ext)
    dst.write_text(text)
    print(src.name, "->", dst, len(text), "characters")
