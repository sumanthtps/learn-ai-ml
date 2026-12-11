import glob
import json
import re
import sys
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/mermaid-check")
out.mkdir(parents=True, exist_ok=True)
blocks = []
for f in sorted(glob.glob("docs/BITS/**/*.md", recursive=True)):
    if "/_" in f:
        continue
    t = open(f, encoding="utf8").read()
    for i, m in enumerate(re.finditer(r"```mermaid\n(.*?)```", t, re.S)):
        blocks.append({"f": f, "i": i, "code": m.group(1)})
(out / "blocks.json").write_text(json.dumps(blocks))
link = out / "mm"
if not link.exists():
    link.symlink_to(Path("node_modules/mermaid/dist").resolve())
(out / "index.html").write_text(
    """<!doctype html><meta charset=utf-8><pre id=out>running</pre><script type=module>
import mermaid from './mm/mermaid.esm.min.mjs';
mermaid.initialize({startOnLoad:false});
const blocks=await (await fetch('blocks.json')).json();
const bad=[];
for(const b of blocks){try{await mermaid.parse(b.code);}catch(e){bad.push(b.f+' #'+b.i+': '+String(e.message||e).split('\\n').slice(0,3).join(' | ').slice(0,200));}}
document.getElementById('out').textContent='DONE total='+blocks.length+' bad='+bad.length+'\\n'+bad.join('\\n');
</script>"""
)
print(len(blocks), "diagrams written to", out)
print("Next: cd", out, "&& python3 -m http.server 8765, open http://localhost:8765/index.html, read the text, stop the server.")
