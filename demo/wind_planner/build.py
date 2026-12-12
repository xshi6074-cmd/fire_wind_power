"""Build an offline, self-contained demo from a private evidence JSON package."""
from pathlib import Path
import argparse
import json

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True,help='demo_data.json evidence package')
parser.add_argument('--output',type=Path,required=True,help='output HTML, preferably outside the repository')
args=parser.parse_args()
data=json.loads(args.data.read_text(encoding='utf-8'))
assert {'cases','source_candidates','features','season','pairs','snap','power_study','params','physics','costs'}<=data.keys()
content=(ROOT/'index.html').read_text(encoding='utf-8')
content=content.replace('<link rel="stylesheet" href="style.css">','<style>'+(ROOT/'style.css').read_text(encoding='utf-8')+'</style>')
content=content.replace('<script src="demo_data.js"></script>','<script>window.WIND_EVIDENCE='+json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/')+';</script>')
content=content.replace('<script src="app.js"></script>','<script>'+(ROOT/'app.js').read_text(encoding='utf-8')+'</script>')
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(content,encoding='utf-8')
print(args.output)
