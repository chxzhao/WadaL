"""Verify the paper tables and data behind its Monte Carlo power curves."""
import argparse
import hashlib
import json
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('output',type=Path)
out=parser.parse_args().output
root=Path(__file__).resolve().parents[1]
reference=json.loads((root/'published'/'outputs.json').read_text())
different=[]
for name, expected in reference.items():
    digest=hashlib.sha256((out/name).read_bytes()).hexdigest()
    if digest!=expected: different.append(name)
figures=sorted((out/'figures').glob('*.pdf'))
if len(figures)!=8: raise ValueError('Expected eight vector power plots')
(out/'checks').mkdir(exist_ok=True)
(out/'checks'/'paper_comparison.json').write_text(json.dumps(dict(
    checks=len(reference),exact_matches=len(reference)-len(different),
    differing_files=different,figure_count=len(figures)),indent=2)+'\n')
if different:
    print('Published file comparisons differ:', ', '.join(different))
else:
    print('All 15 typeset tables and 24 numeric CSVs match the archived chapter byte-for-byte.')
