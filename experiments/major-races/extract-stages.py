#!/usr/bin/env python3
"""Get meeting/stage labels from local archived BOAT RACE K files."""
import argparse
import importlib.util
import json
import re
from pathlib import Path
import unicodedata

def extract(text):
    venue=None
    marker=False
    meeting=''
    for source in text.splitlines():
        code=re.fullmatch(r'(\d{2})K(BGN|END)',source.strip())
        if code:
            venue=int(code.group(1)) if code.group(2)=='BGN' else None
            marker=False
            meeting=''
            continue
        if venue is None:
            continue
        line=unicodedata.normalize('NFKC',source).strip()
        if not line:
            continue
        if '競走成績' in line and '*' in line:
            marker=True
            continue
        if marker:
            meeting=line
            marker=False
            continue
        m=re.match(r'^(\d{1,2})R\s+(.+?)\s+H\d+m\s+\S+\s+風',line)
        if m and 1<=int(m.group(1))<=12:
            yield venue,int(m.group(1)),meeting,re.sub(r'\s+','',m.group(2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('archive_dir')
    ap.add_argument('output')
    ap.add_argument('--parser',required=True,help='Existing local extract-k.py used to read LHA archives')
    args=ap.parse_args()
    spec=importlib.util.spec_from_file_location('extract_k',args.parser)
    parser=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    out={}
    for path in sorted(Path(args.archive_dir).glob('k*.lzh')):
        stamp=path.stem
        if not re.fullmatch(r'k(22|23|24|25|26)\d{4}',stamp):
            continue
        day=f'20{stamp[1:3]}-{stamp[3:5]}-{stamp[5:7]}'
        arr=list(extract(parser.read_archive(path)))
        for j,n,meeting,stage in arr:
            key=f'{day}/{j}/{n}'
            if key in out:
                raise RuntimeError(f'duplicate race key {key}')
            out[key]=[meeting,stage]
    Path(args.output).write_text(json.dumps(out,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    print(json.dumps({'labeled_races':len(out)}))
if __name__=='__main__':main()
