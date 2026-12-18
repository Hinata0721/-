"""Strict pre-race input plus independent day readers for local B and K files."""
import sys, re, json, gzip, unicodedata, importlib.util
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
KEY=['date','jcd','rno']
def require(cond,why):
    if not cond: raise ValueError(why)

def load(path):
    if path.suffix.lower()=='.txt':
        raw=path.read_bytes()
        try: return raw.decode('utf-8-sig')
        except UnicodeError: pass
    else:
        try:
            import lhafile
        except ImportError:
            if not sys.platform.startswith('linux'): raise
            import ctypes as c
            lib=c.CDLL('libarchive.so.13')
            lib.archive_read_new.restype=c.c_void_p
            a=c.c_void_p(lib.archive_read_new())
            try:
                lib.archive_read_support_format_all(a)
                if lib.archive_read_open_filename(a,bytes(path),10240): raise ValueError(path)
                e=c.c_void_p()
                if lib.archive_read_next_header(a,c.byref(e)): raise ValueError(path)
                buf=c.create_string_buffer(8000000)
                n=lib.archive_read_data(a,buf,len(buf))
                if not 0<n<len(buf): raise ValueError(path)
                raw=buf.raw[:n]
            finally: lib.archive_read_free(a)
        else:
            archive=lhafile.Lhafile(str(path))
            name=next(n for n in archive.namelist() if n.lower().endswith('.txt'))
            raw=archive.read(name)
    return raw.decode('cp932',errors='replace')

def datekey(s):
    return str(pd.Timestamp(str(s)).date())

def index(root,kind):
    result={}
    for p in (Path(root)/'raw'/kind).iterdir():
        m=re.fullmatch(kind.lower()+r'(\d{6})\.(?:txt|lzh)',p.name.lower())
        if m:
            d=datekey('20'+m[1])
            if d not in result or p.suffix.lower()=='.lzh': result[d]=p
    require(result,'no archives for '+kind)
    return result

BR=re.compile(r'^([1-6]) (\d{4})(.{4})(\d{2})(.{2})(\d{2})([AB][12])(.*)$')
def local_b(text):
    j=r=None
    for line in text.splitlines():
        if re.match(r'^\d\dBBGN',line): j=int(line[:2]);r=None;continue
        if 'BEND' in line: j=r=None
        if not j: continue
        if 'Ｒ' in line or 'R' in line:
            m=re.match(r'^\s*(\d{1,2})R\s+.*?H\s*\d+m\s+電話投票締切予定',unicodedata.normalize('NFKC',line))
            if m: r=int(m[1]);continue
        m=BR.match(line)
        if m and r:
            a=0; vals=[]
            try:
                for b in (5,6,5,6,3,6,3,6):
                    vals.append(float(m[8][a:a+b]));a+=b
            except ValueError: continue
            yield dict(jcd=j,rno=r,lane=int(m[1]),toban=int(m[2]),age=int(m[4]),weight=int(m[6]),cls=m[7],
                nat_win=vals[0],nat_2=vals[1],loc_win=vals[2],loc_2=vals[3],motor=int(vals[4]),motor_2=vals[5],boat=int(vals[6]),boat_2=vals[7])

def program_reader(repo,use_repo):
    if use_repo:
        path=Path(repo)/'src/scripts/parse.py'
        spec=importlib.util.spec_from_file_location('local_boat_parser',path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    def read(path):
        rows=module.parse_b(str(path))[1] if use_repo else local_b(load(path))
        data=defaultdict(dict)
        for b in rows:
            key=(int(b['jcd']),int(b['rno']))
            require(b['lane'] not in data[key],f'duplicate B {path} {key}')
            data[key][b['lane']]=b
        return {k:[v[i] for i in range(1,7)] for k,v in data.items() if len(v)==6 and
                len({t['toban'] for t in v.values()})==6 and all(t['motor']>0 for t in v.values())}
    return read

# Historical inputs and settlement are separate uses of K. No K weather or K exhibition.
RACE=re.compile(r'^\s*(\d{1,2})R\s.*?H\s*(\d{3,4})m')
ROW=re.compile(r'^\s*(\S{1,2})\s+([1-6])\s+(\d{4})\s')
PAYOUT=re.compile(r'^3連単\s+([1-6]-[1-6]-[1-6])\s+([\d,]+)')
def results(path):
    out={};j=cur=None
    for line in load(path).splitlines():
        if re.match(r'^\d\dKBGN',line): j=int(line[:2]);cur=None;continue
        if 'KEND' in line: j=cur=None
        if not j: continue
        m=RACE.match(line)
        if m:
            key=(j,int(m[1]))
            require(key not in out,f'duplicate K {key}, {path}')
            cur=out[key]=dict(boats={},pay={},void=False,distance=int(m[2]))
            continue
        if cur is None: continue
        if '連単' in line:
            norm=unicodedata.normalize('NFKC',line.strip())
            if norm.startswith('3連単') and '不成立' in norm: cur['void']=True
            t=PAYOUT.match(norm)
            if t: cur['pay'][t[1]]=int(t[2].replace(',',''))
            continue
        m=ROW.match(line)
        if not m: continue
        v=re.split(' +',line.strip())
        try:
            pos=int(m[1]) if m[1].isdigit() else 0
            tm=re.fullmatch(r'(\d)\.(\d\d)\.(\d)',v[9])
            sec=int(tm[1])*60+int(tm[2])+int(tm[3])/10 if tm else np.nan
            course=int(v[7]);st=float(v[8].replace('F','-'))
            motor=int(v[4])
            if not 1<=course<=6 or not -.6<=st<=1: continue
            cur['boats'][int(m[2])]=(int(m[3]),motor,pos,course,st,sec if 85<=sec<=160 else np.nan)
        except (ValueError,IndexError): continue
    return out

def json_rows(path):
    op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():continue
            v=json.loads(line)
            d={k:v[k] for k in ('jcd','rno','asof','deadline','observed_at','verified','ready') if k in v}
            d['date']=v.get('date',v.get('day'))
            d['wind']=v.get('weather',{}).get('wind')
            d['wave']=v.get('weather',{}).get('wave')
            for i in '123456':
                b=v['boats'].get(i,{})
                d['ex'+i]=b.get('ex_time')
                d['tilt'+i]=b.get('tilt')
                d['st'+i]=v.get('st',{}).get(i,{}).get('st')
                d['course'+i]=v.get('st',{}).get(i,{}).get('course')
            yield d

def read_frame(path):
    if '.jsonl' in path.name: return pd.DataFrame(json_rows(path))
    if path.suffix=='.parquet': return pd.read_parquet(path)
    return pd.read_csv(path,low_memory=False)

def preframe(t):
    t=t.rename(columns={'day':'date'} if 'date' not in t else {}).copy()
    require(set(KEY+['wind'])<=set(t),'expected date, jcd, rno, wind')
    t['date']=pd.to_datetime(t.date.astype(str),format='mixed').dt.strftime('%Y-%m-%d')
    for k,hi in [('jcd',24),('rno',12)]:
        z=pd.to_numeric(t[k],errors='raise')
        require((z.between(1,hi)&(z%1==0)).all(),k)
        t[k]=z.astype(int)
    if 'lane' not in t: return t
    t['lane']=pd.to_numeric(t.lane)
    require(t.lane.isin(range(1,7)).all() and not t.duplicated(KEY+['lane']).any(),'one row per lane required')
    common=[k for k in ['wind','wave','observed_at','asof','deadline','ready','verified'] if k in t]
    require(t.groupby(KEY)[common].nunique(dropna=False).le(1).all().all(),'conflicting race metadata')
    cols=[k for k in ['ex_time','ex_st','ex_course','tilt'] if k in t]
    wide=t.pivot(index=KEY,columns='lane',values=cols)
    wide.columns=[{'ex_time':'ex','ex_st':'st','ex_course':'course','tilt':'tilt'}[k]+str(int(i)) for k,i in wide.columns]
    return t[KEY+common].drop_duplicates(KEY).merge(wide.reset_index(),on=KEY,validate='1:1')

def before(source,start,end,certified=False):
    src=Path(source)
    files=sorted(p for p in src.iterdir() if p.name.endswith(('.jsonl.gz','.jsonl','.csv.gz','.csv','.parquet'))
                 and (not re.match(r'^\d{4}-\d\d\.',p.name) or start[:7]<=p.name[:7]<=end[:7])) if src.is_dir() else [src]
    require(files,'no before data')
    chunks=[]
    for f in files:
        t=preframe(read_frame(f))
        t=t[t.date.between(start,end)].copy()
        if t.empty: continue
        cols=['observed_at','asof','deadline']
        if any(k in t for k in cols):
            require(all(k in t for k in cols),'need observed_at, asof, deadline')
            times=[pd.to_datetime(t[k],format='%Y-%m-%d %H:%M:%S',errors='coerce') for k in cols]
            ok=(times[0]<=times[1])&(times[1]<times[2])
            for z in times: ok &= z.dt.strftime('%Y-%m-%d')==t.date
        elif 'verified' in t: ok=t.verified.eq(1)
        else:
            require(certified,'no timing evidence. Only for verified pre-race sources, use --certified-archive')
            ok=pd.Series(True,index=t.index)
        if 'verified' in t: ok &= t.verified.eq(1)
        if 'ready' in t: ok &= t.ready.eq(1)
        t['timing_ok']=ok
        chunks.append(t)
    require(chunks,'before file does not cover requested period')
    t=pd.concat(chunks,ignore_index=True)
    require(not t.duplicated(KEY).any(),'one snapshot per race, select the last available at the decision time upstream')
    ex=['ex'+i for i in '123456']
    vals=['wind','wave']+[s+i for s in ['ex','course','st','tilt'] for i in '123456']
    for col in vals:
        t[col]=pd.to_numeric(t[col],errors='coerce') if col in t else np.nan
    complete=t[ex].ge(4).all(axis=1)&t[ex].le(10).all(axis=1)
    t['reason']=np.select([~t.timing_ok,~complete,~t.wind.between(0,4)],['time_or_ready','exhibition','wind'],default='ok')
    return t[KEY+vals+['reason']].sort_values(KEY).reset_index(drop=True)
