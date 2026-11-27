from pathlib import Path
import hashlib, json, os, tempfile
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ('normal','follow_brake','cut_in','yield_recover')
SEEDS = (9109,9203,9301)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read(path): return json.loads(Path(path).read_text())

def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    def convert(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x).__name__)
    data=json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False,default=convert)+'\n'
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name)
    with os.fdopen(fd,'w') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def sources():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'risk_comparison').rglob('*.py'))}

def bind_source():
    import sys
    rbflow = ROOT.parent / 'RBflow'
    for p in (str(rbflow), str(rbflow / 'scenarios')):
        if p not in sys.path:
            sys.path.insert(0, p)

def verify_contracts():
    a=read(ROOT/'configs/source_lock.json')
    for rel,expected in a['frozen_model_sources'].items():
        if sha(ROOT/'adapted/model_source'/rel)!=expected: raise ValueError('Frozen source changed: '+rel)
    for name,row in a['upstream'].items():
        for rel,h in row['critical_files'].items():
            if sha(ROOT/'upstream'/name/rel)!=h: raise ValueError('Upstream changed: '+name+'/'+rel)
    for name,h in a['contracts'].items():
        if sha(ROOT/'configs'/name)!=h: raise ValueError('Frozen contract changed: '+name)
    return a
