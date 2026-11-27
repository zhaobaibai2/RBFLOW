"""Atomic writes, non-pickle checkpoints, immutable directory seals and locks."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import gzip
import hashlib
import json
import os
import tempfile
import numpy as np


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(value):
    if isinstance(value,dict): return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [jsonable(v) for v in value]
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    return value


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(jsonable(value),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name)
    try:
        with os.fdopen(fd,'wb') as f: f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def read(path): return json.loads(Path(path).read_text())


def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez_compressed(f,**{k:np.asarray(v) for k,v in arrays.items()});f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def save_state(path,state,metadata):
    arrays={}
    def pack(v):
        if isinstance(v,dict): return ['dict',[[k,pack(v[k])] for k in sorted(v)]]
        if isinstance(v,tuple): return ['tuple',[pack(x) for x in v]]
        if isinstance(v,list): return ['list',[pack(x) for x in v]]
        key='leaf_%06d'%len(arrays); array=np.asarray(v)
        if array.dtype.hasobject: raise TypeError('Object checkpoint arrays are forbidden')
        arrays[key]=array
        return ['array',key]
    structure=pack(state)
    arrays['__header__']=np.asarray(json.dumps(dict(schema='toydrive-state-v1',structure=structure,metadata=metadata),sort_keys=True,allow_nan=False))
    save_npz(path,**arrays)


def load_state(path):
    import jax.numpy as jnp
    with np.load(path,allow_pickle=False) as f:
        header=json.loads(str(f['__header__']))
        if header['schema']!='toydrive-state-v1': raise ValueError('Not a ToyDrive checkpoint')
        def unpack(node):
            kind,payload=node
            if kind=='dict': return {k:unpack(v) for k,v in payload}
            if kind=='tuple': return tuple(unpack(v) for v in payload)
            if kind=='list': return [unpack(v) for v in payload]
            if kind=='array': return jnp.asarray(f[payload])
            raise ValueError('Unknown checkpoint node')
        state=unpack(header['structure'])
    return state,header['metadata']


def seal(directory):
    directory=Path(directory)
    if (directory/'seal.json').exists(): raise FileExistsError('Do not replace a seal')
    files={str(p.relative_to(directory)):dict(sha256=sha(p),bytes=p.stat().st_size)
           for p in sorted(directory.rglob('*')) if p.is_file() and p.name!='.lock'}
    write_json(directory/'seal.json',dict(schema='toydrive-seal-v1',files=files))


def verify(directory):
    directory=Path(directory);data=read(directory/'seal.json')
    listed=set(data['files']);actual={str(p.relative_to(directory)) for p in directory.rglob('*')
                                    if p.is_file() and p!=directory/'seal.json' and p.name!='.lock'}
    if listed!=actual: raise ValueError('Missing/extra sealed files: '+str(directory))
    for rel,meta in data['files'].items():
        p=directory/rel
        if p.stat().st_size!=meta['bytes'] or sha(p)!=meta['sha256']:
            raise ValueError('Artifact changed: '+str(p))
    return True


@contextmanager
def lock(directory):
    p=Path(directory)/'.lock'
    with p.open('a+') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc: raise RuntimeError('Another process owns '+str(directory)) from exc
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)


@contextmanager
def jsonl_gz(path):
    with gzip.open(path,'wt',encoding='utf-8') as f:
        def emit(v):
            f.write(json.dumps(jsonable(v),sort_keys=True,allow_nan=False)+'\n');f.flush()
        yield emit
