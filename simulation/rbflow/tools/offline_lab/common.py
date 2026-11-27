"""Offline boundary, provenance, streaming checksums and strict result files."""
from __future__ import annotations
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

BLOCKED = ('metadrive', 'panda3d', 'gym', 'gymnasium', 'toydrive.environment',
           'toydrive.collect', 'toydrive.rollouts', 'toydrive.evaluate',
           'toydrive.study', 'toydrive.foundation', 'toydrive.frozen_diagnostic')


class OfflineImportGuard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == p or fullname.startswith(p + '.') for p in BLOCKED):
            raise RuntimeError('Offline lab prohibits simulator/collector import: ' + fullname)
        return None


def install_guard():
    if any(any(n == p or n.startswith(p + '.') for p in BLOCKED) for n in sys.modules):
        raise RuntimeError('Start offline lab in a fresh process without simulator modules')
    if not any(isinstance(g, OfflineImportGuard) for g in sys.meta_path):
        sys.meta_path.insert(0, OfflineImportGuard())
    sys.dont_write_bytecode = True


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, np.ndarray): return plain(x.tolist())
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, Path): return str(x)
    return x


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plain(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'
    tmp = path.with_name('.' + path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked_path(root, relative):
    root = Path(root).resolve(); p = (root / relative).resolve()
    if not p.is_relative_to(root): raise ValueError('Escaped evidence path: ' + str(relative))
    return p


class Evidence:
    """Only reads inputs; records exact consumed files and verifies sealed inputs."""
    def __init__(self):
        self.files = {}; self.seals = {}

    def touch(self, path):
        p = Path(path).resolve(); st = p.stat()
        if not p.is_file(): raise ValueError('Expected file: ' + str(p))
        old = self.files.get(str(p))
        if old and (st.st_size != old['bytes'] or st.st_mtime_ns != old['mtime_ns']):
            raise ValueError('Evidence changed during analysis: ' + str(p))
        if old is None:
            self.files[str(p)] = dict(bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha(p))
        return p

    def json(self, path): return read(self.touch(path))

    def arrays(self, path, keys=None):
        with np.load(self.touch(path), allow_pickle=False) as f:
            return {k: f[k] for k in (f.files if keys is None else keys)}

    def seal(self, directory):
        p = Path(directory).resolve()
        if str(p) in self.seals: return self.seals[str(p)]
        spec = self.json(p / 'seal.json')
        expected = set(spec['files'])
        actual = {str(f.relative_to(p)) for f in p.rglob('*') if f.is_file()
                  and f != p / 'seal.json' and f.name != '.lock'}
        if expected != actual: raise ValueError('Incomplete/extra sealed evidence: ' + str(p))
        for rel, item in spec['files'].items():
            f = self.touch(checked_path(p, rel)); meta = self.files[str(f)]
            if meta['bytes'] != item['bytes'] or meta['sha256'] != item['sha256']:
                raise ValueError('Seal mismatch: ' + str(f))
        result = dict(sha256=sha(p / 'seal.json'), verified_files=len(expected))
        self.seals[str(p)] = result
        return result

    def finish(self, path):
        # Recheck metadata of every consumed file, and hashes of all seal files.
        for name, entry in self.files.items():
            p = Path(name); st = p.stat()
            if (st.st_size, st.st_mtime_ns) != (entry['bytes'], entry['mtime_ns']):
                raise ValueError('Input changed: ' + name)
            if p.name == 'seal.json' and sha(p) != entry['sha256']:
                raise ValueError('Seal changed: ' + name)
        write(path, dict(files=self.files, seals=self.seals, source_mutation=False,
                         deletion_authorized=False, evidence_copy_created=False))


def configure(platform):
    """Do not call runtime.configure: its snapshot imports MetaDrive."""
    if platform not in ('cpu', 'cuda'): raise ValueError('Explicit cpu or cuda required')
    if 'jax' in sys.modules: raise RuntimeError('Configure before importing JAX')
    os.environ['JAX_PLATFORMS'] = platform
    os.environ['JAX_RANDOM_SEED_OFFSET'] = '0'
    if platform == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    import jax
    for key, value in (('jax_default_prng_impl', 'threefry2x32'),
                       ('jax_threefry_partitionable', False), ('jax_enable_x64', False),
                       ('jax_default_matmul_precision', 'highest')):
        jax.config.update(key, value)
    expected = 'gpu' if platform == 'cuda' else 'cpu'
    if jax.default_backend() != expected: raise RuntimeError('No backend substitution allowed')
    return dict(backend=jax.default_backend(), devices=list(map(str, jax.devices())),
                affinity=sorted(os.sched_getaffinity(0)), environment_workers=0,
                memory_fraction=os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
                jax=jax.__version__, numpy=np.__version__, python=sys.version)


def stage(out, name, fn):
    """A failed module does not hide other independent module results."""
    p = Path(out) / name; p.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        value = fn(p)
        result = dict(status='MEASURED', result=value)
    except Exception:
        result = dict(status='ERROR', error=traceback.format_exc())
    result.update(stage=name, elapsed_seconds=time.monotonic()-started,
                  environment_steps=0, driving_improvement_certified=False)
    write(p / 'result.json', result)
    print(json.dumps(dict(stage=name, status=result['status']), ensure_ascii=False), flush=True)
    return result
