"""Runtime selection before JAX import, with explicit backend verification."""
import os
import sys
import importlib.metadata
from pathlib import Path
from .storage import sha


def configure(platform):
    if platform not in ('cpu','cuda'): raise ValueError('Select cpu or cuda explicitly')
    if 'jax' in sys.modules: raise RuntimeError('Configure backend before importing JAX')
    os.environ['JAX_PLATFORMS']=platform
    os.environ['JAX_RANDOM_SEED_OFFSET']='0'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
    os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('SDL_VIDEODRIVER','dummy')
    import jax
    jax.config.update('jax_default_prng_impl','threefry2x32')
    jax.config.update('jax_threefry_partitionable',False)
    jax.config.update('jax_enable_x64',False)
    jax.config.update('jax_default_matmul_precision','highest')
    backend=jax.default_backend()
    if (platform=='cpu' and backend!='cpu') or (platform=='cuda' and backend!='gpu'):
        raise RuntimeError('Requested backend unavailable; no silent CPU/GPU substitution')
    return snapshot()


def snapshot():
    import jax
    import metadrive
    packages={}
    for name in ('jax','jaxlib','numpy','scipy','metadrive-simulator','panda3d','gymnasium','Pillow','matplotlib'):
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name]='NOT_FOUND'
    base=Path(metadrive.__file__).resolve().parent
    native_files={name:sha(base/name) for name in ('envs/base_env.py','envs/metadrive_env.py',
        'manager/pg_map_manager.py','component/vehicle/base_vehicle.py','obs/state_obs.py') if (base/name).is_file()}
    return dict(python=sys.version,packages=packages,jax_backend=jax.default_backend(),
                devices=[str(d) for d in jax.devices()],native_sources=native_files,
                prng='threefry2x32',partitionable=False,x64=False,matmul='highest',seed_offset=0,
                memory_preallocate=os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'),
                memory_fraction=os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
                resource_profile_sha256=os.environ.get('TOYDRIVE_RESOURCE_PROFILE_SHA256'),
                environment_workers=int(os.environ.get('TOYDRIVE_ENV_WORKERS','1')),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None)


def source_fingerprints():
    root=Path(__file__).resolve().parent
    return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and (p.suffix=='.py' or p.name.endswith('.py.txt'))}
