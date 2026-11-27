"""GPU batched, immutable inference using the 1M checkpoint's copied kernels."""
import hashlib,json
from pathlib import Path
import numpy as np
from .common import ROOT,read,sha,bind_source

class FrozenModel:
    def __init__(self,seed,platform='cuda'):
        bind_source()
        from toydrive.runtime import configure
        self.runtime=configure(platform)
        import jax, jax.numpy as jnp
        from toydrive import kernels as K
        from toydrive.config import Algorithm
        from toydrive.storage import load_state
        self.K=K;self.jax=jax
        self.record=next(r for r in read(ROOT/'configs/model_registry.json')['models'] if r['seed']==seed)
        cp=Path(self.record['checkpoint'])
        if sha(cp/'state.npz')!=self.record['state_sha256'] or sha(cp/'contract.json')!=self.record['contract_sha256']:raise ValueError('Frozen model changed')
        self.state,header=load_state(cp/'state.npz'); self.cfg=Algorithm(**self.record['algorithm'])
        self.hash_before=self.state_hash()
        if self.hash_before!=self.record['state_hash']:raise ValueError('Full state digest mismatch')
        c=self.cfg; actor=self.state['actor'];state=self.state
        self._act=jax.jit(lambda x,z:K.c.flow(actor,x,z,c))
        self._risk=jax.jit(lambda x,a:K.cumulative_members(state['risk'],state['prior'],x,a,c,state['risk_calibration']).mean(axis=-2))
        self._q=jax.jit(lambda x,a:K.c.q_score(state['q'],x,a))
    def state_hash(self):
        h=hashlib.sha256()
        def visit(v):
            if isinstance(v,dict):
                for k in sorted(v):h.update(k.encode());visit(v[k])
            elif isinstance(v,(list,tuple)):
                h.update(type(v).__name__.encode())
                for x in v:visit(x)
            else:
                a=np.asarray(v);h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
        visit(self.state)
        return h.hexdigest()
    def action(self,x,scene_seed,step):
        from toydrive.collect import key_for
        key=key_for(self.cfg.seed,74019,scene_seed,step)
        z=self.jax.random.normal(key,(1,2))
        return np.asarray(self._act(np.asarray(x,np.float32)[None],z))[0]
    def curves(self,x,a,batch=256):
        x=np.asarray(x,np.float32);a=np.asarray(a,np.float32);parts=[]
        for start in range(0,len(x),batch):
            n=min(batch,len(x)-start)
            xx=np.pad(x[start:start+n],((0,batch-n),(0,0)),mode='edge')
            aa=np.pad(a[start:start+n],((0,batch-n),(0,0)),mode='edge')
            parts.append(np.asarray(self._risk(xx,aa))[:n])
        out=np.concatenate(parts) if parts else np.empty((0,40),np.float32)
        if not np.isfinite(out).all() or np.any(out<0) or np.any(out>1) or np.any(np.diff(out,axis=-1)<-1e-7):raise ValueError('Invalid CDF')
        return out
    def candidates(self,x,seed=82005,n=64):
        xx=np.broadcast_to(np.asarray(x,np.float32),(n,self.cfg.obs_dim))
        z=self.jax.random.normal(self.jax.random.PRNGKey(seed),(n,2))
        return np.asarray(self._act(xx,z))
    def verify(self):
        if self.state_hash()!=self.hash_before:raise AssertionError('Inference mutated frozen state')
