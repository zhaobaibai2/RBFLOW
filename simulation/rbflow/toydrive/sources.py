"""Import only pinned numerical definitions, not thermal simulator modules.

Every source file is checked against its Git blob ID. The allowlist is explicit;
only selected definitions are compiled in isolated module namespaces. No source
module top-level code runs, and no production/thermal module is monkey-patched.
"""
import ast
import copy
import hashlib
from pathlib import Path
from types import ModuleType
import sys
from .config import SOURCE_COMMIT

PREFIX='RBFLOW-V4/RBFLOW-V3/toycase/four_seed_dose_repair_20260926/'
SOURCES={
    'core':('engine/core.py','f36d807069604b1df09a87ce3331c9e99a0f60e9'),
    'aligned_core':('aligned_core.py','f85f0f288c66c20c95b15b2604701963f616da43'),
    'extraction':('interventions/budgeted_extraction_20260927/extraction.py','a3be06a6dca56e10ed806723544b3d665c3a5cd0'),
    'recovery':('interventions/budgeted_extraction_20260927/recovery.py','ba0fac4b27a81c2ddcceffc50e4f1583e3b2beb7'),
    'risk_calibration':('interventions/budgeted_extraction_20260927/risk_calibration.py','8084e73986388453fb2bfe2d8059f01693141b76'),
    'aligned_actor_guard':('aligned_actor_guard.py','45ca4177dc1f79aee61be2c6ec97aba8a461b9dd'),
}
RECEIPTS={}


def blob_id(data):
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()


def source_bytes(name):
    path,expected=SOURCES[name]
    vendor=Path(__file__).parent/'_upstream'/(name+'.py.txt')
    choices=[vendor]
    for root in Path(__file__).resolve().parents:
        choices.append(root/PREFIX/path)
    for p in choices:
        if p.is_file():
            raw=p.read_bytes()
            if blob_id(raw)!=expected:
                raise RuntimeError('Upstream source drift: '+str(p)+'; restore pinned '+SOURCE_COMMIT)
            return raw
    raise FileNotFoundError('Missing pinned '+name+'; run tools/vendor_sources.py --repo YOUR_REPO')


class Adapt(ast.NodeTransformer):
    """Only dimension plumbing and isolated intra-kernel imports are adapted."""
    def visit_ImportFrom(self,node):
        if node.module=='extraction': return None
        raise ValueError('Unexpected import inside selected numerical function: '+str(node.module))

    def visit_Tuple(self,node):
        node=self.generic_visit(node)
        if len(node.elts)==1 and isinstance(node.elts[0],ast.Constant) and node.elts[0].value==6:
            return ast.copy_location(ast.Tuple(elts=[ast.Attribute(value=ast.Name(id='cfg',ctx=ast.Load()),attr='obs_dim',ctx=ast.Load())],ctx=ast.Load()),node)
        return node


def numeric_module(name,selected,namespace,initialize=False):
    raw=source_bytes(name).decode('utf-8')
    if initialize:
        substitutions={
            '(9,cfg.hidden,cfg.hidden,2)':'(cfg.obs_dim+3,cfg.hidden,cfg.hidden,2)',
            '(8,cfg.hidden,cfg.hidden,cfg.horizon)':'(cfg.obs_dim+2,cfg.hidden,cfg.hidden,cfg.horizon)',
            '(8,cfg.hidden,cfg.hidden,1)':'(cfg.obs_dim+2,cfg.hidden,cfg.hidden,1)',
            'np.array([.10,-.50],np.float32)':'np.array(cfg.initial_mean,np.float32)',
        }
        for old,new in substitutions.items():
            if raw.count(old)!=1: raise ValueError('Initializer patch anchor changed: '+old)
            raw=raw.replace(old,new)
    tree=ast.parse(raw); nodes={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    missing=set(selected)-set(nodes)
    if missing: raise ValueError('Missing pinned definitions: '+repr(missing))
    out=[]; changes={}
    for n in selected:
        before=copy.deepcopy(nodes[n]); after=Adapt().visit(copy.deepcopy(before))
        changes[n]={'before_ast_sha256':hashlib.sha256(ast.dump(before).encode()).hexdigest(),
                    'adapted_ast_sha256':hashlib.sha256(ast.dump(after).encode()).hexdigest()}
        out.append(after)
    module=ModuleType('toydrive._ported_'+name); module.__dict__.update(namespace)
    module.__file__='<pinned-'+name+'>'
    sys.modules[module.__name__]=module
    exec(compile(ast.fix_missing_locations(ast.Module(body=out,type_ignores=[])),module.__file__,'exec'),module.__dict__)
    RECEIPTS[name]=dict(source_commit=SOURCE_COMMIT,git_blob=SOURCES[name][1],definitions=changes,
                        initializer_dimension_and_mean_adapter=initialize)
    return module
