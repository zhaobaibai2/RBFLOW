"""Explicit algorithm dispatch. No silent fallback to the user's Flow actor."""
from .config import ONLINE,OFFLINE


def module(cfg):
    if cfg.method in ONLINE:
        from . import td3
        return td3
    if cfg.method in OFFLINE:
        from . import fisor
        return fisor
    raise ValueError('Unknown algorithm')


def initialize(cfg,seed):return module(cfg).initialize(cfg,seed)
def action(state,obs,key,cfg,explore=False):return module(cfg).action(state,obs,key,cfg,explore)
def update(state,batch,cfg):return module(cfg).update(state,batch,cfg)
