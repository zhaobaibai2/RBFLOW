"""Research probe: subtract neutral self-fit gradient from one real p-star solve."""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from diagnose_mstep_solver import load_checked_checkpoint


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--refit-result',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    from offline_lab.common import Evidence,configure,install_guard,write
    install_guard(); runtime=configure('cuda')
    import jax
    import jax.numpy as jnp
    from offline_lab.experiments import projection_measure,freeze_dev_dual
    from toydrive import kernels as K
    from toydrive.replay_kernels import build_target_from_states

    @partial(jax.jit,static_argnames=('cfg',))
    def fit(state,bank,cfg,reference_actor):
        def update(carry,_):
            actor,opt,key=carry
            key,ki,kz,kt=jax.random.split(key,4)
            ids=jax.random.randint(ki,(cfg.batch_parents,),0,len(bank['x']))
            target=jnp.arctanh(jnp.clip(bank['target'][ids],-.999,.999))
            noise=jax.random.normal(kz,target.shape)
            time=jax.random.uniform(kt,target.shape[:-1]+(1,))
            x=jnp.broadcast_to(bank['x'][ids,None],target.shape[:-1]+(cfg.obs_dim,))
            bridge=(1-time)*noise+time*target
            ref_target=jnp.arctanh(jnp.clip(bank['reference_target'][ids],-.999,.999))
            ref_bridge=(1-time)*noise+time*ref_target
            base_v=jax.lax.stop_gradient(K.c.velocity(reference_actor,x,ref_bridge,time,cfg))
            contrast=jax.lax.stop_gradient(bank['p'][ids]-1./bank['p'].shape[1])
            def loss(p):
                error=K.c.velocity(p,x,bridge,time,cfg)-(target-noise)
                centered=(contrast*jnp.mean(error**2,-1)).sum(-1).mean()
                drift=jnp.mean((K.c.velocity(p,x,ref_bridge,time,cfg)-base_v)**2)
                return centered+cfg.cfm_reference_weight*drift,(centered,drift)
            (value,terms),gradient=jax.value_and_grad(loss,has_aux=True)(actor)
            actor,opt,_=K.c.adam(actor,gradient,opt,cfg.actor_lr)
            return (actor,opt,key),(value,terms[0],terms[1])
        (actor,opt,key),trace=jax.lax.scan(update,(state['actor'],state['actor_opt'],state['key']),None,
                                           length=cfg.actor_steps)
        return dict(state,actor=actor,actor_opt=opt,key=key),trace

    ev=Evidence();base,cfg=load_checked_checkpoint(args.checkpoint,ev)
    refit=ev.json(args.refit_result);states={}
    for split,paths in refit['chosen_trajectory_paths'].items():
        rows=[]
        for path in paths:
            with np.load(ev.touch(path),allow_pickle=False) as source:
                rows.append(source['x'][len(source['x'])//2])
        states[split]=np.asarray(rows,np.float32)
    before_hash=K.c.digest(base)
    arms={}
    for method,steps in (('euler',16),('rk4',32)):
        arm_cfg=replace(cfg,flow_solver_steps=steps,flow_solver_method=method)
        train=build_target_from_states(base,states['train'],arm_cfg,'full_cfm',0)
        dev=freeze_dev_dual(build_target_from_states(base,states['validation'],arm_cfg,'full_cfm',0),
                            train,arm_cfg,'full_cfm')
        reference=K.make_cfm_reference(base,train,arm_cfg,0)
        bank={k:jnp.asarray(train.arrays[k]) for k in ('x','target','p')}
        bank['reference_target']=jnp.asarray(reference.arrays['reference_target'])
        proposal,logs=fit(base,bank,arm_cfg,reference.actor)
        if K.critic_hash(proposal)!=K.critic_hash(base):raise AssertionError('Critics moved')
        before_train=projection_measure(base,base,train,arm_cfg,820971)
        before_dev=projection_measure(base,base,dev,arm_cfg,820972)
        after_train=projection_measure(base,proposal,train,arm_cfg,820971)
        after_dev=projection_measure(base,proposal,dev,arm_cfg,820972)
        arms[f'{method}{steps}']=dict(
            target_tv=float(np.mean(.5*np.abs(np.asarray(train.arrays['p'])-1/cfg.particles).sum(1))),
            train_energy_before=before_train['energy']['mean'],train_energy_after=after_train['energy']['mean'],
            dev_energy_before=before_dev['energy']['mean'],dev_energy_after=after_dev['energy']['mean'],
            dev_predicted_utility_delta=after_dev['predicted_utility_delta']['mean'],
            final_centered_loss=float(logs[1][-1]),final_reference_loss=float(logs[2][-1]),
            actor_changed=K.c.digest(proposal['actor'])!=K.c.digest(base['actor']))
        print(method,steps,arms[f'{method}{steps}']['dev_energy_after'],flush=True)
    if K.c.digest(base)!=before_hash:raise AssertionError('Source mutated')
    write(args.out,dict(schema='mstep-centered-proposal-v1',runtime=runtime,
        environment_steps=0,scope='Unguarded research probe; signed contrast not approved for production',
        model_promoted=False,arms=arms))
    ev.finish(args.out.with_name(args.out.stem+'_inputs.json'))


if __name__=='__main__':main()
