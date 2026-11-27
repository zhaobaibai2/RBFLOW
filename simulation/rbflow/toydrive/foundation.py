"""Reward-only Flow actor-critic, on the same deployed multi-step Flow.

One-step Bellman regression + slow twin-Q targets; CFM regularization + Q
improvement. This is NOT a reproduction of FQL's separate one-step actor.
Risk never enters this objective, action sampling, or the ordinary RNG stream.
"""
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
from . import kernels as K
from .collect import key_for
from .transitions import append_transition_replay


def append_replay(previous,data,capacity,success_fraction=0.25):
    """Recent FIFO plus a bounded older-success retention slice; no duplicates.

    This is retention, NOT an unbiased reservoir and NOT success-only training.
    'success' is an observed safe arrival, never a high-return proxy.
    """
    if capacity<1 or not 0<=success_fraction<1:
        raise ValueError('Invalid replay capacity/fraction')
    if previous is not None and set(previous)!=set(data):
        raise ValueError('Replay schema changed; do not reuse old replay silently')
    joined={k:np.asarray(v) if previous is None else np.concatenate((previous[k],v)) for k,v in data.items()}
    n=len(joined['x'])
    if any(len(v)!=n for v in joined.values()):raise ValueError('Replay columns differ in length')
    # Never let success-retained arrays masquerade as probability replay.
    if 'retention_policy' in joined and success_fraction>0:
        joined['retention_policy']=np.full(n,'success_retention_v1',dtype='U32')
    if n<=capacity:return joined
    recent_n=max(1,int(capacity*(1-success_fraction)))
    recent=np.arange(n-recent_n,n)
    success=np.asarray(joined.get('success',np.zeros(n)),bool)
    protected=np.flatnonzero(success[:n-recent_n])[-(capacity-recent_n):] if capacity>recent_n else np.empty(0,int)
    chosen=np.concatenate((protected,recent))
    if len(chosen)<capacity:
        rest=np.setdiff1d(np.arange(n-recent_n),protected,assume_unique=True)
        chosen=np.concatenate((rest[-(capacity-len(chosen)):],chosen))
    ids=np.sort(chosen)
    return {k:v[ids] for k,v in joined.items()}


@partial(jax.jit,static_argnames=('cfg','steps','batch_size'))
def _ordinary_fit(state,data,cfg,key,steps,batch_size):
    def update(carry,_):
        actor,ao,q,qo,target_q,key=carry
        key,ki,kz,kt,kn,ka=jax.random.split(key,6)
        ids=jax.random.randint(ki,(batch_size,),0,len(data['x']))
        x=data['x'][ids];action=data['action'][ids]
        nx=data['next_x'][ids]
        next_action=K.c.flow(actor,nx,jax.random.normal(kn,action.shape),cfg)
        bootstrap=K.c.q_score(target_q,nx,next_action)
        # A time limit/collector quota is NOT a true terminal state.
        y=jax.lax.stop_gradient(data['reward'][ids]+cfg.gamma*(1-data['terminated'][ids])*bootstrap)
        def qloss(qp):
            pred=jax.vmap(lambda p:K.c.mlp(p,jnp.concatenate((x,action),-1)))(qp)[...,0]
            return K.huber(pred-y[None],cfg.q_huber_delta).mean()
        ql,qg=jax.value_and_grad(qloss)(q)
        q,qo,qn=K.c.adam(q,qg,qo,cfg.lr)
        target_q=jax.tree_util.tree_map(lambda old,new:(1-cfg.target_tau)*old+cfg.target_tau*new,target_q,q)
        target=jnp.arctanh(jnp.clip(action,-.999,.999))
        noise=jax.random.normal(kz,target.shape);t=jax.random.uniform(kt,(batch_size,1))
        bridge=(1-t)*noise+t*target
        policy_noise=jax.random.normal(ka,target.shape)
        # A positive, frozen minibatch scale changes only this auxiliary actor
        # objective. Q values used by the formal p-star keep their reward units.
        q_scale=jax.lax.stop_gradient(jnp.maximum(jnp.mean(jnp.abs(K.c.q_score(q,x,action))),1.))
        def loss(p):
            error=K.c.velocity(p,x,bridge,t,cfg)-(target-noise)
            cfm=jnp.mean(error**2)
            generated=K.c.flow(p,x,policy_noise,cfg)
            improvement=-K.c.q_score(q,x,generated).mean()/q_scale
            return cfm+cfg.foundation_q_weight*improvement,jnp.array([cfm,improvement])
        def actor_update(_):
            (al,parts),ag=jax.value_and_grad(loss,has_aux=True)(actor)
            p,opt,norm=K.c.adam(actor,ag,ao,cfg.actor_lr)
            return p,opt,al,parts,norm,jnp.asarray(1.)
        def actor_skip(_):return actor,ao,jnp.asarray(0.),jnp.zeros(2),jnp.asarray(0.),jnp.asarray(0.)
        actor,ao,al,parts,an,did=jax.lax.cond(qo[2]%cfg.policy_delay==0,actor_update,actor_skip,operand=None)
        return (actor,ao,q,qo,target_q,key),jnp.array([al,ql,an,qn,parts[0],parts[1],did])
    (actor,ao,q,qo,target_q,key),logs=jax.lax.scan(update,
        (state['actor'],state['actor_opt'],state['q'],state['q_opt'],state['target_q'],key),None,length=steps)
    return dict(state,actor=actor,actor_opt=ao,q=q,q_opt=qo,target_q=target_q),logs


def fit_ordinary(state,replay,cfg,round_index,settings):
    required=('x','action','next_x','reward','terminated')
    if not all(k in replay for k in required) or 'target_q' not in state:
        raise ValueError('Compact actor-critic needs new transition masks and target-Q state; start a new base')
    data={k:np.asarray(replay[k],np.float32) for k in required}
    if len(data['x'])==0 or any(len(v)!=len(data['x']) for v in data.values()):
        raise ValueError('Empty/inconsistent ordinary replay')
    if np.any((data['terminated']!=0)&(data['terminated']!=1)):
        raise ValueError('terminated must be a true-terminal 0/1 mask')
    K.finite(data)
    before=K.c.digest((state['risk'],state['prior'],state['risk_opt'],state['risk_calibration'],state['key']))
    new,logs=_ordinary_fit(state,jax.tree_util.tree_map(jnp.asarray,data),cfg,
        key_for(cfg.seed,0x43464D,round_index),int(settings['updates']),int(settings['batch_size']))
    if before!=K.c.digest((new['risk'],new['prior'],new['risk_opt'],new['risk_calibration'],new['key'])):
        raise AssertionError('Ordinary learner modified Risk/prior/shared RNG')
    K.finite(new);logs=np.asarray(logs)
    return new,logs,dict(objective='q_regularized_cfm_actor_critic',risk_in_actor_objective=False,
        replay_transitions=len(data['x']),critic_updates=len(logs),actor_updates=int(logs[:,6].sum()),
        foundation_q_weight=cfg.foundation_q_weight,policy_delay=cfg.policy_delay,
        actor_before=K.c.digest(state['actor']),actor_after=K.c.digest(new['actor']))


def fit_auxiliary_risk(state,batch,cfg,round_index):
    K.validate_batch(batch,cfg)
    if batch.actor_hash!=K.c.digest(state['actor']):raise ValueError('Risk auxiliary data has stale continuation')
    before=K.c.digest((state['actor'],state['actor_opt'],state['q'],state['q_opt'],state['target_q'],state['prior'],state['key']))
    independent=dict(state,key=key_for(cfg.seed,0x5249534B,round_index))
    fitted,logs=K._fit(independent,jax.tree_util.tree_map(jnp.asarray,batch.arrays),
                       jax.tree_util.tree_map(jnp.asarray,batch.arrays),cfg)
    new=dict(state,risk=fitted['risk'],risk_opt=fitted['risk_opt'])
    if before!=K.c.digest((new['actor'],new['actor_opt'],new['q'],new['q_opt'],new['target_q'],new['prior'],new['key'])):
        raise AssertionError('Auxiliary Risk affected ordinary learning')
    return new,np.asarray(logs)
