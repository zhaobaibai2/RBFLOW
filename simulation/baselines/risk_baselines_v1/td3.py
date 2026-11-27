"""JAX Task-V1 adaptations of TD3-Lag and FCSRL+TD3-Lag (ICML 2024).

Algorithm reference: czp16/FCSRL@d882b91054d52c7a63a18a21f7db67bbbed82b63.
Changed: functional JAX, episode-aware sequence sampling, Task-V1 boundaries,
explicit cost units/PID calibration and portable checkpointing. See ADAPTATION.md.
The encoder-only auxiliary optimization in that source is preserved by default.
SPDX-License-Identifier: Apache-2.0
"""
from functools import partial
import jax
import jax.numpy as jnp
from . import networks as N


def initialize(cfg,seed):
    keys=iter(jax.random.split(jax.random.PRNGKey(seed),24)); w=cfg.width; z=cfg.latent_dim
    def net(a,b): return N.mlp_init(next(keys),(a,w,w,b))
    enc=dict(zs=net(cfg.obs_dim,z),zsa=net(z+2,z),head=net(z,cfg.buckets),
             proj=net(z,z//2),post=N.mlp_init(next(keys),(z//2,z//2)))
    if cfg.features:
        actor=dict(raw=N.mlp_init(next(keys),(cfg.obs_dim,w)),net=net(w+z,2))
        def critic(): return dict(raw=N.mlp_init(next(keys),(cfg.obs_dim+2,w)),net=net(w+2*z,1))
    else:
        actor=net(cfg.obs_dim,2)
        def critic(): return net(cfg.obs_dim+2,1)
    qr=(critic(),critic()); qc=(critic(),critic())
    return dict(actor=actor,qr=qr,qc=qc,encoder=enc,target_actor=actor,
        target_qr=qr,target_qc=qc,fixed_encoder=enc,
        actor_opt=N.adam_init(actor),qr_opt=N.adam_init(qr),qc_opt=N.adam_init(qc),
        encoder_opt=N.adam_init(enc),updates=jnp.int32(0),actor_updates=jnp.int32(0),
        rng=next(keys),normalizer=N.normalizer_init(cfg.obs_dim),
        pid=dict(integral=jnp.float32(0),last_error=jnp.float32(0),multiplier=jnp.float32(0),updates=jnp.int32(0)))


def zs(enc,x): return N.l1norm(N.mlp(enc['zs'],x))
def zsa(enc,z,a): return N.mlp(enc['zsa'],jnp.concatenate((z,a),axis=-1))


def policy(params,enc,x,cfg):
    if cfg.features:
        inp=jnp.concatenate((N.l1norm(N.mlp(params['raw'],x)),zs(enc,x)),axis=-1)
        return jnp.tanh(N.mlp(params['net'],inp))
    return jnp.tanh(N.mlp(params,x))


def critic(params,enc,x,a,cfg):
    sa=jnp.concatenate((x,a),axis=-1)
    if cfg.features:
        z=zs(enc,x); za=zsa(enc,z,a)
        vals=[N.mlp(p['net'],jnp.concatenate((N.l1norm(N.mlp(p['raw'],sa)),z,za),axis=-1))[...,0] for p in params]
    else: vals=[N.mlp(p,sa)[...,0] for p in params]
    return jnp.stack(vals,axis=-1)


@partial(jax.jit,static_argnames=('cfg','explore'))
def action(state,obs,key,cfg,explore=False):
    x=N.normalize(state['normalizer'],obs)
    a=policy(state['actor'],state['fixed_encoder'],x,cfg)
    if explore: a=a+cfg.exploration_noise*jax.random.normal(key,a.shape)
    return jnp.clip(a,-1.,1.)


def sequence_targets(state,batch,cfg,key):
    x=N.normalize(state['normalizer'],batch['next_x'])
    enc=state['fixed_encoder']; a=policy(state['target_actor'],enc,x,cfg)
    a=jnp.clip(a+jnp.clip(cfg.policy_noise*jax.random.normal(key,a.shape),-cfg.noise_clip,cfg.noise_clip),-1.,1.)
    vr=jnp.min(critic(state['target_qr'],enc,x,a,cfg),axis=-1)
    vc=jnp.max(critic(state['target_qc'],enc,x,a,cfg),axis=-1)
    vf=N.categorical_mean(N.mlp(state['encoder']['head'],zs(enc,x)),cfg.bucket_low,cfg.bucket_high)
    rr,cc,ff=vr[:,-1],vc[:,-1],vf[:,-1]
    valid=jnp.ones_like(rr); rewards=[];costs=[];feasis=[];eligible=[]
    for t in reversed(range(cfg.nstep)):
        boot=batch['boot'][:,t]; terminal=batch['terminal'][:,t]
        rr=batch['reward'][:,t]+cfg.discount*boot*rr
        cc=batch['cost'][:,t]+cfg.discount*boot*cc
        ff=jnp.maximum(batch['cost'][:,t],cfg.feasibility_discount*boot*ff)
        # Do not turn an unknown collector/time-limit tail into a safe terminal.
        valid=batch['valid'][:,t]*(terminal+(1-terminal)*boot*valid)
        rewards.append(rr);costs.append(cc);feasis.append(ff);eligible.append(valid)
    stack=lambda values:jax.lax.stop_gradient(jnp.stack(values[::-1],axis=1))
    return tuple(stack(a) for a in (rewards,costs,feasis,eligible))


@partial(jax.jit,static_argnames=('cfg',))
def update(state,batch,cfg):
    key,nextkey=jax.random.split(state['rng'])
    yr,yc,yf,eligible=sequence_targets(state,batch,cfg,key)
    x=N.normalize(state['normalizer'],batch['x']); nx=N.normalize(state['normalizer'],batch['next_x'])
    s=dict(state,rng=nextkey)
    dynloss=jnp.float32(0);feasiloss=jnp.float32(0)
    if cfg.features:
        def encoder_loss(enc):
            z=zs(enc,x[:,0]); dyn=jnp.float32(0); feasi=jnp.float32(0); den=jnp.float32(0)
            for t in range(cfg.unroll):
                z=zsa(enc,z,batch['action'][:,t])
                predicted=N.mlp(enc['post'],N.mlp(enc['proj'],z))
                target=jax.lax.stop_gradient(N.mlp(enc['proj'],zs(s['fixed_encoder'],nx[:,t])))
                cosine=jnp.sum(predicted*target,axis=-1)/jnp.maximum(jnp.linalg.norm(predicted,axis=-1)*jnp.linalg.norm(target,axis=-1),1e-8)
                mask=eligible[:,t]
                dyn+=jnp.sum(-cosine*mask)
                feasi+=jnp.sum(N.categorical_loss(N.mlp(enc['head'],z),yf[:,t],cfg.bucket_low,cfg.bucket_high)*mask)
                den+=jnp.sum(mask)
            dyn=dyn/jnp.maximum(den,1);feasi=feasi/jnp.maximum(den,1)
            return cfg.dynamics_weight*dyn+cfg.feasibility_weight*feasi,(dyn,feasi)
        (_, (dynloss,feasiloss)),grad=jax.value_and_grad(encoder_loss,has_aux=True)(s['encoder'])
        if not cfg.train_auxiliary_heads:
            grad=dict(grad,**{k:jax.tree_util.tree_map(jnp.zeros_like,grad[k]) for k in ('head','proj','post')})
        s['encoder'],s['encoder_opt']=N.adam(s['encoder'],grad,s['encoder_opt'],cfg.lr)
    sx=x[:,0]; a=batch['action'][:,0]; mask=eligible[:,0]
    def loss_q(params,y):
        q=critic(params,s['fixed_encoder'],sx,a,cfg)
        return N.masked_mean(jnp.sum((q-y[:,None])**2,axis=-1),mask)
    qr_loss,g=jax.value_and_grad(loss_q)(s['qr'],yr[:,0]);s['qr'],s['qr_opt']=N.adam(s['qr'],g,s['qr_opt'],cfg.lr)
    qc_loss,g=jax.value_and_grad(loss_q)(s['qc'],yc[:,0]);s['qc'],s['qc_opt']=N.adam(s['qc'],g,s['qc_opt'],cfg.lr)
    def actor_update(s):
        def loss_actor(p):
            acts=policy(p,s['fixed_encoder'],sx,cfg)
            qr=critic(s['qr'],s['fixed_encoder'],sx,acts,cfg).mean(-1)
            qc=critic(s['qc'],s['fixed_encoder'],sx,acts,cfg).mean(-1)
            lam=s['pid']['multiplier'] if cfg.constrained else 0.
            return jnp.mean(-qr+lam*qc)
        loss,g=jax.value_and_grad(loss_actor)(s['actor'])
        p,opt=N.adam(s['actor'],g,s['actor_opt'],cfg.lr)
        return dict(s,actor=p,actor_opt=opt,actor_updates=s['actor_updates']+1,
            target_actor=N.ema(s['target_actor'],p,cfg.target_tau),
            target_qr=N.ema(s['target_qr'],s['qr'],cfg.target_tau),
            target_qc=N.ema(s['target_qc'],s['qc'],cfg.target_tau),
            fixed_encoder=N.ema(s['fixed_encoder'],s['encoder'],cfg.encoder_target_tau)),loss
    s,aloss=jax.lax.cond(s['updates']%cfg.policy_delay==0,actor_update,lambda z:(z,jnp.float32(0)),s)
    s=dict(s,updates=s['updates']+1)
    return s,jnp.stack((qr_loss,qc_loss,aloss,dynloss,feasiloss,jnp.mean(mask),s['pid']['multiplier']))


@partial(jax.jit,static_argnames=('cfg',))
def update_pid(state,episode_discounted_cost,cfg):
    if not cfg.constrained:return state
    p=state['pid'];err=episode_discounted_cost-cfg.cost_limit
    integ=jnp.maximum(-.3/cfg.lagrangian_ki,p['integral']+err)
    lam=jnp.clip(cfg.lagrangian_kp*err+cfg.lagrangian_ki*integ+
                 cfg.lagrangian_kd*jnp.maximum(err-p['last_error'],0.),0.,cfg.lagrangian_max)
    return dict(state,pid=dict(integral=integ,last_error=err,multiplier=lam,updates=p['updates']+1))


@partial(jax.jit,static_argnames=('cfg',))
def behavior_clone(state,x,a,cfg):
    x=N.normalize(state['normalizer'],x)
    loss,g=jax.value_and_grad(lambda p:jnp.mean((policy(p,state['fixed_encoder'],x,cfg)-a)**2))(state['actor'])
    p,opt=N.adam(state['actor'],g,state['actor_opt'],cfg.lr)
    return dict(state,actor=p,actor_opt=opt,target_actor=p),loss
