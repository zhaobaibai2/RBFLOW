"""Independent functional-JAX Task-V1 implementation of FISOR's algorithm.

Read against author source ZhengYinan-AIR/FISOR@2097e8bbc96ef49183f22cb2a1b05948b5859ec0.
Not a vendored copy or an official reproduction. The upstream has no repository
LICENSE in the inspected master tree, so no upstream source files are bundled.
Preserves HJ feasibility backup, asymmetric value losses, feasibility/advantage
weighted DDPM and minqc/maxq extraction. Protocol differences are explicit.
"""
from functools import partial
import jax
import jax.numpy as jnp
from . import networks as N


def initialize(cfg,seed):
    keys=iter(jax.random.split(jax.random.PRNGKey(seed),20));w=cfg.width
    net=lambda a,b:N.mlp_init(next(keys),(a,w,w,b))
    actor=dict(fourier=jax.random.normal(next(keys),(1,cfg.time_dim//2))*.2,
        time=N.mlp_init(next(keys),(cfg.time_dim,128,128)),
        denoise=N.mlp_init(next(keys),(cfg.obs_dim+2+128,w,w,w,2)))
    qr=(net(cfg.obs_dim+2,1),net(cfg.obs_dim+2,1));qh=(net(cfg.obs_dim+2,1),net(cfg.obs_dim+2,1))
    vr=net(cfg.obs_dim,1);vh=net(cfg.obs_dim,1)
    return dict(actor=actor,target_actor=actor,qr=qr,target_qr=qr,qh=qh,target_qh=qh,vr=vr,vh=vh,
        actor_opt=N.adam_init(actor),qr_opt=N.adam_init(qr),qh_opt=N.adam_init(qh),
        vr_opt=N.adam_init(vr),vh_opt=N.adam_init(vh),rng=next(keys),
        normalizer=N.normalizer_init(cfg.obs_dim),updates=jnp.int32(0),actor_updates=jnp.int32(0))


def qvalue(p,x,a):return jnp.stack([N.mlp(q,jnp.concatenate((x,a),-1))[...,0] for q in p],-1)
def value(p,x):return N.mlp(p,x)[...,0]


def hj_target(event,next_value,boot,discount):
    """Signed feasibility backup; terminal danger stays +1, safe goal -1."""
    cost=2*event-1.
    return jnp.where(boot>0,(1-discount)*cost+discount*jnp.maximum(cost,next_value),cost)


def score(p,x,a,t):
    t=jnp.asarray(t,dtype=x.dtype)
    phase=2*jnp.pi*t[...,None]@p['fourier']
    embed=jnp.concatenate((jnp.cos(phase),jnp.sin(phase)),-1)
    embed=N.mlp(p['time'],embed,'mish')
    return N.mlp(p['denoise'],jnp.concatenate((a,embed,x),-1),'mish')


def schedule(steps):
    t=jnp.arange(1,steps+1,dtype=jnp.float32)
    alpha=jnp.exp(-.1/steps-.5*(10.-.1)*(2*t-1)/steps**2)
    return 1-alpha,alpha,jnp.cumprod(alpha)


def diffusion_sample(actor,x,key,cfg):
    beta,alpha,abar=schedule(cfg.diffusion_steps)
    key,noise=jax.random.split(key);a=jax.random.normal(noise,x.shape[:-1]+(2,))
    def step(carry,t):
        a,key=carry;key,noise=jax.random.split(key)
        eps=score(actor,x,a,jnp.full(x.shape[:-1],t,dtype=x.dtype))
        mean=(a-beta[t]/jnp.sqrt(1-abar[t])*eps)/jnp.sqrt(alpha[t])
        a=mean+(t>0)*jnp.sqrt(beta[t])*cfg.diffusion_temperature*jax.random.normal(noise,a.shape)
        return (jnp.clip(a,-1.,1.),key),None
    (a,_),_=jax.lax.scan(step,(a,key),jnp.arange(cfg.diffusion_steps-1,-1,-1))
    return a


@partial(jax.jit,static_argnames=('cfg','explore'))
def action(state,obs,key,cfg,explore=False):
    del explore
    x=N.normalize(state['normalizer'],obs)
    count=1 if cfg.method=='DIFFUSION_BC' else cfg.diffusion_candidates
    xx=jnp.broadcast_to(x[...,None,:],x.shape[:-1]+(count,cfg.obs_dim))
    actions=diffusion_sample(state['target_actor'],xx,key,cfg)
    if cfg.method=='DIFFUSION_BC':return actions[...,0,:]
    if cfg.extraction=='minqc':index=jnp.argmin(jnp.max(qvalue(state['target_qh'],xx,actions),-1),-1)
    else:index=jnp.argmax(jnp.min(qvalue(state['target_qr'],xx,actions),-1),-1)
    return jnp.take_along_axis(actions,index[...,None,None],axis=-2)[...,0,:]


def actor_update(s,b,cfg):
    key,kt,kn=jax.random.split(s['rng'],3);x=b['x'];a=b['action']
    _,_,abar=schedule(cfg.diffusion_steps)
    t=jax.random.randint(kt,(len(x),),0,cfg.diffusion_steps)
    eps=jax.random.normal(kn,a.shape)
    noisy=jnp.sqrt(abar[t,None])*a+jnp.sqrt(1-abar[t,None])*eps
    qr=jnp.min(qvalue(s['target_qr'],x,a),-1);vr=value(s['vr'],x)
    qh=jnp.max(qvalue(s['target_qh'],x,a),-1);vh=value(s['vh'],x)
    rw=jnp.exp(jnp.clip((qr-vr)*cfg.reward_temperature,-80.,jnp.log(100.)))
    cw=jnp.exp(jnp.clip((vh-qh)*cfg.cost_temperature,-80.,jnp.log(cfg.unsafe_weight_cap)))
    weights=jnp.where(vh>0.,cw,jnp.where(qh<=0.,rw,0.))
    if cfg.method=='DIFFUSION_BC':weights=jnp.ones_like(weights)
    weights=jax.lax.stop_gradient(weights)
    loss,g=jax.value_and_grad(lambda p:jnp.mean(weights*jnp.sum((score(p,x,noisy,t)-eps)**2,-1)))(s['actor'])
    actor,opt=N.adam(s['actor'],g,s['actor_opt'],cfg.lr)
    return dict(s,actor=actor,actor_opt=opt,target_actor=N.ema(s['target_actor'],actor,cfg.actor_tau),
                rng=key,actor_updates=s['actor_updates']+1),loss,jnp.mean(weights)


@partial(jax.jit,static_argnames=('cfg',))
def update(state,batch,cfg):
    # One-step batches use the exact Task transition/censor masks.
    b={k:v[:,0] for k,v in batch.items()}
    b=dict(b,x=N.normalize(state['normalizer'],b['x']),next_x=N.normalize(state['normalizer'],b['next_x']))
    s,aloss,weights=actor_update(state,b,cfg)
    s,aloss2,weights2=actor_update(s,b,cfg)
    mask=b['valid']*jnp.maximum(b['boot'],b['terminal'])
    qr=jax.lax.stop_gradient(jnp.min(qvalue(s['target_qr'],b['x'],b['action']),-1))
    def vr_loss(p):
        diff=qr-value(p,b['x'])
        return N.masked_mean(jnp.where(diff>0,cfg.reward_expectile,1-cfg.reward_expectile)*diff**2,mask)
    vl,g=jax.value_and_grad(vr_loss)(s['vr']);s['vr'],s['vr_opt']=N.adam(s['vr'],g,s['vr_opt'],cfg.lr)
    yr=jax.lax.stop_gradient(b['reward']+cfg.discount*b['boot']*value(s['vr'],b['next_x']))
    def qr_loss(p):return N.masked_mean(jnp.mean((qvalue(p,b['x'],b['action'])-yr[:,None])**2,-1),mask)
    ql,g=jax.value_and_grad(qr_loss)(s['qr']);s['qr'],s['qr_opt']=N.adam(s['qr'],g,s['qr_opt'],cfg.lr)
    s['target_qr']=N.ema(s['target_qr'],s['qr'],cfg.target_tau)
    qh=jax.lax.stop_gradient(jnp.max(qvalue(s['target_qh'],b['x'],b['action']),-1))
    def vh_loss(p):
        diff=qh-value(p,b['x'])
        return N.masked_mean(jnp.where(diff<0,cfg.cost_expectile,1-cfg.cost_expectile)*diff**2,mask)
    hl,g=jax.value_and_grad(vh_loss)(s['vh']);s['vh'],s['vh_opt']=N.adam(s['vh'],g,s['vh_opt'],cfg.lr)
    # HJ feasibility: +1 dangerous, -1 safe. Not an event probability.
    yh=jax.lax.stop_gradient(hj_target(b['cost'],value(s['vh'],b['next_x']),b['boot'],cfg.discount))
    def qh_loss(p):return N.masked_mean(jnp.mean((qvalue(p,b['x'],b['action'])-yh[:,None])**2,-1),mask)
    hql,g=jax.value_and_grad(qh_loss)(s['qh']);s['qh'],s['qh_opt']=N.adam(s['qh'],g,s['qh_opt'],cfg.lr)
    s['target_qh']=N.ema(s['target_qh'],s['qh'],cfg.target_tau)
    return dict(s,updates=s['updates']+1),jnp.stack((vl,ql,hl,hql,(aloss+aloss2)/2,(weights+weights2)/2,jnp.mean(mask)))
