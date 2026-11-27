"""Driving kernels: versioned Flow solve and unchanged hazard/U definitions.

The pinned velocity source and normalized SiLU actor mapping remain unchanged.
New compact learning uses versioned pooled evaluators, masked CDF contrasts,
KL-bounded empirical targets and frozen-reference weighted CFM.
"""
from dataclasses import dataclass, asdict, replace
from functools import partial
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import linear_sum_assignment
from .config import Algorithm, identity
from .sources import numeric_module, RECEIPTS
from .learning import temperature_target, weighted_energy, masked_cdf_contrast

BASE=dict(np=np,jax=jax,jnp=jnp,partial=partial,hashlib=__import__('hashlib'),linear_sum_assignment=linear_sum_assignment)
c=numeric_module('core', ['digest','mlp','init_mlp','adam_init','adam','initialize','velocity','flow','q_score','pstar','actor_loss','fit_actor'],BASE,initialize=True)


def normalized_mlp(params,x):
    """Parameter-free LayerNorm then SiLU; linear output keeps reward units."""
    for i,(w,b) in enumerate(params):
        x=x@w+b
        if i+1<len(params):
            centered=x-x.mean(axis=-1,keepdims=True)
            x=jax.nn.silu(centered*jax.lax.rsqrt(jnp.mean(centered**2,axis=-1,keepdims=True)+1e-5))
    return x


c.mlp=normalized_mlp
_legacy_flow=c.flow


def configured_flow(actor,x,z,cfg):
    """Use one registered solve for candidate, training, and deployed actions."""
    if cfg.flow_solver_steps is None:
        return _legacy_flow(actor,x,z,cfg)
    from .flow_solver import actions
    return actions(actor,x,z,cfg,steps=cfg.flow_solver_steps,method=cfg.flow_solver_method)


c.flow=configured_flow
RECEIPTS['driving_revision']=dict(version='compact-v4-fixed-cfm-solve',hidden='parameter_free_layernorm_silu',
    q_loss='compact_replay_bellman_plus_branch_contrast;legacy_level_plus_contrast',risk_contrast='known_action_subset',
    actor_extraction='explicit_endpoint_or_fixed_solve_reference_weighted_cfm',
    actor_mapping='compact-v1-unchanged',old_checkpoint_compatible='explicit_realignment_migration_only')


def finite(tree):
    if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(tree)):
        raise FloatingPointError('Nonfinite numerical state')


def huber(error,delta=10.):
    absolute=jnp.abs(error);quadratic=jnp.minimum(absolute,delta)
    return .5*quadratic**2+delta*(absolute-quadratic)


def remaining_steps(x,cfg):
    return jnp.full(x.shape[:-1],cfg.horizon,dtype=jnp.int32)


def cumulative_members(train,prior,x,actions,cfg,calibration=0.):
    logits=a.supported_logits(train,prior,x,actions,cfg,calibration)
    return -jnp.expm1(jnp.cumsum(jax.nn.log_sigmoid(-logits),axis=-1))


def q_loss(params,batch,cfg=None,contrast=False):
    xx=jnp.broadcast_to(batch['x'][:,None],batch['actions'].shape[:-1]+(batch['x'].shape[-1],))
    pred=jax.vmap(lambda pp:c.mlp(pp,jnp.concatenate((xx,batch['actions']),axis=-1)))(params)[...,0]
    valid=batch['q_valid'][None].astype(pred.dtype)
    error=pred-batch['returns'][None]
    delta=10. if cfg is None else cfg.q_huber_delta
    coefficient=1. if cfg is None else cfg.q_contrast_weight
    level=(huber(error,delta)*valid).sum()/jnp.maximum(valid.sum()*pred.shape[0],1)
    count=valid.sum(-1,keepdims=True)
    center=(error*valid).sum(-1,keepdims=True)/jnp.maximum(count,1)
    informative=valid*(count>=2)
    difference=(huber(error-center,delta)*informative).sum()/jnp.maximum(informative.sum()*pred.shape[0],1)
    # Compact alignment keeps return levels on ordinary transition replay.
    # Sparse branch MC/tail labels teach differences, not a new global level.
    return coefficient*difference if contrast else level+coefficient*difference


c.q_loss=q_loss


def survival_terms(params,prior,b,cfg,calibration=0.):
    xx=jnp.broadcast_to(b['x'][:,None],b['actions'].shape[:-1]+(cfg.obs_dim,))
    logits=a.supported_logits(params,prior,xx,b['actions'],cfg,calibration)
    bins=jnp.arange(1,cfg.horizon+1)
    event=b['has_event'][...,None,None];time=b['event_time'][...,None,None]
    observed=b['observed'][...,None,None]
    survived=bins<=jnp.where(event,time-1,observed)
    happened=event&(bins==time)
    losses=(jnp.where(survived,jax.nn.softplus(logits),0.)+
            jnp.where(happened,jax.nn.softplus(-logits),0.)).sum(-1)
    weights=b['weights'][:,None,:]*(survived|happened).any(-1)
    # Challenge states train action contrasts, not the natural probability NLL.
    if 'sampling_kind' in b:
        weights=weights*(b['sampling_kind']==0)[:,None,None]
    counts=weights.sum((0,1));per=(losses*weights).sum((0,1))/jnp.maximum(counts,1)
    return jnp.where(counts>0,per,0.).sum()/jnp.maximum((counts>0).sum(),1),counts>0


def risk_contrast_loss(params,prior,b,cfg,calibration=0.):
    xx=jnp.broadcast_to(b['x'][:,None],b['actions'].shape[:-1]+(cfg.obs_dim,))
    f=cumulative_members(params,prior,xx,b['actions'],cfg,calibration)
    bins=jnp.arange(1,cfg.horizon+1)
    y=(b['has_event'][...,None]&(bins>=b['event_time'][...,None])).astype(f.dtype)
    error=f-y[...,None,:]
    return masked_cdf_contrast(error,b['cdf_known'],b['weights'],jnp)



def learning_terms(params,prior,b,cfg,calibration=0.):
    nll,active=survival_terms(params,prior,b,cfg,calibration)
    contrast=risk_contrast_loss(params,prior,b,cfg,calibration)
    # A head with challenge contrasts but no natural NLL still needs updating.
    valid=(b['cdf_known'].sum(axis=1)>=2).any(-1)
    active=active|((cfg.risk_contrast_weight>0)&((b['weights']*valid[:,None]).sum(0)>0))
    return nll+cfg.risk_contrast_weight*contrast,active


def occupancy_terms(params,prior,b,cfg,calibration=0.):
    n,w,_=b['x'].shape
    valid=b['valid'].astype(jnp.float32)
    weights=(b['weights'][:,None,:]*valid[:,:,None]/jnp.maximum(valid.sum(1),1.)[:,None,None]).reshape(n*w,cfg.heads)
    flat=dict(x=b['x'].reshape(n*w,cfg.obs_dim),actions=b['actions'].reshape(n*w,1,2),weights=weights)
    for key in ('has_event','event_time','observed'):
        flat[key]=b[key].reshape(n*w,1)
    return survival_terms(params,prior,flat,cfg,calibration)


a=numeric_module('aligned_core',['supported_logits','risk_components','risk_score','priority_from_curve','corrected_priority','utility'],
                  dict(BASE,c=c,cumulative_members=cumulative_members,remaining_steps=remaining_steps))
a.finite=finite;a.remaining_steps=remaining_steps;a.cfg_hash=lambda cfg:identity(asdict(cfg))
guard=numeric_module('aligned_actor_guard',['limit_for_round','endpoint_motion','backtrack','validate_trace'],
                      dict(np=np,MAX_ENDPOINT_RMS=.025,MAX_ATTEMPTS=8,WARMUP_ROUNDS=16,WARMUP_ENDPOINT_RMS=.05))
a.guard=guard


def endpoints(actor,x,noise,cfg,chunk=None):
    size=chunk or cfg.batch_parents
    if len(x)==0:raise ValueError('No states for endpoint sampling')
    return np.concatenate([np.asarray(c.flow(actor,jnp.broadcast_to(jnp.asarray(x[s:s+size])[:,None],
                         noise[s:s+size].shape[:-1]+(cfg.obs_dim,)),jnp.asarray(noise[s:s+size]),cfg))
                         for s in range(0,len(x),size)],axis=0)


k=SimpleNamespace(endpoints=endpoints)
m=SimpleNamespace(finite=lambda v: np.asarray(v) if np.isfinite(np.asarray(v)).all() else (_ for _ in ()).throw(ValueError('Nonfinite endpoints')))
extract=numeric_module('extraction',['geometry','gradient','adam_proposal','fit_stepwise'],dict(BASE,a=a,c=c,k=k,m=m))
recover=numeric_module('recovery',['full_bank_gradient','direction_dot','risk_profile','fit_recover','validate_counts'],
                      dict(BASE,a=a,c=c,k=k,gradient=extract.gradient,adam_proposal=extract.adam_proposal,geometry=extract.geometry))
calibrate=numeric_module('risk_calibration',['parent_split','split_batch','_hazard_arrays','_sigmoid','_parent_metrics','_gradient','calibrate_heldout'],
                        dict(BASE,a=a,c=c,CALIBRATION_FRACTION=.20,INTERCEPT_PRIOR_STD=.75,INTERCEPT_LIMIT=2.,BISECTION_STEPS=80))


def initialize(cfg):
    if cfg.obs_dim<=0:raise ValueError('Observation schema must be bound before initialization')
    state=c.initialize(cfg)
    return dict(state,target_q=state['q'],risk_calibration=jnp.asarray(0.,jnp.float32))


def act(state,obs,cfg,key):
    return np.asarray(c.flow(state['actor'],jnp.asarray(obs)[None],jax.random.normal(key,(1,2)),cfg))[0]


@dataclass(frozen=True)
class Batch:
    arrays: dict
    actor_hash: str
    round_index: int
    tail_hash: str=''
    auxiliary: dict | None=None


def validate_batch(batch,cfg):
    b=batch.arrays;n=len(b['x']);shape=(n,cfg.branch_actions)
    if n==0 or np.shape(b['x'])!=(n,cfg.obs_dim) or np.shape(b['actions'])!=shape+(2,):
        raise ValueError('Driving batch dimensions differ from registration')
    for key in ('returns','q_valid','has_event','event_time','observed'):
        if np.shape(b[key])!=shape:raise ValueError('Bad branch field '+key)
    if np.shape(b['cdf_known'])!=shape+(cfg.horizon,) or np.shape(b['weights'])!=(n,cfg.heads):
        raise ValueError('Invalid CDF/bootstrap dimensions')
    finite(b)
    has=np.asarray(b['has_event'],bool);t=np.asarray(b['event_time']);obs=np.asarray(b['observed'])
    if np.any(obs<0) or np.any(obs>cfg.horizon) or np.any(has&((t<1)|(t>obs))):
        raise ValueError('Invalid survival/censor times')
    if np.any(np.asarray(b['weights'])<0):raise ValueError('Negative bootstrap weights')
    if np.mean(b['q_valid'])<cfg.min_q_valid_fraction:raise ValueError('Insufficient valid Q targets')
    if batch.auxiliary is not None:
        ab=batch.auxiliary;pn,w,d=ab['x'].shape
        if d!=cfg.obs_dim or ab['actions'].shape!=(pn,w,2) or ab['valid'].shape!=(pn,w) or ab['weights'].shape!=(pn,cfg.heads):
            raise ValueError('Bad Raw-window shapes')
        finite(ab)


@partial(jax.jit,static_argnames=('cfg','train_risk'))
def _fit(state,data,risk_data,cfg,train_risk=True,risk_scale=1.,auxiliary=None,replay_data=None):
    def update(carry,_):
        rp,ro,qp,qo,tq,key=carry;key,qk,rk,ak=jax.random.split(key,4)
        qi=jax.random.randint(qk,(cfg.batch_parents,),0,len(data['x']))
        ri=jax.random.randint(rk,(cfg.batch_parents,),0,len(risk_data['x']))
        qb=jax.tree_util.tree_map(lambda v:v[qi],data);rb=jax.tree_util.tree_map(lambda v:v[ri],risk_data)
        if auxiliary is not None:
            ai=jax.random.randint(ak,(cfg.batch_parents,),0,len(auxiliary['x']))
            ab=jax.tree_util.tree_map(lambda v:v[ai],auxiliary)
        def objective(params):
            loss,active=learning_terms(params,state['prior'],rb,cfg,state['risk_calibration'])
            if auxiliary is not None and cfg.occupancy_nll_weight>0:
                ol,oa=occupancy_terms(params,state['prior'],ab,cfg,state['risk_calibration'])
                loss=loss+cfg.occupancy_nll_weight*ol;active=active|oa
            return loss,active
        (rl,active),rg=jax.value_and_grad(objective,has_aux=True)(rp)
        def q_objective(params):
            if replay_data is None:
                return q_loss(params,qb,cfg)  # Preserve the legacy recipe.
            # Reuse the foundation's Bellman semantics and frozen Raw actor.
            # The slow TD target is NOT the fixed branch-label tail teacher.
            ik,nk=jax.random.split(jax.random.fold_in(qk,0x5444))
            ids=jax.random.randint(ik,(cfg.batch_parents,),0,len(replay_data['x']))
            ordinary=jax.tree_util.tree_map(lambda v:v[ids],replay_data)
            nx=ordinary['next_x']
            next_action=c.flow(state['actor'],nx,jax.random.normal(nk,ordinary['action'].shape),cfg)
            y=jax.lax.stop_gradient(ordinary['reward']+cfg.gamma*(1-ordinary['terminated'])*c.q_score(tq,nx,next_action))
            xa=jnp.concatenate((ordinary['x'],ordinary['action']),axis=-1)
            pred=jax.vmap(lambda pp:c.mlp(pp,xa))(params)[...,0]
            return huber(pred-y[None],cfg.q_huber_delta).mean()+q_loss(params,qb,cfg,contrast=True)
        ql,qg=jax.value_and_grad(q_objective)(qp)
        if train_risk:rp,ro,rn=c.adam(rp,rg,ro,cfg.lr*risk_scale,active)
        else:rn=jnp.asarray(0.)
        qp,qo,qn=jax.lax.cond((replay_data is not None)|qb['q_valid'].any(),lambda _:c.adam(qp,qg,qo,cfg.lr),
                              lambda _:(qp,qo,jnp.asarray(0.)),operand=None)
        tq=qp if replay_data is None else jax.tree_util.tree_map(lambda old,new:(1-cfg.target_tau)*old+cfg.target_tau*new,tq,qp)
        return (rp,ro,qp,qo,tq,key),jnp.array([rl,ql,rn,qn,qb['q_valid'].mean()])
    (rp,ro,qp,qo,tq,key),logs=jax.lax.scan(update,
        (state['risk'],state['risk_opt'],state['q'],state['q_opt'],state.get('target_q',state['q']),state['key']),None,length=cfg.critic_steps)
    return dict(state,risk=rp,risk_opt=ro,q=qp,q_opt=qo,target_q=tq,key=key),logs


def fit_evaluators(state,batch,cfg,recipe,updates=None,*,replay=None):
    """Compact: ordinary-replay TD levels + same-parent branch differences.

    Only TRAINING transition replay belongs here, never validation branches.
    The optional legacy path is retained for older non-compact callers.
    """
    validate_batch(batch,cfg)
    if batch.actor_hash!=c.digest(state['actor']):raise ValueError('Stale continuation actor')
    if updates is not None and (type(updates) is not int or updates<0):raise ValueError('Nonnegative evaluator update count required')
    if updates==0:return state,np.zeros((0,5),np.float32),None
    replay_data=None
    if replay is not None:
        required=('x','action','next_x','reward','terminated')
        if 'target_q' not in state or not all(k in replay for k in required):
            raise ValueError('Compact evaluator alignment requires transition replay and target-Q')
        replay_data={k:np.asarray(replay[k],np.float32) for k in required}
        n=len(replay_data['x'])
        expected=dict(x=(n,cfg.obs_dim),action=(n,2),next_x=(n,cfg.obs_dim),reward=(n,),terminated=(n,))
        if not n or any(replay_data[k].shape!=shape for k,shape in expected.items()):
            raise ValueError('Invalid ordinary replay dimensions for evaluator alignment')
        if np.any((replay_data['terminated']!=0)&(replay_data['terminated']!=1)):
            raise ValueError('Ordinary replay terminated must be a true-terminal 0/1 mask')
        finite(replay_data);replay_data=jax.tree_util.tree_map(jnp.asarray,replay_data)
    before=c.digest((state['actor'],state['actor_opt'],state['prior']))
    use_cal=recipe in ('calibrated_recover','calibrated_guard_recover')
    if use_cal and 'group_id' in batch.arrays:
        raise ValueError('Legacy calibration split is not trajectory-grouped; use compact diagnostics, not a leaking split')
    if use_cal:rd,held,split=calibrate.split_batch(batch,cfg)
    else:rd=batch.arrays;held=None;split=None
    learn=not (recipe.startswith('frozen_risk') and batch.round_index>0)
    fit_cfg=cfg if updates is None else replace(cfg,critic_steps=updates)
    aux=None if use_cal or batch.auxiliary is None else jax.tree_util.tree_map(jnp.asarray,batch.auxiliary)
    state,logs=_fit(state,jax.tree_util.tree_map(jnp.asarray,batch.arrays),jax.tree_util.tree_map(jnp.asarray,rd),fit_cfg,
                    train_risk=learn,risk_scale=12./(12.+batch.round_index),auxiliary=aux,replay_data=replay_data)
    if use_cal:
        state,report=calibrate.calibrate_heldout(state,held,cfg);split=dict(split,calibration=report)
    if c.digest((state['actor'],state['actor_opt'],state['prior']))!=before:raise AssertionError('Evaluator update changed actor/Adam/prior')
    finite(state)
    return state,np.asarray(logs),split


def critic_hash(state):return c.digest((state['risk'],state['q'],state['prior'],state['risk_calibration']))


@dataclass(frozen=True)
class Target:
    arrays: dict
    actor_hash: str
    critic_hash: str
    config_hash: str
    array_hash: str
    round_index: int
    mode: str

    def verify(self,state,cfg,*,mode,round_index):
        if self.mode!=mode or self.config_hash!=a.cfg_hash(cfg) or c.digest(self.arrays)!=self.array_hash:
            raise ValueError('Changed target/mode/configuration')
        if self.mode=='frozen_target':
            if self.round_index!=0:raise ValueError('Only the original first-round bank may be frozen')
        elif (self.round_index!=round_index or self.actor_hash!=c.digest(state['actor']) or self.critic_hash!=critic_hash(state)):
            raise ValueError('Target and current continuation/evaluators differ')


def mode_of(recipe):
    if recipe == 'mean_risk_cfm':return 'mean_risk'
    if recipe.startswith('frozen_target'):return 'frozen_target'
    if recipe.startswith('frozen_risk'):return 'frozen_risk'
    if recipe.startswith('no_risk'):return 'no_risk'
    return recipe if recipe in ('no_reshape','direct_score') else 'full'


def uses_cfm(cfg,recipe):return cfg.actor_objective=='weighted_cfm' or recipe.endswith('_cfm')


def build_target(state,batch,cfg,recipe):
    mode=mode_of(recipe);r=batch.round_index;b=batch.arrays
    if batch.actor_hash!=c.digest(state['actor']):raise ValueError('Actor changed during evaluation')
    ids=np.arange(len(b['x']))
    if 'sampling_kind' in b:
        ids=ids[b['sampling_kind']==0]
    if 'group_id' in b:
        _,first=np.unique(b['group_id'][ids],return_index=True);ids=ids[np.sort(first)]
    if not len(ids):raise ValueError('No natural parent for a Raw target; collect natural parents')
    x=np.asarray(b['x'])[ids]
    key=jax.random.fold_in(jax.random.PRNGKey(cfg.seed+911),r)
    z=jax.random.normal(key,(len(x),cfg.particles,2));actions=endpoints(state['actor'],x,z,cfg)
    xx=jnp.broadcast_to(jnp.asarray(x)[:,None],actions.shape[:-1]+(cfg.obs_dim,))
    q=np.asarray(c.q_score(state['q'],xx,jnp.asarray(actions)))
    u,mean,std=map(np.asarray,a.risk_components(state['risk'],state['prior'],xx,jnp.asarray(actions),cfg,state['risk_calibration']))
    priority=np.asarray(a.priority_from_curve(u,cfg))
    score=np.asarray(q,float)-cfg.risk_price*(0. if mode=='no_risk' else priority)
    if cfg.target_solver=='kl' and mode!='no_reshape':
        prob,solver=temperature_target(score,cfg.target_kl,cfg.target_min_temperature)
        eta=solver['temperature'] or 0.
    else:
        prob=c.pstar(q,priority,cfg,mode);eta=cfg.temperature
    targets=[];indices=[];permutations=[];rng=np.random.default_rng(cfg.seed+r*991)
    for i in range(len(x)):
        if mode=='no_reshape' or uses_cfm(cfg,recipe):
            selected=np.arange(cfg.particles);perm=selected;ends=actions[i]
        else:
            selected=np.searchsorted(np.cumsum(prob[i]),(np.arange(cfg.particles)+rng.random())/cfg.particles).clip(0,cfg.particles-1)
            ends=actions[i,selected];perm=linear_sum_assignment(((actions[i,:,None]-ends[None])**2).sum(-1))[1];ends=ends[perm]
        indices.append(selected);permutations.append(perm);targets.append(ends)
    bank=dict(x=x,noise=np.asarray(z),target=np.asarray(targets),old_actions=actions,p=prob,q=q,
              risk_priority=priority,u=u[...,-1],mean=mean[...,-1],std=std[...,-1],
              indices=np.asarray(indices),permutations=np.asarray(permutations),
              temperature=np.asarray(eta),
              empirical_kl=np.sum(prob*np.log(np.maximum(prob,1e-300)*cfg.particles),axis=1),
              predicted_utility_gain=np.sum((prob-1./cfg.particles)*(score-score.mean(1,keepdims=True)),axis=1))
    finite(bank)
    return Target(bank,c.digest(state['actor']),critic_hash(state),a.cfg_hash(cfg),c.digest(bank),r,mode)


@partial(jax.jit,static_argnames=('cfg',))
def _fit_weighted_cfm(state,bank,cfg,reference_actor=None):
    # A stop_gradient is NOT a snapshot across Python calls. The caller owns
    # the fixed reference for the entire target solve, including micro updates.
    reference=jax.tree_util.tree_map(jax.lax.stop_gradient,
        state['actor'] if reference_actor is None else reference_actor)
    def update(carry,_):
        actor,opt,key=carry;key,ki,kz,kt=jax.random.split(key,4)
        ids=jax.random.randint(ki,(cfg.batch_parents,),0,len(bank['x']))
        target=jnp.arctanh(jnp.clip(bank['target'][ids],-.999,.999))
        noise=jax.random.normal(kz,target.shape);time=jax.random.uniform(kt,target.shape[:-1]+(1,))
        xx=jnp.broadcast_to(bank['x'][ids,None],target.shape[:-1]+(cfg.obs_dim,))
        bridge=(1-time)*noise+time*target
        probabilities=jax.lax.stop_gradient(bank['p'][ids])
        # This support is equally weighted CURRENT Raw, including in Frozen-p*.
        ref_target=jnp.arctanh(jnp.clip(bank['reference_target'][ids],-.999,.999))
        ref_bridge=(1-time)*noise+time*ref_target
        ref_velocity=jax.lax.stop_gradient(c.velocity(reference,xx,ref_bridge,time,cfg))
        def loss(p):
            error=c.velocity(p,xx,bridge,time,cfg)-(target-noise)
            cfm=(probabilities*jnp.mean(error**2,-1)).sum(-1).mean()
            drift=jnp.mean((c.velocity(p,xx,ref_bridge,time,cfg)-ref_velocity)**2)
            return cfm+cfg.cfm_reference_weight*drift,jnp.array([cfm,drift])
        (value,terms),g=jax.value_and_grad(loss,has_aux=True)(actor)
        actor,opt,norm=c.adam(actor,g,opt,cfg.actor_lr)
        return (actor,opt,key),jnp.array([value,norm,terms[0],terms[1]])
    (actor,opt,key),logs=jax.lax.scan(update,(state['actor'],state['actor_opt'],state['key']),None,length=cfg.actor_steps)
    return dict(state,actor=actor,actor_opt=opt,key=key),logs


def _cfm_contract(cfg):
    fields=asdict(cfg)
    fields.pop('actor_steps')  # Chunking may change, but the objective may not.
    return identity(fields)


@dataclass(frozen=True)
class CFMReference:
    """Optimization state for ONE target solve, not another policy/controller.

    Keep this object across minibatches. A new E-step/target gets a new object.
    The optimization probe is fixed, train-only, and is NOT validation data.
    """
    actor: object
    arrays: dict
    actor_hash: str
    array_hash: str
    target_hash: str
    config_hash: str

    def verify(self,target,cfg):
        if (c.digest(self.actor)!=self.actor_hash or c.digest(self.arrays)!=self.array_hash
            or c.digest(target.arrays)!=self.target_hash or _cfm_contract(cfg)!=self.config_hash):
            raise ValueError('CFM solve reference/target/configuration changed')


def make_cfm_reference(state,target,cfg,r=0):
    """Freeze reference field, Raw support, motion origin and energy probe once."""
    x=np.asarray(target.arrays['x'])
    noise=np.asarray(target.arrays['noise'])
    if x.ndim!=2 or not len(x) or noise.shape!=(len(x),cfg.particles,2):
        raise ValueError('Invalid CFM reference bank')
    actor=jax.tree_util.tree_map(lambda v:jnp.array(v),state['actor'])
    extra=np.asarray(jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(cfg.seed+4923),r),noise.shape))
    probe=np.asarray(jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(cfg.seed+8119),r),noise.shape))
    anchor=np.concatenate((noise,extra),axis=1)
    arrays=dict(reference_target=endpoints(actor,x,extra,cfg),anchor_noise=anchor,
        origin_actions=endpoints(actor,x,anchor,cfg),probe=probe)
    finite(arrays)
    return CFMReference(actor,arrays,c.digest(actor),c.digest(arrays),
                        c.digest(target.arrays),_cfm_contract(cfg))


def fit_weighted_cfm(state,target,cfg,r,*,reference=None):
    p=np.asarray(target.arrays['p'])
    if not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(-1),1.,atol=1e-6):raise ValueError('Invalid probability bank')
    if target.mode!='frozen_target' and np.array_equal(p,np.full_like(p,1/p.shape[-1])):
        return state,np.zeros((0,4),np.float32),dict(rule='uniform_pstar_no_improvement',costs={'accepted_steps':0})
    persistent=reference is not None
    reference=make_cfm_reference(state,target,cfg,r) if reference is None else reference
    reference.verify(target,cfg)
    x=np.asarray(target.arrays['x'])
    bank={key:jnp.asarray(target.arrays[key]) for key in ('x','target','p')}
    bank['reference_target']=jnp.asarray(reference.arrays['reference_target'])
    # The default single-call path retains its previous numerical objective.
    # Only an explicit multi-call solve passes a persistent reference field.
    if persistent:
        proposed,logs=_fit_weighted_cfm(state,bank,cfg,reference_actor=reference.actor)
    else:
        proposed,logs=_fit_weighted_cfm(state,bank,cfg)
    finite(proposed)
    anchor=reference.arrays['anchor_noise'];probe=reference.arrays['probe']
    origin=reference.arrays['origin_actions']
    before=endpoints(state['actor'],x,anchor,cfg)
    before_critics=critic_hash(state);attempts=[]
    before_distance=weighted_energy(target.arrays['target'],p,endpoints(state['actor'],x,probe,cfg))
    common=dict(reference_actor_hash=reference.actor_hash,reference_weight=cfg.cfm_reference_weight,
        reference_scope='whole_target_solve' if persistent else 'single_fit_call',
        optimization_probe_hash=c.digest(probe),optimization_probe_is_validation=False,
        target_hash=reference.target_hash,safety_or_improvement_certificate=False)
    for i in range(9):
        fraction=2.**(-i)
        actor=jax.tree_util.tree_map(lambda old,new:old+fraction*(new-old),state['actor'],proposed['actor'])
        after=endpoints(actor,x,anchor,cfg)
        # Bound cumulative drift from the E-step's actor, not only the last
        # minibatch. One hundred small steps may otherwise make a large move.
        rms=float(np.sqrt(np.mean((after-origin)**2,axis=(1,2))).max())
        step_rms=float(np.sqrt(np.mean((after-before)**2,axis=(1,2))).max())
        motion_ok=bool(np.isfinite(rms) and rms<=cfg.max_actor_rms)
        distance=None
        if motion_ok:
            distance=weighted_energy(target.arrays['target'],p,endpoints(actor,x,probe,cfg))
        energy=None if distance is None else float(distance.mean())
        descent=energy is not None and np.isfinite(energy) and energy<float(before_distance.mean())-1e-12
        attempts.append(dict(fraction=fraction,max_parent_rms=rms,step_max_parent_rms=step_rms,
            energy_distance=energy,motion_ok=motion_ok,energy_descent=bool(descent)))
        if motion_ok and descent:
            opt=proposed['actor_opt'] if i==0 else c.adam_init(actor)
            new=dict(proposed,actor=actor,actor_opt=opt)
            if critic_hash(new)!=before_critics:raise AssertionError('CFM changed critics')
            reference.verify(target,cfg)
            return new,np.asarray(logs),dict(common,rule='reference_weighted_cfm_motion_and_energy_descent',
                fraction=fraction,optimizer_reset=i>0,attempts=attempts,
                energy_distance_before=float(before_distance.mean()),energy_distance_after=float(distance.mean()),
                total_max_parent_rms=rms,
                costs={'proposed_steps':cfg.actor_steps,'accepted_steps':cfg.actor_steps if i==0 else 0,
                       'partial_parameter_acceptances':int(i>0)})
    return state,np.asarray(logs),dict(common,rule='weighted_cfm_motion_or_projection_rejected',attempts=attempts,
        energy_distance_before=float(before_distance.mean()),energy_distance_after=float(before_distance.mean()),
        total_max_parent_rms=float(np.sqrt(np.mean((before-origin)**2,axis=(1,2))).max()),
        costs={'proposed_steps':cfg.actor_steps,'accepted_steps':0})


def fit_policy(state,target,cfg,recipe,r,*,cfm_reference=None):
    mode=mode_of(recipe);target.verify(state,cfg,mode=mode,round_index=r)
    if mode=='no_reshape':return state,np.zeros((0,2),np.float32),dict(rule='no_reshape',costs={'accepted_steps':0})
    if uses_cfm(cfg,recipe) and mode!='direct_score':
        if cfm_reference is None:return fit_weighted_cfm(state,target,cfg,r)
        return fit_weighted_cfm(state,target,cfg,r,reference=cfm_reference)
    if cfm_reference is not None:raise ValueError('CFM reference supplied to a non-CFM objective')
    bank={key:jnp.asarray(target.arrays[key]) for key in ('x','noise','target')}
    if mode!='direct_score' and np.array_equal(endpoints(state['actor'],bank['x'],bank['noise'],cfg),bank['target']):
        return state,np.zeros((0,2),np.float32),dict(rule='exact_self_target',costs={'accepted_steps':0})
    budget=cfg.work_multiplier*cfg.actor_steps*cfg.batch_parents*cfg.particles
    if recipe.endswith('_matched') or recipe in ('stepwise_recover','calibrated_recover','risk_guard_recover','calibrated_guard_recover'):
        return recover.fit_recover(state,target,cfg,r,gradient_budget=budget,
                                   risk_guard=recipe in ('risk_guard_recover','calibrated_guard_recover'))
    if recipe in ('stepwise','stepwise_reset','no_risk','frozen_risk','frozen_target'):
        return extract.fit_stepwise(state,target,cfg,r,reset_adam=recipe!='stepwise',gradient_budget=budget)
    before=critic_hash(state)
    def proposal(start,scale):return _fit_direct(start,bank,cfg,scale) if mode=='direct_score' else c.fit_actor(start,bank,cfg,scale)
    scale=1. if cfg.actor_decay==0 else cfg.actor_decay/(cfg.actor_decay+r)
    new,logs,_,trace=guard.backtrack(state,scale,proposal,lambda s:endpoints(s['actor'],bank['x'],bank['noise'],cfg),c.digest,
                                    max_rms=guard.limit_for_round(r))
    trace['trial_logs']=[np.asarray(v).tolist() for v in trace['trial_logs']]
    if before!=critic_hash(new):raise AssertionError('Actor update changed critics')
    return new,np.asarray(logs),trace


@partial(jax.jit,static_argnames=('cfg',))
def _fit_direct(state,bank,cfg,scale):
    def update(carry,_):
        actor,opt,key=carry;key,k0=jax.random.split(key)
        ids=jax.random.randint(k0,(cfg.batch_parents,),0,len(bank['x']))
        xx=jnp.broadcast_to(bank['x'][ids,None],bank['noise'][ids].shape[:-1]+(cfg.obs_dim,))
        def loss(p):
            actions=c.flow(p,xx,bank['noise'][ids],cfg)
            return -a.utility(dict(state,actor=p),xx,actions,cfg).mean()
        value,g=jax.value_and_grad(loss)(actor);actor,opt,norm=c.adam(actor,g,opt,cfg.actor_lr*scale)
        return (actor,opt,key),jnp.array([value,norm])
    (actor,opt,key),logs=jax.lax.scan(update,(state['actor'],state['actor_opt'],state['key']),None,length=cfg.actor_steps)
    return dict(state,actor=actor,actor_opt=opt,key=key),logs
