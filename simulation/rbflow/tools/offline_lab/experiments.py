"""Actual bounded JAX learning experiments, invoked only by local offline workers.

A checkpoint is cloned in memory. No environment, deployment, or online replay
writer is imported. Model-generated targets are never called observed outcomes.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import numpy as np
from .common import write
from .metrics import probability, group_interval, stats, coverage, target_summary, followup_labels


def predict(state,x,actions,cfg):
    import jax.numpy as jnp
    from toydrive import kernels as K
    rows=[]; qs=[]
    for i in range(0,len(x),128):
        xx=jnp.asarray(x[i:i+128]); aa=jnp.asarray(actions[i:i+128])
        u,m,s=K.a.risk_components(state['risk'],state['prior'],xx,aa,cfg,state['risk_calibration'])
        rows.append(np.stack([np.asarray(m),np.asarray(s),np.asarray(u)],axis=-1))
        qs.append(np.asarray(K.c.q_score(state['q'],xx,aa)))
    return np.concatenate(qs),np.concatenate(rows)


def score_logged(state,records,cfg):
    """Historical, actor-matched labels only. No selection or fitting here."""
    from toydrive import kernels as K
    actor_hash=K.c.digest(state['actor']); parts=[]; episodes=[]
    for r in records:
        if r['actor_hash']!=actor_hash: raise ValueError('Changed actor: logged multi-step labels no longer apply')
        q,pred=predict(state,r['x'],r['action'],cfg)
        per={str(h):probability(pred[:,h-1,0],r['y'][:,h-1],r['known'][:,h-1]) for h in (1,10,20,40)}
        valid=r['qknown']
        qstats=stats((q[valid]-r['q'][valid])**2)
        episodes.append(dict(scene=r['scene'],risk=per,q_squared_error=qstats,
            q_mc_scope='complete observed rewards under the exact frozen actor; no bootstrap truth'))
        parts.append((pred,r['y'],r['known']))
    pred=np.concatenate([r[0] for r in parts]); y=np.concatenate([r[1] for r in parts]); k=np.concatenate([r[2] for r in parts])
    aggregate={str(h):probability(pred[:,h-1,0],y[:,h-1],k[:,h-1]) for h in (1,10,20,40)}
    groups={str(h):group_interval([r['risk'][str(h)]['brier'] for r in episodes
                                  if r['risk'][str(h)]['brier'] is not None]) for h in (1,10,20,40)}
    return dict(episodes=episodes,window_weighted=aggregate,equal_scene_brier=groups,
                scope='historical locked developer holdout; never used to choose a variant',
                trained_policy_unchanged=True,calibration_certified=False)


def one_step_score(state,data,cfg):
    q,pred=predict(state,data['x'],data['action'],cfg)
    return dict(probability=probability(pred[:,0,0],data['event'],np.ones(len(q),bool)),
                q_prediction=stats(q),scope='one-step event valid for real executed actions from any recorded behavior',
                by_family={str(f):probability(pred[data['family']==f,0,0],data['event'][data['family']==f],
                    np.ones(int((data['family']==f).sum()),bool)) for f in np.unique(data['family'])}
                    if 'family' in data else {},
                bootstrap_consistency=backup_consistency(state,data,cfg))


def algebra(cfg,out):
    import jax
    import jax.numpy as jnp
    from toydrive.replay_kernels import first_event_target,cdf_to_mass,first_event_loss
    from toydrive.learning import temperature_target
    from toydrive.transitions import episode_bootstrap_weights
    checks=[]
    def check(name,condition):
        if not bool(condition): raise AssertionError(name)
        checks.append(name)
    curve=jnp.broadcast_to(jnp.linspace(0,.8,40),(4,4,5,40))
    y=first_event_target(curve,jnp.array([1,0,0,0]),jnp.array([0,1,0,0]),jnp.array([0,0,1,0]))
    check('immediate_event_all_horizons',np.all(np.asarray(y[0])==1))
    check('safe_terminal_zero',np.all(np.asarray(y[1])==0))
    check('one_step_time_shift',np.allclose(y[2,:,1:],curve[2,0,:,:-1]))
    check('CDF_monotone',np.all(np.diff(y,axis=-1)>=-1e-7))
    mass=np.asarray(cdf_to_mass(y))
    check('mass_nonnegative',mass.min()>=-1e-7)
    check('mass_conservation',np.allclose(mass.sum(-1),1))
    check('no_discount_in_risk_shift',np.allclose(y[2,:,1:],curve[2,0,:,:-1]))
    nan=curve.at[0].set(jnp.nan).at[1].set(jnp.nan).at[3].set(jnp.nan)
    check('masked_next_observations_do_not_poison_targets',np.isfinite(first_event_target(
        nan,jnp.array([1,0,0,0]),jnp.array([0,1,0,0]),jnp.array([0,0,1,0]))).all())
    logits=jnp.zeros((1,5,40)); zero=jnp.zeros_like(logits); weights=jnp.ones((1,5))
    grad=jax.grad(lambda p:first_event_loss(p,zero,jnp.array([False]),weights)[0])(logits)
    check('censor_supervises_only_first_logit',np.all(np.asarray(grad[:,:,1:])==0) and np.all(np.asarray(grad[:,:,0])>0))
    target_grad=jax.grad(lambda t:first_event_loss(logits,t,jnp.array([True]),weights)[0])(zero)
    check('target_stop_gradient',np.all(np.asarray(target_grad)==0))
    # Dynamic programming on a deterministic four-step chain, with known event.
    next_curve=jnp.ones((1,2,5,40))
    delayed=first_event_target(next_curve,jnp.array([False]),jnp.array([False]),jnp.array([True]))
    check('event_delays_from_step1_to_step2',np.all(np.asarray(delayed[...,0])==0) and np.all(np.asarray(delayed[...,1:])==1))
    w=episode_bootstrap_weights(np.array(['a','b','a']),5,17)
    check('trajectory_bootstrap_shared',np.array_equal(w[0],w[2]))
    score=np.array([[1.,3.,-2.],[.2,-.5,.1]])
    p,receipt=temperature_target(score,.05,1.)
    pp,_=temperature_target(score+np.array([[7.],[-2.]]),.05,1.)
    check('pstar_constant_shift_invariant',np.allclose(p,pp))
    check('pstar_simplex',np.all(p>=0) and np.allclose(p.sum(-1),1))
    check('pstar_KL_is_upper_bound',float(np.mean(np.sum(p*np.log(p*3),-1)))<=.05001)
    write(out/'checks.json',dict(checks=checks,status='PASS',solver_receipt=receipt))
    return dict(passed=len(checks),failed=0,scope='numerical_invariants_not_driving')


def critic_experiments(state,cfg,train,validation,test,records,rows,ev,out,settings,root):
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive import replay_kernels as R
    results={}; base=state
    # Baseline sees historical data: its post-hoc TRAIN split is not independent.
    results['archived']=dict(validation_one_step=one_step_score(base,validation,cfg),
                             historical=score_logged(base,records,cfg),prior_train_exposure=True)
    results['archived']['cached_candidates']=score_cached_candidates(base,cfg,root,ev)
    write(out/'archived.json',results['archived'])
    for name in ('inherited_replay','fresh_replay','slow_target_replay'):
        work=base if name!='fresh_replay' else dict(K.initialize(cfg),actor=base['actor'],prior=base['prior'])
        work=R.initialize_replay_state(work,cfg)
        work=dict(work,risk_calibration=base['risk_calibration'])
        fitcfg=replace(cfg,target_tau=cfg.target_tau*.2) if name=='slow_target_replay' else cfg
        before=K.c.digest(work['actor']); logs=[]
        for _ in range(settings['critic_updates']//settings['critic_chunk']):
            work,log=R.fit_replay_evaluators(work,train,fitcfg,updates=settings['critic_chunk'],
                      batch_size=settings['batch_size'],next_actions=settings['next_actions'])
            logs.append(log)
        if K.c.digest(work['actor'])!=before: raise AssertionError('Evaluator-only probe moved actor')
        result=dict(updates=settings['critic_updates'],loss_first=np.concatenate(logs)[0].tolist(),
            loss_last=np.concatenate(logs)[-1].tolist(),
            train_one_step=one_step_score(work,train,cfg),
            validation_one_step=one_step_score(work,validation,cfg),
            test_one_step=one_step_score(work,test,cfg),historical=score_logged(work,records,cfg),
            prior_train_exposure=name!='fresh_replay',
            fresh_critic_does_not_make_the_pretrained_actor_unseen=True,
            target_tau=fitcfg.target_tau,model_saved=False,
            cached_candidates=score_cached_candidates(work,cfg,root,ev))
        write(out/(name+'.json'),result); results[name]=result
        jax.clear_caches()
    # Direct follow-up NLL is meaningful only for the exact frozen Raw actor.
    eligible=[r for r in rows if r['split']=='train' and r['behavior']=='raw_flow'
              and r['actor_hash']==K.c.digest(base['actor'])]
    if not eligible:
        direct=dict(status='UNAVAILABLE',reason='No exact-policy Raw TRAIN follow-up. Do not fit on evaluation or relabel old policies.')
    else:
        direct=direct_risk_probe(base,cfg,eligible,ev,records,settings)
    write(out/'direct_followup.json',direct)
    return dict(variants=list(results),direct_followup=direct.get('status','MEASURED'),
        total_replay_updates=3*settings['critic_updates'],
        variant_selection='none; all registered variants reported; no automatic promotion')


def direct_risk_probe(base,cfg,eligible,ev,records,settings):
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.transitions import episode_bootstrap_weights
    xs=[]; aa=[]; yy=[]; kk=[]; ids=[]
    # Bound by predeclared trajectory count, not by observed accidents.
    for r in eligible[:settings['direct_max_episodes']]:
        d=ev.arrays(r['path']); y,k=followup_labels(d['event'],d['terminated'][-1],d['safe_terminal'][-1],cfg.horizon)
        xs.append(d['x']); aa.append(d['action']); yy.append(y); kk.append(k); ids.extend([r['episode_id']]*len(y))
    if len(set(ids))<2: return dict(status='UNAVAILABLE',reason='Fewer than two exact-policy training trajectories')
    x,a,y,k=map(lambda parts:jnp.asarray(np.concatenate(parts)),(xs,aa,yy,kk))
    w=jnp.asarray(episode_bootstrap_weights(np.asarray(ids),cfg.heads,cfg.seed))
    fresh=K.initialize(cfg); params=fresh['risk']; opt=K.c.adam_init(params,cfg.heads)
    @jax.jit
    def update(carry,indices):
        params,opt=carry; xx=x[indices]; action=a[indices]; Y=y[indices]; known=k[indices]
        bins=jnp.arange(1,cfg.horizon+1); event=Y.any(-1); time=jnp.argmax(Y,axis=-1)+1
        observed=known.sum(-1)
        survive=bins[None,:]<=jnp.where(event,time-1,observed)[:,None]
        happened=event[:,None]&(bins[None,:]==time[:,None])
        def loss(p):
            logits=K.a.supported_logits(p,base['prior'],xx,action,cfg,base['risk_calibration'])
            nll=(jnp.where(survive[:,None,:],jax.nn.softplus(logits),0)+
                 jnp.where(happened[:,None,:],jax.nn.softplus(-logits),0)).sum(-1)
            weights=w[indices]; totals=weights.sum(0); active=totals>0
            per=(nll*weights).sum(0)/jnp.maximum(totals,1)
            return jnp.where(active,per,0).sum()/jnp.maximum(active.sum(),1),active
        (value,active),grad=jax.value_and_grad(loss,has_aux=True)(params)
        params,opt,_=K.c.adam(params,grad,opt,cfg.lr,active)
        return (params,opt),value
    rng=np.random.default_rng(cfg.seed+3001); losses=[]
    for _ in range(settings['critic_updates']):
        (params,opt),value=update((params,opt),jnp.asarray(rng.integers(len(x),size=settings['batch_size'])))
        losses.append(float(value))
    model=dict(base,risk=params,risk_opt=opt)
    return dict(status='MEASURED',exact_policy_training_episodes=len(set(ids)),updates=len(losses),
        losses=stats(losses),historical=score_logged(model,records,cfg),model_saved=False)


def candidate_bank(state,x,cfg,recipe='full_cfm'):
    from toydrive.replay_kernels import build_target_from_states
    return build_target_from_states(state,x,cfg,recipe,0)


def target_experiments(state,cfg,train,validation,ev,rows,out,settings):
    import jax
    from toydrive import kernels as K
    from toydrive.learning import temperature_target
    from toydrive.storage import load_state
    rng=np.random.default_rng(cfg.seed+6101)
    x=validation['x'][rng.choice(len(validation['x']),min(settings['target_states'],len(validation['x'])),replace=False)]
    b=candidate_bank(state,x,cfg); d=b.arrays; q=d['q']; risk=d['risk_priority']
    u,mean,std=predict(state,np.repeat(x,cfg.particles,axis=0),d['target'].reshape(-1,2),cfg)[1].reshape(len(x),cfg.particles,cfg.horizon,3).transpose(3,0,1,2)[[2,0,1]]
    from .metrics import priority
    scores={'full':q-cfg.risk_price*risk,'q_only':q,
            'mean_risk':q-cfg.risk_price*priority(mean,cfg.risk_readout),
            'shuffled_risk':q-cfg.risk_price*np.take_along_axis(risk,
               np.stack([rng.permutation(cfg.particles) for _ in x]),axis=1)}
    results={}
    for name,score in scores.items():
        for floor in settings['temperature_floors']:
            p,receipt=temperature_target(score,cfg.target_kl,float(floor))
            bank=dict(d,p=p,temperature=np.asarray(receipt['temperature'] or 0.))
            results[f'{name}/min_eta={floor}']=dict(summary=target_summary(bank,cfg.risk_price),
                tv_from_registered_full=stats(.5*np.abs(p-d['p']).sum(-1)),
                solver=receipt,diagnostic_changed_solver_or_score=True)
    # Coverage evolution on common STATES and NOISE; labels are not transferred.
    snapshots=[]; collections=sorted({str(Path(r['path']).parents[1]) for r in rows})
    for label,index in [('first',0),('middle',len(collections)//2)]:
        p=Path(collections[index])/'worker_state.npz'
        snap,_=load_state(ev.touch(p)); receipt=ev.json(p.parent/'receipt.json')
        if K.c.digest(snap['actor'])!=receipt['actor_hash']: raise ValueError('Snapshot actor receipt mismatch')
        actions=K.endpoints(snap['actor'],x,d['noise'],cfg)
        snapshots.append(dict(stage=label,actor_hash=K.c.digest(snap['actor']),coverage=coverage(actions),
            source=str(p),same_states_noise=True))
    snapshots.append(dict(stage='final',actor_hash=K.c.digest(state['actor']),coverage=coverage(d['target'])))
    # Local state-action distance is a heuristic, not an OOD or safety certificate.
    train_x=np.asarray(train['x']); train_a=np.asarray(train['action']); nearest=[]
    for xx,actions in zip(x,d['target']):
        dist=np.mean((train_x-xx)**2,axis=-1); count=min(32,len(dist))
        ni=np.argpartition(dist,count-1)[:count]
        nearest.append(np.sqrt(np.min(np.sum((actions[:,None]-train_a[ni][None])**2,-1),axis=1)))
    write(out/'targets.json',dict(variants=results,coverage_evolution=snapshots,
        nearest_recorded_action_distance=stats(np.concatenate(nearest)),
        distance_scope='Euclidean action distance among 32 nearest native-encoded TRAIN states; heuristic only',
        selection='all variants shown; no true candidate outcomes inferred'))
    return dict(variants=len(results),coverage_evolution=snapshots,
                no_unobserved_candidate_truth_created=True)


def projection_measure(before,after,target,cfg,seed):
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.learning import weighted_energy
    x=np.asarray(target.arrays['x']); y=np.asarray(target.arrays['target']); p=target.arrays['p']
    key=jax.random.PRNGKey(seed); kz,kt,ke=jax.random.split(key,3)
    z=jax.random.normal(kz,y.shape); t=jax.random.uniform(kt,y.shape[:-1]+(1,))
    yy=jnp.arctanh(jnp.clip(jnp.asarray(y),-.999,.999)); bridge=(1-t)*z+t*yy
    xx=jnp.broadcast_to(jnp.asarray(x)[:,None],y.shape[:-1]+(cfg.obs_dim,))
    fixed_noise=np.asarray(jax.random.normal(ke,y.shape))
    origin=K.endpoints(before['actor'],x,fixed_noise,cfg); generated=K.endpoints(after['actor'],x,fixed_noise,cfg)
    error=K.c.velocity(after['actor'],xx,bridge,t,cfg)-(yy-z)
    cfm=np.asarray((jnp.asarray(p)*jnp.mean(error**2,-1)).sum(-1))
    # References generated on independent Raw support, fixed to BEFORE actor.
    ref=jnp.arctanh(jnp.clip(jnp.asarray(origin),-.999,.999)); rb=(1-t)*z+t*ref
    drift=np.asarray(jnp.mean((K.c.velocity(after['actor'],xx,rb,t,cfg)-
                              K.c.velocity(before['actor'],xx,rb,t,cfg))**2,axis=(1,2)))
    ed=weighted_energy(y,p,generated)
    def utility(actions):
        q,pr=predict(before,np.repeat(x,y.shape[1],axis=0),actions.reshape(-1,2),cfg)
        from .metrics import priority
        risk=priority(pr[...,2],cfg.risk_readout)
        return (q-cfg.risk_price*risk).reshape(len(x),-1).mean(-1)
    return dict(energy=stats(ed),per_state_energy=np.asarray(ed).tolist(),
        cfm=stats(cfm),reference=stats(drift),objective=stats(cfm+cfg.cfm_reference_weight*drift),
        motion=stats(np.sqrt(np.mean((generated-origin)**2,axis=(1,2)))),
        coverage=coverage(generated),predicted_utility_delta=stats(utility(generated)-utility(origin)),
        utility_is_frozen_model_proxy_not_driving_return=True)


def projection_experiments(state,cfg,train,validation,out,settings):
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.replay_kernels import fit_replay_policy
    rng=np.random.default_rng(cfg.seed+7101)
    x=train['x'][rng.choice(len(train['x']),min(cfg.parents,len(train['x'])),replace=False)]
    vx=validation['x'][rng.choice(len(validation['x']),min(settings['projection_dev_states'],len(validation['x'])),replace=False)]
    variants=[('current_full','full_cfm',cfg),('q_only','no_risk_cfm',cfg),
              ('uniform','uniform_refit_cfm',cfg),('reference_off','full_cfm',replace(cfg,cfm_reference_weight=0.)),
              ('lower_actor_lr','full_cfm',replace(cfg,actor_lr=cfg.actor_lr*.25)),
              ('longer_block','full_cfm',replace(cfg,actor_steps=cfg.actor_steps*4)),
              ('unguarded_proposal','full_cfm',cfg)]
    summaries={}
    for name,recipe,vcfg in variants:
        target=candidate_bank(state,x,vcfg,recipe); dev=candidate_bank(state,vx,vcfg,recipe)
        dev=freeze_dev_dual(dev,target,vcfg,recipe)
        frozen=K.critic_hash(state)
        if name=='unguarded_proposal':
            ref=K.make_cfm_reference(state,target,vcfg,0)
            bank={k:jnp.asarray(target.arrays[k]) for k in ('x','target','p')}
            bank['reference_target']=jnp.asarray(ref.arrays['reference_target'])
            new,logs=K._fit_weighted_cfm(state,bank,vcfg,reference_actor=ref.actor)
            trace=dict(rule='offline_only_unguarded_proposal; not_deployable')
        else:
            new,logs,trace=fit_replay_policy(state,target,vcfg,recipe,0)
        if K.critic_hash(new)!=frozen: raise AssertionError('Projection changed evaluator')
        result=dict(recipe=recipe,trace=trace,gradient_proposals=len(logs),
            actual_actor_changed=K.c.digest(new['actor'])!=K.c.digest(state['actor']),
            train_before=projection_measure(state,state,target,vcfg,cfg.seed+7211),
            train_after=projection_measure(state,new,target,vcfg,cfg.seed+7211),
            dev_before=projection_measure(state,state,dev,vcfg,cfg.seed+7213),
            dev_after=projection_measure(state,new,dev,vcfg,cfg.seed+7213),
            scope='TRAIN-state fit, disjoint-scene DEV; TRAIN dual temperature reused, same frozen scorer; no environment outcomes',
            model_saved=False,automatic_promotion=False)
        write(out/(name+'.json'),result)
        delta=np.array(result['dev_after']['per_state_energy'])-np.array(result['dev_before']['per_state_energy'])
        summaries[name]=dict(actor_changed=result['actual_actor_changed'],dev_energy_change=stats(delta),
                             interpretation='negative is closer to proxy target; not safety evidence')
        jax.clear_caches()
    return dict(variants=summaries,selection='none; compare every registered variant')


def integration(state,cfg,train,out,settings):
    import jax
    from toydrive import kernels as K
    from toydrive import replay_kernels as R
    from toydrive.replay_schedule import init_schedule,accrue_actor_credit,consume_actor_credit,validate_progress
    results={}
    for recipe in ('full_cfm','no_risk_cfm','uniform_refit_cfm','frozen_target_cfm'):
        work=R.initialize_replay_state(state,cfg); static=None; trace=[]
        progress=init_schedule(settings['integration_critic_updates_per_block'])
        for i in range(settings['integration_blocks']):
            for _ in range(settings['integration_critic_updates_per_block']//settings['critic_chunk']):
                work,logs=R.fit_replay_evaluators(work,train,cfg,updates=settings['critic_chunk'],
                    batch_size=settings['batch_size'],next_actions=settings['next_actions'])
                accrue_actor_credit(progress,len(logs))
            rng=np.random.default_rng(cfg.seed+8101+i)
            x=train['x'][rng.choice(len(train['x']),min(cfg.parents,len(train['x'])),replace=False)]
            target=static if static is not None else R.build_target_from_states(work,x,cfg,recipe,i)
            if recipe=='frozen_target_cfm' and static is None: static=target
            old=K.c.digest((work['q'],work['risk'],work['target_q'],work['target_risk'],work['prior']))
            work,al,at=R.fit_replay_policy(work,target,cfg,recipe,i)
            if K.c.digest((work['q'],work['risk'],work['target_q'],work['target_risk'],work['prior']))!=old:
                raise AssertionError('Actor block changed frozen critics')
            K.finite(work); consume_actor_credit(progress); validate_progress(progress,int(work['replay_updates']))
            trace.append(dict(block=i,target_hash=target.array_hash,optimizer=at,
                              critic_updates=settings['integration_critic_updates_per_block'],actor_proposals=len(al)))
        write(out/(recipe+'.json'),dict(trace=trace,progress=progress,environment_steps=0,
            scope='frozen_data integration; current-actor multi-step truth unavailable after first actor change',
            model_saved=False,online_distribution_shift_validated=False))
        results[recipe]=dict(blocks=len(trace),finite=True)
        jax.clear_caches()
    return results


def score_cached_candidates(state,cfg,root,ev):
    """Real cached follow-ups of the unchanged actor can test refitted evaluators."""
    from toydrive import kernels as K
    from .branches import contrast
    import gzip,json
    frozen=Path(root)/'runs/diagnostic_frozen_8209_mixed_20260929_v1'
    if not (frozen/'result.json').exists(): return dict(status='UNAVAILABLE',reason='No cached branch evidence')
    source=ev.json(frozen/'result.json')['source']
    if source['actor_hash']!=K.c.digest(state['actor']):
        return dict(status='UNAVAILABLE',reason='Cached follow-ups belong to another continuation actor')
    ev.seal(frozen); reports={}; old={}
    for p in sorted(frozen.glob('parent_*.npz')):
        i=int(p.stem.split('_')[-1]); d=ev.arrays(p); old[i]=d
    means=[]; uppers=[]; ys=[]; ks=[]
    for d in old.values():
        x=np.broadcast_to(d['x'],(len(d['actions']),cfg.obs_dim))
        _,pred=predict(state,x,d['actions'],cfg)
        means.append(pred[...,0]); uppers.append(pred[...,2]); ys.append(d['actual']); ks.append(d['known'])
    reports['raw']=contrast(np.stack(means),np.stack(uppers),np.stack(ys),np.stack(ks),cfg.risk_readout)
    expanded=Path(root)/'runs/diagnostic_coverage_8209_mixed_20260929_v1'
    if expanded.exists():
        ev.seal(expanded); groups={}
        for p in sorted(expanded.glob('parent_*_traces.jsonl.gz')):
            i=int(p.name.split('_')[1]); receipt=ev.json(p.with_name(p.name.replace('_traces.jsonl.gz','_receipt.json')))
            if receipt['actor_hash_before']!=source['actor_hash']: raise ValueError('Coverage actor mismatch')
            with gzip.open(ev.touch(p),'rt',encoding='utf-8') as f: traces=[json.loads(s) for s in f if s.strip()]
            index={(r['repeat'],r['label']):r for r in traces}
            if len(index)!=len(traces): raise ValueError('Duplicate cached branch')
            for group in sorted({r['group'] for r in traces}):
                labels=sorted({r['label'] for r in traces if r['group']==group}); reps=sorted({r['repeat'] for r in traces})
                actions=np.asarray([index[reps[0],s]['requested_first_action'] for s in labels],np.float32)
                _,pred=predict(state,np.broadcast_to(old[i]['x'],(len(actions),cfg.obs_dim)),actions,cfg)
                y=np.asarray([[index[r,s]['actual'] for s in labels] for r in reps])
                k=np.asarray([[index[r,s]['known'] for s in labels] for r in reps])
                groups.setdefault(group,[]).append((pred[...,0],pred[...,2],y,k))
        for group,rows in groups.items():
            reports['expanded_'+group]=contrast(*[np.stack([r[i] for r in rows]) for i in range(4)],cfg.risk_readout)
    return dict(status='MEASURED',reports=reports,used_for_fit=False,
                scope='Exact actor only; raw and expanded supports separated; developer diagnostics, not a new test set')


def freeze_dev_dual(dev,train_target,cfg,recipe):
    """Generalization target uses TRAIN's dual, never a new fit on DEV labels."""
    from toydrive import kernels as K
    d=dict(dev.arrays); eta=float(train_target.arrays['temperature'])
    score=d['q']-(0. if recipe=='no_risk_cfm' else cfg.risk_price*d['risk_priority'])
    if recipe=='uniform_refit_cfm' or eta<=0:
        p=np.full_like(d['p'],1/d['p'].shape[-1])
    else:
        logits=(score-score.max(-1,keepdims=True))/eta
        p=np.exp(logits); p/=p.sum(-1,keepdims=True)
    d.update(p=p,temperature=np.asarray(eta),
             empirical_kl=np.sum(p*np.log(np.maximum(p,1e-300)*p.shape[-1]),-1),
             predicted_utility_gain=np.sum((p-1/p.shape[-1])*score,-1))
    return K.Target(d,dev.actor_hash,dev.critic_hash,dev.config_hash,K.c.digest(d),dev.round_index,dev.mode)


def backup_consistency(state,data,cfg):
    """Bellman/CDF residuals are self-consistency diagnostics, NOT true labels."""
    import jax
    import jax.numpy as jnp
    from toydrive import kernels as K
    from toydrive.replay_kernels import first_event_target
    qerrors=[]; rerrors=[]; allowed=[]
    # A fixed, bounded subset, identical for registered evaluator variants.
    for i in range(0,min(len(data['x']),2048),128):
        sl=slice(i,min(i+128,2048)); can=np.asarray(data['bootstrap_allowed'][sl],bool)
        complete=can|np.asarray(data['event'][sl],bool)|np.asarray(data['safe_terminal'][sl],bool)
        nx=jnp.asarray(np.where(can[:,None],data['next_x'][sl],0.),jnp.float32)
        xx=jnp.broadcast_to(nx[:,None],(len(nx),4,cfg.obs_dim))
        z=jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(cfg.seed+9901),i),(len(nx),4,2))
        actions=K.c.flow(state['actor'],xx,z,cfg)
        f=K.cumulative_members(state['target_risk'],state['prior'],xx,actions,cfg,state['risk_calibration'])
        y=np.asarray(first_event_target(f,data['event'][sl],data['safe_terminal'][sl],can))
        current=np.asarray(K.cumulative_members(state['risk'],state['prior'],jnp.asarray(data['x'][sl]),
                            jnp.asarray(data['action'][sl]),cfg,state['risk_calibration']))
        rerrors.extend(np.mean((current[complete]-y[complete])**2,axis=(1,2)).tolist())
        nq=np.asarray(K.c.q_score(state['target_q'],xx,actions)).mean(1)
        qy=data['reward'][sl]+cfg.gamma*np.where(can,nq,0.)
        q=np.asarray(K.c.q_score(state['q'],jnp.asarray(data['x'][sl]),jnp.asarray(data['action'][sl])))
        qerrors.extend(((q[complete]-qy[complete])**2).tolist()); allowed.extend(complete.tolist())
    return dict(q_squared_residual=stats(qerrors),member_cdf_squared_residual=stats(rerrors),
                complete_rows=sum(allowed),examined=len(allowed),
                scope='fixed RNG target-network consistency; not real multi-step outcome accuracy')
