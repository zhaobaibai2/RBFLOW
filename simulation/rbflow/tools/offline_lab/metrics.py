"""Pure NumPy metrics: explicit censoring, policy scope and group denominators."""
from __future__ import annotations
import numpy as np


def stats(a):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    if not len(a): return dict(count=0, mean=None, std=None, min=None, max=None)
    if not np.isfinite(a).all(): raise ValueError('Nonfinite metric input')
    return dict(count=len(a), mean=float(a.mean()), std=float(a.std()),
                min=float(a.min()), max=float(a.max()),
                p05=float(np.quantile(a,.05)), median=float(np.median(a)), p95=float(np.quantile(a,.95)))


def followup_labels(events, terminated, safe_terminal, horizon):
    """From one logged trajectory; caller must verify SAME continuation actor."""
    e = np.asarray(events, bool); n = len(e)
    if n == 0 or horizon < 1: raise ValueError('Empty trajectory/horizon')
    if np.any(e[:-1]) or (e[-1] and not terminated):
        raise ValueError('ToyDrive first dangerous event must terminate the episode')
    if bool(terminated) != bool(e[-1] or safe_terminal):
        raise ValueError('Unclassified or contradictory terminal')
    t = np.arange(n)[:, None]; end = np.minimum(t + np.arange(1,horizon+1)[None], n)
    counts = np.r_[0,np.cumsum(e)]
    y = counts[end] > counts[t]
    known = y | (t + np.arange(1,horizon+1)[None] <= n) | bool(terminated)
    return y, known


def returns_mc(rewards, gamma, terminated):
    r = np.asarray(rewards, float); g = 0.; y = np.empty(len(r))
    for i in range(len(r)-1,-1,-1): g = float(r[i])+gamma*g; y[i]=g
    return y, np.full(len(r), bool(terminated))


def probability(pred, truth, known):
    p,y,k = np.asarray(pred,float), np.asarray(truth,bool), np.asarray(known,bool)
    if p.shape != y.shape or y.shape != k.shape: raise ValueError('Probability/label shape mismatch')
    if not np.isfinite(p).all() or np.any(p < -1e-6) or np.any(p > 1+1e-6):
        raise ValueError('Not a probability; do not pass U here')
    p=np.clip(p,0,1); pp,yy=p[k],y[k].astype(float)
    if len(pp)==0: return dict(known=0, positive=0, negative=0, brier=None, nll=None, bins=[])
    bins=[]
    for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        mask=(pp>=lo)&((pp<hi) if hi<1 else (pp<=hi))
        bins.append(dict(lower=float(lo),upper=float(hi),count=int(mask.sum()),
                         prediction=float(pp[mask].mean()) if mask.any() else None,
                         observed=float(yy[mask].mean()) if mask.any() else None))
    return dict(known=len(pp),positive=int(yy.sum()),negative=int(len(pp)-yy.sum()),
        brier=float(np.mean((pp-yy)**2)), always_zero_brier=float(yy.mean()),
        nll=float(-np.mean(yy*np.log(np.clip(pp,1e-7,1))+(1-yy)*np.log(np.clip(1-pp,1e-7,1)))),
        positive_prediction=stats(pp[yy==1]),negative_prediction=stats(pp[yy==0]),bins=bins,
        calibration_certified=False)


def group_interval(values, seed=0, repeats=1000):
    """Resample independent episode/scene summaries, never individual windows."""
    x=np.asarray(values,float)
    if len(x)<2: return dict(groups=len(x),mean=float(x.mean()) if len(x) else None,interval=None)
    rng=np.random.default_rng(seed)
    means=x[rng.integers(0,len(x),(repeats,len(x)))].mean(-1)
    return dict(groups=len(x),mean=float(x.mean()),interval=np.quantile(means,[.025,.975]).tolist(),
                scope='descriptive_group_bootstrap; no_multiple_comparison_correction')


def rank_pairs(prediction, truth, known, tolerance=1e-8):
    correct=count=ties=parents=0
    for p,y,k in zip(np.asarray(prediction),np.asarray(truth),np.asarray(known,bool)):
        j,l=np.tril_indices(len(p),-1)
        use=k[j]&k[l]&(np.abs(y[j]-y[l])>tolerance)
        signs=(p[j]-p[l])*(y[j]-y[l]); v=signs[use]
        count+=len(v); ties+=int((v==0).sum()); correct+=float((v>0).sum()+.5*(v==0).sum())
        parents+=int(len(v)>0)
    return dict(informative_pairs=count,informative_parents=parents,prediction_ties=ties,
                accuracy=correct/count if count else None,
                status='INFORMATIVE' if count else 'INSUFFICIENT_ACTION_CONTRAST',
                independent_sample_count=parents)


def priority(curve, mode):
    if mode=='terminal': return curve[...,-1]
    if mode=='time': return curve.mean(-1)
    if mode=='terminal_plus_time': return curve[...,-1]+curve.mean(-1)
    raise ValueError('Unknown priority readout')


def target_summary(bank, price):
    p=np.asarray(bank['p'],float); a=np.asarray(bank['target'],float)
    if p.shape!=a.shape[:-1] or np.any(p<0) or not np.allclose(p.sum(-1),1,atol=1e-6):
        raise ValueError('Invalid target probability bank')
    q=np.asarray(bank['q']); risk=np.asarray(bank['risk_priority'])
    uniform=1/p.shape[-1]
    return dict(states=len(p),candidates=p.shape[1],
        weight_ess=stats(1/np.sum(p*p,-1)),
        ess_is_not_action_diversity=True,
        kl_to_uniform=stats(np.sum(p*np.log(np.maximum(p,1e-300)/uniform),-1)),
        tv_to_uniform=stats(.5*np.abs(p-uniform).sum(-1)),
        q_range=stats(np.ptp(q,axis=-1)),risk_priority_range=stats(np.ptp(risk,axis=-1)),
        priced_risk_range=stats(price*np.ptp(risk,axis=-1)),
        steering_std=stats(a[...,0].std(-1)),longitudinal_std=stats(a[...,1].std(-1)),
        brake_mass=stats(np.sum(p*(a[...,1]<0),-1)),
        action_boundary_fraction=float(np.mean(np.abs(a)>=.99)),
        temperature=float(bank['temperature']),
        predicted_q_gain=stats(np.sum((p-uniform)*q,-1)),
        predicted_priority_change=stats(np.sum((p-uniform)*risk,-1)))


def coverage(actions):
    a=np.asarray(actions,float)
    centered=a-a.mean(1,keepdims=True)
    cov=np.einsum('bki,bkj->bij',centered,centered)/a.shape[1]
    eig=np.linalg.eigvalsh(cov)
    return dict(states=len(a),steering_std=stats(a[...,0].std(1)),
        longitudinal_std=stats(a[...,1].std(1)),covariance_min_eigenvalue=stats(eig[:,0]),
        brake_fraction=stats((a[...,1]<0).mean(1)),
        exact_unique_per_state=[len(np.unique(row,axis=0)) for row in a],
        p05_p95_width=stats((np.quantile(a,.95,axis=1)-np.quantile(a,.05,axis=1)).reshape(-1)),
        boundary_fraction=float(np.mean(np.abs(a)>=.99)))
