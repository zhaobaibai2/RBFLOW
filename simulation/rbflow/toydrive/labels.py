"""Event/censor labels independent of JAX and the simulator."""
import numpy as np

def branch_labels(rewards,events,terminated,truncated,success,horizon,gamma,tail_value=None):
    rewards=np.asarray(rewards,float); events=np.asarray(events,bool)
    if rewards.ndim!=1 or len(rewards)!=len(events) or not len(rewards):
        raise ValueError('Nonempty branch rewards/events required')
    if terminated and truncated: raise ValueError('Conflicting terminal semantics')
    if not (terminated or truncated): raise ValueError('Collector stopped without a terminal/censor reason')
    hits=np.flatnonzero(events[:horizon]); has=bool(len(hits))
    event_time=int(hits[0]+1) if has else horizon+1
    actual_observed=min(len(rewards),horizon)
    # Only real safe goal termination, NOT timeout, permits an absorbing tail.
    safe_terminal=bool(terminated and success and not events.any())
    observed=event_time if has else horizon if safe_terminal else actual_observed
    known=(np.arange(1,horizon+1)<=observed)|has|safe_terminal
    value=float(np.dot(rewards,gamma**np.arange(len(rewards))))
    q_valid=bool(terminated)
    if truncated and tail_value is not None:
        if not np.isfinite(tail_value): raise ValueError('Nonfinite frozen bootstrap')
        value+=gamma**len(rewards)*float(tail_value);q_valid=True
    return dict(returns=value,q_valid=q_valid,has_event=has,event_time=event_time,
                observed=observed,actual_observed=actual_observed,cdf_known=known,
                safe_terminal=safe_terminal,truncated=bool(truncated),branch_steps=len(rewards))

