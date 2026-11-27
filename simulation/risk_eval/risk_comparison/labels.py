"""First event counted after the current action; unknown tails remain censored."""
import numpy as np

def windows(collision,offroad,safe_terminal,starts,horizons=(10,20,40)):
    collision=np.asarray(collision,bool); offroad=np.asarray(offroad,bool)
    if collision.shape!=offroad.shape:raise ValueError('Event shape mismatch')
    n=len(collision); out={}
    for label,event in [('collision',collision),('union',collision|offroad)]:
        y=np.zeros((len(starts),len(horizons)),np.int8); known=np.zeros_like(y,bool)
        tau=np.full(len(starts),-1,np.int32); observed=np.asarray([min(40,n-s) for s in starts])
        for i,s in enumerate(starts):
            future=np.flatnonzero(event[s:min(n,s+40)])
            if len(future):tau[i]=int(future[0]+1)
            for j,h in enumerate(horizons):
                y[i,j]=tau[i]>0 and tau[i]<=h
                known[i,j]=bool(y[i,j] or n-s>=h or safe_terminal)
                # Offroad alone does not imply known future collision-free absorption.
                if label=='collision' and not y[i,j] and n-s<h and offroad[-1]:known[i,j]=False
        out[label]=dict(y=y,known=known,event_time_steps=tau,observed_steps=observed)
    return out
