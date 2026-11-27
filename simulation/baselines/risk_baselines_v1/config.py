"""Versioned algorithm parameters; changes create a distinct experiment."""
from dataclasses import dataclass

ONLINE=('TD3','TD3_LAG','FCSRL_TD3_LAG')
OFFLINE=('FISOR','DIFFUSION_BC')

@dataclass(frozen=True)
class AgentConfig:
    method: str
    obs_dim: int=312
    action_dim: int=2
    width: int=256
    latent_dim: int=64
    lr: float=3e-4
    discount: float=.99
    target_tau: float=.05
    encoder_target_tau: float=.01
    nstep: int=10
    unroll: int=4
    policy_delay: int=2
    policy_noise: float=.2
    noise_clip: float=.5
    exploration_noise: float=.05
    feasibility_discount: float=.9
    buckets: int=63
    bucket_low: float=-2.
    bucket_high: float=4.
    dynamics_weight: float=.5
    feasibility_weight: float=1.
    # Preserve the published code's encoder-only optimizer by default.
    # True is an explicitly different, corrected-head experiment, not the native port.
    train_auxiliary_heads: bool=False
    lagrangian_kp: float=1.
    lagrangian_ki: float=.1
    lagrangian_kd: float=.1
    lagrangian_max: float=100.
    cost_limit: float=.05
    diffusion_steps: int=5
    diffusion_candidates: int=64
    diffusion_temperature: float=1.
    time_dim: int=64
    reward_expectile: float=.8
    cost_expectile: float=.8
    reward_temperature: float=3.
    cost_temperature: float=3.
    unsafe_weight_cap: float=200.
    actor_tau: float=.001
    extraction: str='minqc'

    def __post_init__(self):
        if self.method not in ONLINE+OFFLINE: raise ValueError('Unknown method')
        if self.action_dim!=2 or self.obs_dim<1: raise ValueError('Task V1 action/observation contract')
        if not (self.nstep>=self.unroll>=1 and self.width>0 and self.latent_dim>1):
            raise ValueError('Invalid network/sequence dimensions')
        if self.time_dim%2 or self.diffusion_steps<1 or self.diffusion_candidates<1:
            raise ValueError('Invalid diffusion architecture')
        if not (0<self.discount<1 and 0<self.target_tau<=1 and self.lr>0):
            raise ValueError('Invalid learning configuration')
        if self.policy_delay<1 or self.lagrangian_ki<=0 or not 0<=self.cost_limit<=1:
            raise ValueError('Cost limit is discounted episode joint-event cost, not a safety guarantee')
        if self.extraction not in ('minqc','maxq'): raise ValueError('Explicit FISOR extraction required')

    @property
    def features(self): return self.method=='FCSRL_TD3_LAG'
    @property
    def constrained(self): return self.method in ('TD3_LAG','FCSRL_TD3_LAG')
