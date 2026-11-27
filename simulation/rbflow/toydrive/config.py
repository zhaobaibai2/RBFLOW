"""Explicit environment, algorithm and experiment identities; no implicit runs."""
from dataclasses import dataclass,asdict
import hashlib
import json
import math
from pathlib import Path

SOURCE_COMMIT='a8936fdaec49dac534f8faf96d976b5c26cd4014'
RECIPES=('ordinary_flow','control','stepwise','stepwise_reset','stepwise_recover',
    'calibrated_recover','risk_guard_recover','calibrated_guard_recover','no_risk','frozen_risk',
    'frozen_target','no_reshape','direct_score','no_risk_matched','frozen_risk_matched',
    'frozen_target_matched','full_cfm','no_risk_cfm','frozen_target_cfm')


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Environment:
    lane_width: float=4.0
    lanes: int=2
    exit_length: float=80.0
    max_steps: int=400
    physics_dt: float=0.01
    decision_repeat: int=5
    lidar_rays: int=240
    lidar_distance: float=50.0
    neighbor_slots: int=4
    replay_atol: float=0.0001
    families: tuple=('static','dynamic','mixed')
    driving_reward: float=1.0
    speed_reward: float=0.1
    success_reward: float=10.0
    collision_penalty: float=5.0
    offroad_penalty: float=5.0

    def __post_init__(self):
        object.__setattr__(self,'families',tuple(self.families))
        if self.lanes!=2 or not 3.5<=self.lane_width<=5.0:raise ValueError('RoadToy-v1 requires two lanes, each 3.5--5 m wide')
        if not 60<=self.exit_length<=100 or self.max_steps<40:raise ValueError('Road length/time budget outside v1 range')
        if self.physics_dt<=0 or self.decision_repeat<1 or self.replay_atol<=0:raise ValueError('Invalid physical time/replay tolerance')
        if self.lidar_rays<16 or self.neighbor_slots<1 or self.lidar_distance<=0:raise ValueError('Invalid observation contract')
        if not self.families or not set(self.families)<={'clear','static','dynamic','mixed'}:raise ValueError('Unknown scenario family')
        if any(not math.isfinite(v) for v in asdict(self).values() if isinstance(v,float)):raise ValueError('Nonfinite environment configuration')

    @property
    def dt(self):return self.physics_dt*self.decision_repeat


@dataclass(frozen=True)
class Algorithm:
    obs_dim: int=0
    horizon: int=40
    heads: int=5
    kappa: float=2.0
    prior_scale: float=0.2
    epsilon: float=0.1
    gamma: float=0.99
    nfe: int=8
    # The historical velocity leak still uses nfe. These opt-in values affect
    # only the ODE solve; None preserves every old action endpoint bitwise.
    flow_solver_steps: int | None=None
    flow_solver_method: str='euler'
    hidden: int=48
    parents: int=32
    branch_actions: int=8
    particles: int=64
    critic_steps: int=450
    actor_steps: int=60
    batch_parents: int=32
    lr: float=0.001
    actor_lr: float=0.0002
    actor_decay: float=12.0
    initial_std: float=0.5
    initial_mean: tuple=(0.0,0.2)
    risk_price: float=100.0
    temperature: float=0.3
    risk_penalty: str='absolute'
    risk_readout: str='terminal'
    seed: int=8107
    q_tail: str='complete_mc'
    min_q_valid_fraction: float=0.05
    work_multiplier: int=8
    actor_objective: str='endpoint'
    q_contrast_weight: float=1.0
    risk_contrast_weight: float=1.0
    q_huber_delta: float=10.0
    target_tau: float=0.005
    foundation_q_weight: float=1.0
    policy_delay: int=2
    max_actor_rms: float=0.03
    # New targets are opt-in in the repair plan; existing plans retain fixed eta.
    target_solver: str='fixed'
    target_kl: float=0.05
    target_min_temperature: float=1.0
    cfm_reference_weight: float=0.0
    # The replay M-step may veto a proposal using independent TRAIN particles.
    replay_cfm_cross_particle_guard: bool=False
    occupancy_nll_weight: float=1.0

    def __post_init__(self):
        object.__setattr__(self,'initial_mean',tuple(self.initial_mean))
        if hasattr(self,'seed_risk_scale') or hasattr(self,'risk_multiplier'):raise ValueError('Forbidden seed-specific risk scaling')
        if (self.horizon,self.heads,self.kappa,self.prior_scale)!=(40,5,2.,.2):raise ValueError('H/K/kappa/prior define the preserved risk design')
        for k in ('nfe','hidden','parents','branch_actions','particles','critic_steps','actor_steps','batch_parents','work_multiplier','policy_delay'):
            if type(getattr(self,k)) is not int or getattr(self,k)<1:raise ValueError('Positive integer required: '+k)
        if self.flow_solver_steps is not None and (type(self.flow_solver_steps) is not int or self.flow_solver_steps<1):
            raise ValueError('Positive integer required: flow_solver_steps')
        if self.flow_solver_method not in ('euler','heun','rk4'):
            raise ValueError('Unknown Flow solver method')
        if self.flow_solver_steps is None and self.flow_solver_method!='euler':
            raise ValueError('Explicit Flow solver steps required for a new method')
        if type(self.replay_cfm_cross_particle_guard) is not bool:
            raise ValueError('replay_cfm_cross_particle_guard must be bool')
        if self.parents<5 or self.branch_actions<2 or self.particles<2 or self.obs_dim<0:raise ValueError('Insufficient dimensions/parent/action coverage')
        if self.q_tail not in ('complete_mc','frozen_bootstrap'):raise ValueError('Unknown Q tail protocol')
        if self.risk_readout!='terminal' or self.risk_penalty!='absolute':raise ValueError('Only pure terminal first-event CDF risk_readout="terminal" is permitted')
        if self.actor_objective not in ('endpoint','weighted_cfm'):raise ValueError('Unknown actor objective')
        if self.target_solver not in ('fixed','kl'):raise ValueError('Unknown target solver')
        if self.target_kl<0 or self.target_min_temperature<=0 or self.cfm_reference_weight<0 or self.occupancy_nll_weight<0:raise ValueError('Invalid target/reference coefficient')
        if not 0<self.gamma<=1 or not 0<self.initial_std<1 or len(self.initial_mean)!=2:raise ValueError('Invalid gamma or initialization')
        if any(abs(v)>=1 for v in self.initial_mean) or not 0<=self.min_q_valid_fraction<=1:raise ValueError('Invalid initialization/Q coverage')
        if min(self.lr,self.actor_lr,self.temperature,self.q_huber_delta,self.max_actor_rms)<=0:raise ValueError('Invalid optimizer/loss scale')
        if min(self.risk_price,self.actor_decay,self.q_contrast_weight,self.risk_contrast_weight,self.foundation_q_weight)<0 or self.seed<0:raise ValueError('Negative coefficient/seed')
        if not 0<self.target_tau<=1:raise ValueError('target_tau must lie in (0,1]')
        if any(not math.isfinite(v) for v in asdict(self).values() if isinstance(v,float)):raise ValueError('Nonfinite algorithm configuration')


def load_plan(path):
    raw=json.loads(Path(path).read_text())
    allowed={'environment','algorithm','rounds','seeds','recipes','evaluation_episodes_per_family',
             'visual_episodes_per_family','gif_stride','max_interactions','stages'}
    if set(raw)-allowed:raise ValueError('Unknown plan keys: '+repr(set(raw)-allowed))
    env=Environment(**raw.get('environment',{}));alg=Algorithm(**raw.get('algorithm',{}))
    seeds=raw.get('seeds',[8107,8209,8311,8413]);recipes=raw.get('recipes',['stepwise_recover','no_risk_matched','frozen_target_matched'])
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or s<0 for s in seeds):raise ValueError('Unique nonnegative seeds required')
    if not recipes or len(set(recipes))!=len(recipes) or not set(recipes)<=set(RECIPES):raise ValueError('Unknown/duplicate recipes')
    plan=dict(environment=asdict(env),algorithm=asdict(alg),rounds=raw.get('rounds',24),seeds=seeds,recipes=recipes,
              evaluation_episodes_per_family=raw.get('evaluation_episodes_per_family',32),
              visual_episodes_per_family=raw.get('visual_episodes_per_family',2),gif_stride=raw.get('gif_stride',4),
              max_interactions=raw.get('max_interactions',10000000))
    for k in ('rounds','evaluation_episodes_per_family','visual_episodes_per_family','gif_stride','max_interactions'):
        if type(plan[k]) is not int or plan[k]<1:raise ValueError('Positive integer required: '+k)
    if plan['visual_episodes_per_family']>plan['evaluation_episodes_per_family']:raise ValueError('Visualizations use a fixed evaluation prefix, not best episodes')
    if 'stages' in raw:
        from .stages import validate_settings
        plan['stages']=validate_settings(raw['stages'])
    return plan
