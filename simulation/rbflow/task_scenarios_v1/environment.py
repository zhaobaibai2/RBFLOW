"""Independent task-distribution MetaDrive adapter, targeting 0.4.3.
Only NPCs are scripted. Ego actions are not filtered. Native execution untested.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import copy
import math
import numpy as np
from .manifest import FAMILIES, SCHEMA, validate_scene
from toydrive.observation import encode, contract


@dataclass(frozen=True)
class TaskEnvConfig:
    max_steps: int = 1000
    observation_time_scale_steps: int = 1000
    physics_dt: float = .01
    decision_repeat: int = 5
    lidar_rays: int = 240
    lidar_distance: float = 50.
    neighbor_slots: int = 4
    driving_reward: float = 1.
    speed_reward: float = .1
    success_reward: float = 10.
    collision_penalty: float = 5.
    offroad_penalty: float = 5.
    replay_atol: float = 1e-4
    families: tuple = FAMILIES

    @property
    def dt(self): return self.physics_dt*self.decision_repeat

    def __post_init__(self):
        for name in ('max_steps','observation_time_scale_steps','decision_repeat','lidar_rays','neighbor_slots'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError('Positive integer required: '+name)
        if not math.isclose(self.dt,.05,rel_tol=0.,abs_tol=1e-12):
            raise ValueError('Task v1 preserves 40 risk bins of 0.05 seconds')
        if not self.lidar_distance>0 or not self.replay_atol>0:
            raise ValueError('Invalid sensing/replay range')
        if any(not math.isfinite(v) for v in asdict(self).values() if isinstance(v,float)):
            raise ValueError('Nonfinite environment configuration')


def speed_mps(v):
    return float(np.linalg.norm(np.asarray(v.velocity,dtype=float)[:2]))


def schedule_speed(points,time_s):
    for left,right in zip(points,points[1:]):
        if time_s<=right[0]:
            f=max(0.,min(1.,(time_s-left[0])/(right[0]-left[0])))
            return float(left[1]+f*(right[1]-left[1]))
    return float(points[-1][1])


def change_fraction(change,time_s):
    if change is None: return 0.
    u=float(np.clip((time_s-change['start_s'])/change['duration_s'],0.,1.))
    return u*u*(3.-2.*u)


class TaskRoadEnv:
    """One engine per process; new scene row required on every reset.
    Physical traffic follows schedules through controls, not teleportation.
    """
    def __init__(self,cfg=None,budget=None):
        self.cfg=TaskEnvConfig() if cfg is None else cfg
        if not isinstance(self.cfg,TaskEnvConfig): raise TypeError('Use TaskEnvConfig')
        if budget is not None and (type(budget) is not int or budget<0):
            raise ValueError('Invalid interaction budget')
        self.budget=budget; self.counts={}; self.attempts={}; self.phase='setup'
        self.env=None; self.objects=[]; self.traffic=[]; self.scene=None
        self.obs_contract=None; self.done=True; self.t=0

    @property
    def total_steps(self): return sum(self.attempts.values())

    def _make_native(self,scene):
        from metadrive.envs.metadrive_env import MetaDriveEnv
        from metadrive.manager.base_manager import BaseManager
        from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
        from metadrive.component.pgblock.first_block import FirstPGBlock
        owner=self

        class TaskTraffic(BaseManager):
            PRIORITY=30

            def after_reset(self):
                ego=owner.env.agent; graph=owner.env.current_map.road_network.graph
                owner.lanes=list(graph[FirstPGBlock.NODE_2][FirstPGBlock.NODE_3])
                if len(owner.lanes)!=2: raise RuntimeError('Task road must have two lanes')
                owner.base_lane=owner.lanes[0]
                es,_=owner.base_lane.local_coordinates(ego.position)
                owner.traffic=[]; owner.objects=[]
                # LENGTH is an instance property, not a numeric class attribute.
                npc_length=float(TrafficDefaultVehicle.DEFAULT_LENGTH)
                for index,spec in enumerate(scene['actors']):
                    lane=owner.lanes[spec['lane']]
                    longitude=es+spec['bumper_gap_m']+.5*(float(ego.LENGTH)+npc_length)
                    if not 3.<longitude<lane.length-6.:
                        raise ValueError('NPC spawn outside actual long lane; no resampling')
                    v=self.spawn_object(TrafficDefaultVehicle,
                        vehicle_config=dict(spawn_lane_index=lane.index,
                            spawn_longitude=longitude,spawn_lateral=spec['lateral_offset_m'],
                            navigation_module=None,enable_reverse=False,
                            show_navi_mark=False,show_dest_mark=False,
                            lidar=dict(num_lasers=0),side_detector=dict(num_lasers=0),
                            lane_line_detector=dict(num_lasers=0)),
                        random_seed=(scene['scene_seed']+index+1)%(2**31))
                    if abs(float(v.LENGTH)-npc_length)>1e-6:
                        raise ValueError('Actual NPC body length differs from declared spawn geometry')
                    v.set_velocity([math.cos(v.heading_theta),math.sin(v.heading_theta)],spec['initial_speed_mps'])
                    if spec['actor_id']=='parked':
                        # A braked dynamic car creeps/jitters in Bullet. A parked
                        # obstacle is a stationary collision body, set once at reset.
                        v.set_static(True)
                    owner.objects.append(v)
                    owner.traffic.append(dict(vehicle=v,spec=copy.deepcopy(spec),
                        desired_speed_mps=spec['initial_speed_mps'],fraction=0.,command=[0.,0.]))
                return {}

            def before_step(self,*args,**kwargs):
                now=owner.t*owner.cfg.dt
                for row in owner.traffic:
                    v=row['vehicle']; spec=row['spec']
                    s,_=owner.base_lane.local_coordinates(v.position)
                    lookahead=max(5.,speed_mps(v)*.7)
                    target=np.asarray(owner.lanes[spec['lane']].position(s+lookahead,spec['lateral_offset_m']))
                    fraction=change_fraction(spec['lane_change'],now)
                    if spec['lane_change'] is not None:
                        other=owner.lanes[spec['lane_change']['to_lane']]
                        target=(1.-fraction)*target+fraction*np.asarray(other.position(s+lookahead,0.))
                    delta=target-np.asarray(v.position)
                    angle=(math.atan2(delta[1],delta[0])-v.heading_theta+math.pi)%(2*math.pi)-math.pi
                    desired=schedule_speed(spec['speed_profile'],now)
                    command=[float(np.clip(1.8*angle,-1.,1.)),
                             -1. if desired<=1e-8 else float(np.clip(.35*(desired-speed_mps(v)),-1.,.6))]
                    row.update(desired_speed_mps=desired,fraction=fraction,command=command)
                    if spec['actor_id']!='parked':
                        v.before_step(command)
                return {}

            def after_step(self,*args,**kwargs):
                for row in owner.traffic: row['vehicle'].after_step()
                return {}

        class NativeTask(MetaDriveEnv):
            def setup_engine(self):
                super().setup_engine()
                self.engine.register_manager('task_scenarios_v1',TaskTraffic())

        c=self.cfg
        native=dict(map=MetaDriveEnv.default_config()['map'],
            map_config=dict(type='block_sequence',config='S',lane_num=2,
                lane_width=scene['lane_width_m'],exit_length=scene['road_length_m']),
            traffic_density=0.,accident_prob=0.,need_inverse_traffic=False,
            num_scenarios=1,start_seed=0,store_map=False,
            use_render=False,image_observation=False,manual_control=False,
            random_agent_model=False,random_spawn_lane_index=False,
            decision_repeat=c.decision_repeat,physics_world_step_size=c.physics_dt,
            horizon=c.max_steps,truncate_as_terminate=False,
            crash_vehicle_done=True,crash_object_done=True,out_of_road_done=True,
            on_continuous_line_done=True,on_broken_line_done=False,
            driving_reward=c.driving_reward,speed_reward=c.speed_reward,
            success_reward=c.success_reward,crash_vehicle_penalty=c.collision_penalty,
            crash_object_penalty=c.collision_penalty,out_of_road_penalty=c.offroad_penalty,
            log_level=50,agent_configs=dict(default_agent=dict(
                spawn_lane_index=(FirstPGBlock.NODE_2,FirstPGBlock.NODE_3,scene['ego_lane']),
                spawn_longitude=scene['ego_spawn_longitude_m'])),
            vehicle_config=dict(enable_reverse=False,
                lidar=dict(num_lasers=c.lidar_rays,distance=c.lidar_distance,num_others=4,
                    add_others_navi=False,gaussian_noise=0.,dropout_prob=0.),
                side_detector=dict(num_lasers=0),lane_line_detector=dict(num_lasers=0),show_lidar=False))
        self.native_config=copy.deepcopy(native)
        return NativeTask(native)

    def reset(self,scene):
        from metadrive.constants import DEFAULT_AGENT
        validate_scene(scene); self.close(); self.scene=copy.deepcopy(scene); self.t=0
        self.seed=scene['scene_seed']; self.family=scene['family']
        try:
            self.env=self._make_native(self.scene); _,info=self.env.reset(seed=0)
            ego=self.env.agent
            ego.set_velocity([math.cos(ego.heading_theta),math.sin(ego.heading_theta)],scene['ego_speed_mps'])
            self.observer=self.env.engine.agent_manager.get_observations()[DEFAULT_AGENT]
            native=self.observer.observe(ego)
            self.native_dim=len(native); current=contract(self.native_dim,self.cfg)
            current.update(time_normalization_steps=self.cfg.observation_time_scale_steps,
                           scenario_metadata_in_observation=False)
            if self.obs_contract is not None and self.obs_contract!=current:
                raise RuntimeError('Observation semantics changed inside environment')
            self.obs_contract=current; self.initial_route_completion=float(ego.navigation.route_completion)
            self.last_info=dict(info,collision=False,out_of_road=False,unsafe=False,
                arrive_dest=False,timeout=False,route_completion=self.initial_route_completion,
                net_route_completion=0.,scenario_id=scene['scenario_id'],formal_role=scene['role'])
            self._check_initial_geometry(); self.obs=self._encode(native); self.done=False
            return self.obs.copy(),dict(self.last_info)
        except BaseException:
            self.close(); raise

    def _check_initial_geometry(self):
        rows=[]
        for index,v in enumerate([self.env.agent]+self.objects):
            s,lateral=self.base_lane.local_coordinates(v.position)
            rows.append(dict(index=index,s_m=float(s),lateral_m=float(lateral),
                length_m=float(v.LENGTH),width_m=float(v.WIDTH),initial_speed_mps=speed_mps(v)))
        for i,a in enumerate(rows):
            for b in rows[:i]:
                if (abs(a['s_m']-b['s_m'])<.5*(a['length_m']+b['length_m'])+.1 and
                    abs(a['lateral_m']-b['lateral_m'])<.5*(a['width_m']+b['width_m'])+.1):
                    raise ValueError('Overlapping reset bodies; no resampling')
        gaps=[r['s_m']-rows[0]['s_m']-.5*(r['length_m']+rows[0]['length_m']) for r in rows[1:]]
        if any(abs(actual-spec['bumper_gap_m'])>.02 for actual,spec in zip(gaps,self.scene['actors'])):
            raise ValueError('Actual bumper gap differs from registered physical placement')
        self.initial_geometry=dict(vehicles=rows,bumper_gaps_m=gaps,
            initial_overlap_checked=True,dynamic_feasibility_certified=False)

    def _encode(self,native):
        detected=getattr(self.observer,'detected_objects',None)
        if detected is None: detected=[]
        return encode(native,self.env.agent,detected,self.cfg.neighbor_slots,
            self.cfg.lidar_distance,self.t/self.cfg.observation_time_scale_steps,self.cfg.lidar_rays)

    def step(self,action):
        if self.done: raise RuntimeError('step after terminal/truncation')
        action=np.asarray(action,dtype=np.float32)
        if action.shape!=(2,) or not np.isfinite(action).all() or np.max(np.abs(action))>1.000001:
            raise ValueError('Finite [steering,throttle/brake] in [-1,1] required')
        if self.budget is not None and self.total_steps>=self.budget:
            raise RuntimeError('Interaction budget exhausted')
        self.attempts[self.phase]=self.attempts.get(self.phase,0)+1
        native,reward,terminal,truncated,raw=self.env.step(action)
        self.counts[self.phase]=self.counts.get(self.phase,0)+1; self.t+=1; info=dict(raw)
        collision=any(bool(info.get(k,False)) for k in
            ('crash_vehicle','crash_object','crash_building','crash_human','crash_sidewalk','crash'))
        offroad=bool(info.get('out_of_road',False)); unsafe=collision or offroad
        success=bool(info.get('arrive_dest',False)); terminal=bool(terminal or unsafe or success)
        truncated=bool((truncated or self.t>=self.cfg.max_steps) and not terminal)
        if terminal and not (unsafe or success): raise RuntimeError('Unclassified native terminal')
        progress=float(info.get('route_completion',self.env.agent.navigation.route_completion))
        if not math.isfinite(progress) or not math.isfinite(reward): raise FloatingPointError('Nonfinite native output')
        info.update(collision=collision,out_of_road=offroad,unsafe=unsafe,
            arrive_dest=success,safe_terminal=success and not unsafe,timeout=truncated,
            route_completion=float(np.clip(progress,0.,1.)),net_route_completion=progress-self.initial_route_completion,
            speed_mps=speed_mps(self.env.agent),step=self.t,control_dt=self.cfg.dt,
            requested_action=action.tolist(),executed_action=action.tolist(),
            action_record_scope='native step request; not independent actuator measurement',
            scenario_id=self.scene['scenario_id'],formal_role=self.scene['role'],
            family=self.family,difficulty=self.scene['difficulty'],
            event_protocol='collision_union_offroad_v1',scene_protocol=SCHEMA,native_reward=float(reward))
        self.last_info=info; self.done=terminal or truncated; self.obs=self._encode(native)
        return self.obs.copy(),float(reward),terminal,truncated,dict(info)

    def frame(self):
        def data(v):
            return dict(position=np.asarray(v.position)[:2].astype(float).tolist(),heading=float(v.heading_theta),
                velocity=np.asarray(v.velocity)[:2].astype(float).tolist(),length=float(v.LENGTH),width=float(v.WIDTH))
        return dict(time=self.t*self.cfg.dt,ego=data(self.env.agent),
            obstacles=[dict(data(r['vehicle']),actor_id=r['spec']['actor_id'],desired_speed_mps=r['desired_speed_mps'],
                lane_change_fraction=r['fraction'],npc_command=r['command']) for r in self.traffic],
            progress=float(self.last_info['route_completion']),collision=bool(self.last_info['collision']),
            offroad=bool(self.last_info['out_of_road']),success=bool(self.last_info['arrive_dest']))

    def fingerprint(self):
        values=[float(self.t)]
        for v in [self.env.agent]+self.objects:
            values.extend([*np.asarray(v.position)[:2],*np.asarray(v.velocity)[:2],v.heading_theta])
        return np.asarray(values+list(self.obs),dtype=np.float64)

    def geometry(self):
        nav=self.env.agent.navigation; graph=self.env.current_map.road_network.graph
        lanes=[l for a,b in zip(nav.checkpoints[:-1],nav.checkpoints[1:]) for l in graph[a][b]]
        return dict(lanes=[dict(center=[np.asarray(l.position(s,0.)).tolist() for s in np.linspace(0.,l.length,80)],
            width=float(l.width)) for l in lanes],
            goal=np.asarray(nav.final_lane.position(nav.final_lane.length-5.,0.)).tolist(),
            route_nodes=list(nav.checkpoints),scenario_id=self.scene['scenario_id'],
            initial_geometry=copy.deepcopy(self.initial_geometry))

    def close(self):
        if self.env is not None:
            try: self.env.close()
            finally: self.env=None
        self.objects=[]; self.traffic=[]; self.done=True


def replay_prefix(env,scene,actions,fingerprints):
    """Optional diagnostic API. Never invoked by generation or on import."""
    env.reset(scene)
    if len(fingerprints)!=len(actions)+1: raise ValueError('Prefix length mismatch')
    maximum=0.
    for i,expected in enumerate(fingerprints):
        actual=env.fingerprint(); expected=np.asarray(expected)
        if actual.shape!=expected.shape: raise RuntimeError('Replay shape mismatch')
        error=float(np.max(np.abs(actual-expected))); maximum=max(maximum,error)
        if error>env.cfg.replay_atol: raise RuntimeError('Replay failed; no branch label')
        if i<len(actions):
            _,_,term,trunc,_=env.step(actions[i])
            if term or trunc: raise RuntimeError('Parent prefix terminal')
    return maximum
