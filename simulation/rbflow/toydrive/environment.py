"""A real MetaDrive road; only obstacles have scripted controllers.

One active engine per process, rebuilt for each episode. No controller, selector
or shield alters an ego action.
Reset-and-prefix replay is checked before EVERY counterfactual intervention.
"""
import copy
import math
import numpy as np
from .config import Environment
from .observation import encode, contract


class InteractionLimit(RuntimeError):
    pass


class RoadEnv:
    def __init__(self,cfg: Environment,budget=None):
        from metadrive.envs.metadrive_env import MetaDriveEnv
        self.cfg=cfg; self.budget=budget; self.counts={}; self.attempts={}; self.phase='setup'
        # MetaDrive 0.4.3 only accepts a custom map_config when the easy `map`
        # value stays equal to its class default. The actual one-block straight
        # road is selected explicitly by map_config below.
        default_map=MetaDriveEnv.default_config()['map']
        native=dict(map=default_map,
                    map_config=dict(type='block_sequence',config='S',lane_num=2,
                                    lane_width=cfg.lane_width,exit_length=cfg.exit_length),
                    traffic_density=0.,accident_prob=0.,need_inverse_traffic=False,
                    num_scenarios=1,start_seed=0,store_map=True,
                    use_render=False,image_observation=False,manual_control=False,
                    random_agent_model=False,random_spawn_lane_index=False,
                    decision_repeat=cfg.decision_repeat,physics_world_step_size=cfg.physics_dt,
                    horizon=cfg.max_steps,truncate_as_terminate=False,
                    crash_vehicle_done=True,crash_object_done=True,out_of_road_done=True,
                    on_continuous_line_done=True,on_broken_line_done=False,
                    driving_reward=cfg.driving_reward,speed_reward=cfg.speed_reward,
                    success_reward=cfg.success_reward,crash_vehicle_penalty=cfg.collision_penalty,
                    crash_object_penalty=cfg.collision_penalty,out_of_road_penalty=cfg.offroad_penalty,
                    log_level=50,vehicle_config=dict(lidar=dict(num_lasers=cfg.lidar_rays,distance=cfg.lidar_distance,
                    num_others=4,add_others_navi=False,gaussian_noise=0.,dropout_prob=0.),
                    side_detector=dict(num_lasers=0),lane_line_detector=dict(num_lasers=0),show_lidar=False))
        self.env=MetaDriveEnv(native); self.objects=[]; self.specs=[]; self.done=True; self.native_config=native
        self.obs_contract=None; self.t=0; self.seed=None; self.family=None
        self.formal_scene=None; self.formal_manager=None

    def _make_formal_env(self, scene):
        """Build the pinned MetaDrive scene controller without importing JAX."""
        from metadrive.envs.metadrive_env import MetaDriveEnv
        from metadrive.manager.base_manager import BaseManager
        from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle

        owner = self
        default_map = MetaDriveEnv.default_config()['map']

        class SceneTraffic(BaseManager):
            PRIORITY = 30

            def after_reset(self):
                self.traffic = []
                ego = owner.env.agent
                lanes = ego.navigation.current_ref_lanes
                ego_lane = int(ego.lane_index[-1])
                count = int(scene.get('traffic_count', 0))
                for index in range(count):
                    lane_id = ego_lane
                    if scene['kind'] in ('cut_in', 'merge') and index == 0:
                        lane_id = (ego_lane + 1) % len(lanes)
                    if scene['kind'] == 'dense':
                        lane_id = index % len(lanes)
                    if scene['kind'] == 'occlusion' and index > 0:
                        lane_id = (ego_lane + index) % len(lanes)
                    lane = lanes[lane_id]
                    longitude = 5. + float(scene['gap']) + (index // len(lanes)) * 14.
                    if scene['kind'] == 'occlusion':
                        longitude = 5. + float(scene['gap']) + index * 9.
                    if scene.get('spawn_geometry_version') == 'merge-initial-lane-v2' and scene['kind'] == 'merge':
                        if not 0. < longitude < lane.length - 3.:
                            raise ValueError('Registered merge spawn is outside initial lane interior')
                    vehicle = self.spawn_object(
                        TrafficDefaultVehicle,
                        vehicle_config=dict(
                            spawn_lane_index=lane.index, spawn_longitude=longitude,
                            spawn_lateral=0., enable_reverse=False,
                            show_navi_mark=False, show_dest_mark=False,
                            lidar=dict(num_lasers=0), side_detector=dict(num_lasers=0),
                            lane_line_detector=dict(num_lasers=0)),
                        random_seed=int(scene['seed']) + index + 1)
                    vehicle.set_velocity(
                        [math.cos(vehicle.heading_theta), math.sin(vehicle.heading_theta)],
                        float(scene['lead_speed']))
                    self.traffic.append(dict(vehicle=vehicle, index=index, target_lane=lane_id))

            def before_step(self, *args, **kwargs):
                t = owner.t * owner.cfg.dt
                for row in self.traffic:
                    vehicle = row['vehicle']; current = scene
                    lanes = vehicle.navigation.current_ref_lanes
                    lane_id = min(row['target_lane'], len(lanes) - 1)
                    if current['kind'] == 'cut_in' and row['index'] == 0 and t >= float(current['cut_in_time']):
                        lane_id = min(owner.spawn_lane, len(lanes) - 1)
                    lane = lanes[lane_id]
                    longitude, _ = lane.local_coordinates(vehicle.position)
                    target = np.asarray(lane.position(min(longitude + max(5., vehicle.speed * .7), lane.length), 0.))
                    delta = target - vehicle.position
                    heading = math.atan2(delta[1], delta[0])
                    steering = float(np.clip(1.8 * ((heading - vehicle.heading_theta + np.pi) % (2*np.pi) - np.pi), -1., 1.))
                    throttle = float(np.clip((float(current['lead_speed']) - vehicle.speed) * .25, -1., .5))
                    if current['kind'] in ('brake', 'occlusion') and row['index'] == 0 and t >= float(current['brake_time']):
                        throttle = -float(current['brake_strength'])
                    vehicle.before_step([steering, throttle])

            def after_step(self, *args, **kwargs):
                for row in self.traffic:
                    row['vehicle'].after_step()

        class FormalMetaDrive(MetaDriveEnv):
            def setup_engine(self):
                super().setup_engine()
                owner.formal_manager = SceneTraffic()
                self.engine.register_manager('toydrive_formal_scene', owner.formal_manager)

        lane_num = 3
        native = dict(
            map=default_map,
            map_config=dict(type='block_sequence', config=scene['map'], lane_num=lane_num,
                            lane_width=3.5, exit_length=40. if scene['kind'] == 'merge' else 150.),
            traffic_density=0., accident_prob=0., need_inverse_traffic=False,
            num_scenarios=1, start_seed=int(scene['seed']), store_map=False,
            use_render=False, image_observation=False, manual_control=False,
            random_agent_model=False, random_spawn_lane_index=False,
            decision_repeat=self.cfg.decision_repeat, physics_world_step_size=self.cfg.physics_dt,
            horizon=self.cfg.max_steps, truncate_as_terminate=False,
            crash_vehicle_done=True, crash_object_done=True, out_of_road_done=True,
            on_continuous_line_done=False, on_broken_line_done=False,
            driving_reward=self.cfg.driving_reward, speed_reward=self.cfg.speed_reward,
            success_reward=self.cfg.success_reward, crash_vehicle_penalty=self.cfg.collision_penalty,
            crash_object_penalty=self.cfg.collision_penalty, out_of_road_penalty=self.cfg.offroad_penalty,
            log_level=50,
            agent_configs=dict(default_agent=dict(
                spawn_lane_index=('>>', '>>>', 2 if scene['kind'] == 'merge' else 1),
                spawn_longitude=5.)),
            vehicle_config=dict(enable_reverse=False,
                lidar=dict(num_lasers=self.cfg.lidar_rays, distance=self.cfg.lidar_distance,
                           num_others=4, add_others_navi=False, gaussian_noise=0., dropout_prob=0.),
                side_detector=dict(num_lasers=0), lane_line_detector=dict(num_lasers=0), show_lidar=False))
        return FormalMetaDrive(native)

    @property
    def total_steps(self):
        return sum(self.attempts.values())

    def _count(self):
        if self.budget is not None and self.total_steps>=self.budget:
            raise InteractionLimit('Interaction ceiling exhausted; no automatic budget reset')
        # Count attempted interactions even if the simulator fails partway through.
        self.attempts[self.phase]=self.attempts.get(self.phase,0)+1

    def reset(self,seed,family=None):
        if isinstance(seed, dict):
            return self._reset_formal(seed)
        from metadrive.component.vehicle.vehicle_type import DefaultVehicle
        from metadrive.constants import DEFAULT_AGENT
        from metadrive.component.pgblock.first_block import FirstPGBlock
        if type(seed) is not int or not 0<=seed<10000000 or family not in ('clear','static','dynamic','mixed'):
            raise ValueError('Invalid scenario identity')
        # MetaDrive 0.4.3's in-place Engine.reset can accumulate small physics
        # state differences across long episodes. Those differences grow during
        # prefix replay and make counterfactual branches start from another
        # state. Recreate the singleton engine at every episode boundary so an
        # identical seed and action prefix yields an identical physical state.
        self.env.close()
        self.objects=[]; self.specs=[]; self.t=0; self.seed=seed; self.family=family
        # The road geometry is fixed. scene seed randomizes obstacle layout, not
        # ten million cached map entries in PGMapManager.
        native,info=self.env.reset(seed=0)
        ego=self.env.agent
        # The spawn segment is only 10 m long. Place obstacles on the subsequent
        # long straight segment, NOT on current_ref_lanes at the spawn point.
        graph=self.env.current_map.road_network.graph
        self.lanes=list(graph[FirstPGBlock.NODE_2][FirstPGBlock.NODE_3])
        self.entrance_lanes=list(graph[FirstPGBlock.NODE_1][FirstPGBlock.NODE_2])
        if len(self.lanes)!=2: raise RuntimeError('RoadToy requires two forward reference lanes')
        self.base_lane=self.lanes[0]
        longitudinal,_=self.base_lane.local_coordinates(ego.position)
        rng=np.random.default_rng(np.random.SeedSequence([seed,0x524F4144]))
        specs=[]
        if family in ('static','mixed'):
            lane=int(rng.integers(0,2)); s=float(longitudinal+rng.uniform(20.,28.))
            specs.append(dict(kind='parked',lane=lane,s=s,speed=0.))
        if family in ('dynamic','mixed'):
            lane=1-specs[0]['lane'] if specs else int(rng.integers(0,2))
            s=float(longitudinal+rng.uniform(40.,48.) if specs else longitudinal+rng.uniform(18.,26.))
            specs.append(dict(kind='slow_lead',lane=lane,s=s,speed=float(rng.uniform(1.5,3.0))))
        for i,spec in enumerate(specs):
            lane=self.lanes[spec['lane']]
            if spec['s']>=lane.length-12.:
                raise ValueError('Obstacle layout does not fit physical lane; no resampling until success')
            vc=copy.deepcopy(self.env.config['vehicle_config'])
            vc.update(dict(navigation_module=None,show_navi_mark=False,show_dest_mark=False))
            obj=self.env.engine.spawn_object(DefaultVehicle,vehicle_config=vc,
                       position=lane.position(spec['s'],0),heading=lane.heading_theta_at(spec['s']),
                       random_seed=int(seed+i+1))
            self.objects.append(obj); self.specs.append(spec)
        # Re-observe AFTER spawning obstacles; do not use the stale reset vector.
        self.observer=self.env.engine.agent_manager.get_observations()[DEFAULT_AGENT]
        native=self.observer.observe(ego)
        self.native_dim=len(native); new_contract=contract(self.native_dim,self.cfg)
        if self.obs_contract is not None and self.obs_contract!=new_contract:
            raise RuntimeError('Native observation schema changed in one study')
        self.obs_contract=new_contract; self.done=False
        self.last_info=dict(info,scene_seed=seed,native_map_seed=0,collision=False,out_of_road=False,unsafe=False,arrive_dest=False,
                            route_completion=float(ego.navigation.route_completion),timeout=False)
        self.initial_route_completion=float(ego.navigation.route_completion)
        self.obs=self._encode(native)
        return self.obs.copy(),dict(self.last_info)

    def _reset_formal(self, scene):
        from metadrive.constants import DEFAULT_AGENT
        if set(('scenario_id', 'kind', 'map', 'seed')) - set(scene):
            raise ValueError('Formal scene row is incomplete')
        if scene['kind'] not in ('clear', 'brake', 'cut_in', 'dense', 'occlusion', 'merge'):
            raise ValueError('Unknown formal scenario family')
        if type(scene['seed']) is not int or scene['seed'] < 0:
            raise ValueError('Invalid formal scenario seed')
        self.env.close()
        self.formal_scene = copy.deepcopy(scene)
        self.formal_native = True
        self.objects=[]; self.specs=[]; self.t=0; self.seed=int(scene['seed']); self.family=scene['kind']
        self.spawn_lane = 2 if scene['kind'] == 'merge' else 1
        self.env = self._make_formal_env(scene)
        native, info = self.env.reset(seed=int(scene['seed']))
        ego = self.env.agent
        ego.set_velocity([math.cos(ego.heading_theta), math.sin(ego.heading_theta)], float(scene['ego_speed']))
        self.lanes = list(ego.navigation.current_ref_lanes)
        self.entrance_lanes = list(self.lanes)
        self.base_lane = self.lanes[0]
        traffic = getattr(self.formal_manager, 'traffic', [])
        self.objects = [row['vehicle'] for row in traffic]
        self.specs = [dict(kind=scene['kind'], lane=int(row['target_lane']), s=0., speed=float(scene['lead_speed'])) for row in traffic]
        self.observer = self.env.agent_manager.get_observations()[DEFAULT_AGENT]
        native = self.observer.observe(ego)
        self.native_dim = len(native); new_contract = contract(self.native_dim, self.cfg)
        if self.obs_contract is not None and self.obs_contract != new_contract:
            raise RuntimeError('Native observation schema changed in one study')
        self.obs_contract = new_contract; self.done = False
        self.last_info = dict(info, scene_seed=self.seed, native_map_seed=self.seed,
                              collision=False, out_of_road=False, unsafe=False,
                              arrive_dest=False, route_completion=float(ego.navigation.route_completion),
                              timeout=False, scenario_id=scene['scenario_id'], formal_role=scene.get('formal_role'))
        self.initial_route_completion = float(ego.navigation.route_completion)
        self.obs = self._encode(native)
        return self.obs.copy(), dict(self.last_info)

    def _encode(self,native):
        detected=getattr(self.observer,'detected_objects',None)
        if detected is None: detected=[]
        return encode(native,self.env.agent,detected,self.cfg.neighbor_slots,self.cfg.lidar_distance,self.t/self.cfg.max_steps,self.cfg.lidar_rays)

    def step(self,action):
        if self.done: raise RuntimeError('step after termination/truncation')
        action=np.asarray(action,dtype=np.float32)
        if action.shape!=(2,) or not np.isfinite(action).all() or np.max(np.abs(action))>1.000001:
            raise ValueError('Action must be finite [steering,throttle/brake] in [-1,1]')
        for obj,spec in zip(self.objects,self.specs):
            if self.formal_scene is not None:
                break
            lane=self.lanes[spec['lane']]; s,lat=lane.local_coordinates(obj.position)
            angle=(lane.heading_theta_at(s)-obj.heading_theta+np.pi)%(2*np.pi)-np.pi
            steer=float(np.clip(1.4*angle-0.15*lat,-.4,.4))
            speed=float(np.linalg.norm(np.asarray(obj.velocity)[:2]))
            throttle=-1. if spec['speed']==0 else float(np.clip(.35*(spec['speed']-speed),-1.,.6))
            obj.before_step([steer,throttle])
        self._count()
        native,reward,terminated,truncated,raw=self.env.step(action)
        self.counts[self.phase]=self.counts.get(self.phase,0)+1
        if self.formal_scene is None:
            for obj in self.objects: obj.after_step()
        self.t+=1; info=dict(raw)
        crash_keys=('crash_vehicle','crash_object','crash_building','crash_human','crash_sidewalk')
        collision=any(bool(info.get(k,False)) for k in crash_keys) or bool(info.get('crash',False))
        offroad=bool(info.get('out_of_road',False)); unsafe=collision or offroad
        success=bool(info.get('arrive_dest',False))
        terminated=bool(terminated or unsafe or success)
        truncated=bool((truncated or self.t>=self.cfg.max_steps) and not terminated)
        if terminated and not (unsafe or success):
            raise RuntimeError('Unclassified terminal; refusing to label it safe')
        progress=info.get('route_completion',self.env.agent.navigation.route_completion)
        if not np.isfinite(progress) or not np.isfinite(reward):
            raise FloatingPointError('Nonfinite simulator result')
        info.update(collision=collision,out_of_road=offroad,unsafe=unsafe,arrive_dest=success,
                    timeout=truncated,raw_route_completion=float(progress),route_completion=float(np.clip(progress,0.,1.)),control_dt=self.cfg.dt,
                    net_route_completion=float(progress-self.initial_route_completion),
                    speed_mps=float(np.linalg.norm(np.asarray(self.env.agent.velocity)[:2])),
                    event_protocol='collision_union_offroad_v1',native_reward=float(reward),
                    executed_action=action.tolist(),step=self.t)
        if self.formal_scene is not None:
            info.update(scenario_id=self.formal_scene['scenario_id'], formal_role=self.formal_scene.get('formal_role'),
                        event_protocol='collision_union_offroad_v1_formal_external')
        self.done=terminated or truncated; self.last_info=info; self.obs=self._encode(native)
        return self.obs.copy(),float(reward),terminated,truncated,info

    def fingerprint(self):
        def values(v):
            return [*map(float,np.asarray(v.position)[:2]),*map(float,np.asarray(v.velocity)[:2]),float(v.heading_theta)]
        return np.asarray([self.t,*values(self.env.agent),*sum((values(v) for v in self.objects),[]),*self.obs],dtype=np.float64)

    def frame(self):
        def values(v):
            return dict(position=np.asarray(v.position)[:2].astype(float).tolist(),heading=float(v.heading_theta),
                        velocity=np.asarray(v.velocity)[:2].astype(float).tolist(),length=float(v.LENGTH),width=float(v.WIDTH))
        return dict(time=self.t*self.cfg.dt,ego=values(self.env.agent),obstacles=[values(v) for v in self.objects],
                    progress=float(self.last_info.get('route_completion',0)),
                    collision=bool(self.last_info.get('collision',False)),offroad=bool(self.last_info.get('out_of_road',False)),
                    success=bool(self.last_info.get('arrive_dest',False)))

    def geometry(self):
        navigation=self.env.agent.navigation
        graph=self.env.current_map.road_network.graph
        route_lanes=[lane for start,end in zip(navigation.checkpoints[:-1],navigation.checkpoints[1:])
                     for lane in graph[start][end]]
        final=navigation.final_lane
        return dict(lanes=[dict(center=[np.asarray(l.position(s,0)).tolist() for s in np.linspace(0,l.length,80)],
                     width=float(l.width)) for l in route_lanes],
                    goal=np.asarray(final.position(final.length-5.,0)).tolist(),
                    route_nodes=list(navigation.checkpoints),
                    goal_source='native navigation.final_lane arrival threshold',
                    obstacles=copy.deepcopy(self.specs))

    def topdown(self):
        pts=np.asarray([p for lane in self.geometry()['lanes'] for p in lane['center']])
        return np.asarray(self.env.render(mode='topdown',window=False,screen_size=(1000,300),
                           camera_position=tuple(pts.mean(axis=0))))

    def close(self):
        self.env.close(); self.objects=[]; self.formal_scene=None; self.formal_manager=None


def replay_prefix(env,seed,family,actions,fingerprints):
    env.reset(family) if isinstance(family, dict) else env.reset(int(seed),family)
    if len(fingerprints)!=len(actions)+1: raise ValueError('Prefix trace length mismatch')
    maximum=0.
    def compare(expected):
        actual=env.fingerprint(); expected=np.asarray(expected)
        if actual.shape!=expected.shape: raise RuntimeError('Replay shape changed')
        error=float(np.max(np.abs(actual-expected)))
        if error>env.cfg.replay_atol:
            raise RuntimeError('Replay mismatch %.9g > %.9g; branch NOT used'%(error,env.cfg.replay_atol))
        return error
    maximum=max(maximum,compare(fingerprints[0]))
    for i,action in enumerate(actions):
        _,_,terminated,truncated,_=env.step(action)
        if terminated or truncated: raise RuntimeError('Parent prefix is terminal')
        maximum=max(maximum,compare(fingerprints[i+1]))
    return maximum
