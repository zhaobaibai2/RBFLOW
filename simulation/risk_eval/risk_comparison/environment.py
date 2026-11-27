"""Source-aligned physical traffic or versioned native PID target tracking."""
import math, types
import numpy as np
from .common import FAMILIES, ROOT, read, bind_source
bind_source()
from task_scenarios_v1.environment import TaskRoadEnv, TaskEnvConfig, speed_mps, schedule_speed, change_fraction

class RiskEnv(TaskRoadEnv):
    def __init__(self,settings,track='source_aligned'):
        if track not in ('source_aligned','native_pid'):raise ValueError('Unknown controller')
        settings=dict(settings); settings['families']=FAMILIES
        super().__init__(TaskEnvConfig(**settings)); self.track=track
    def reset(self,scene):
        if scene['family'] not in FAMILIES or any(a['actor_id']=='parked' for a in scene['actors']):raise ValueError('Excluded scenario')
        x,info=super().reset(scene)
        if self.track=='native_pid':
            from metadrive.component.vehicle.PID_controller import PIDController
            c=read(ROOT/'configs/scenario_contract.json')['pid']
            self.pids={r['spec']['actor_id']:{name:PIDController(*c[name+'_gains']) for name in ('heading','lateral','longitudinal')} for r in self.traffic}
            for controllers in self.pids.values():
                for pid in controllers.values():pid.reset()
            manager=self.env.engine.task_scenarios_v1; owner=self
            def before_step(manager,*args,**kwargs):
                now=owner.t*owner.cfg.dt
                for row in owner.traffic:
                    v=row['vehicle'];spec=row['spec'];pids=owner.pids[spec['actor_id']]
                    lane=owner.lanes[spec['lane']];s,lat=lane.local_coordinates(v.position)
                    fraction=change_fraction(spec['lane_change'],now)
                    lookahead=max(5.,speed_mps(v)*.7)
                    target=np.asarray(lane.position(s+lookahead,0.))
                    path_point=np.asarray(lane.position(s,0.))
                    if spec['lane_change']:
                        other=owner.lanes[spec['lane_change']['to_lane']]
                        target=(1-fraction)*target+fraction*np.asarray(other.position(s+lookahead,0.))
                        path_point=(1-fraction)*path_point+fraction*np.asarray(other.position(s,0.))
                    delta=target-np.asarray(v.position)
                    target_heading=math.atan2(delta[1],delta[0]); heading_error=(v.heading_theta-target_heading+math.pi)%(2*math.pi)-math.pi
                    # MetaDrive lane coordinates are right-positive; project to left-positive here.
                    left=np.array([-math.sin(target_heading),math.cos(target_heading)])
                    lateral_error=float(left@(np.asarray(v.position)-path_point))
                    desired=schedule_speed(spec['speed_profile'],now)
                    steer=pids['heading'].get_result(heading_error)+pids['lateral'].get_result(lateral_error)
                    throttle=pids['longitudinal'].get_result(speed_mps(v)-desired)
                    command=np.clip([steer,throttle],-1.,1.).tolist()
                    row.update(desired_speed_mps=desired,fraction=fraction,command=command)
                    v.before_step(command)
                return {}
            manager.before_step=types.MethodType(before_step,manager)
        return x,info
    def observed_frame(self):
        """Pure current physical snapshot, limited to exactly the four encoder slots."""
        frame=self.frame(); detected=getattr(self.observer,'detected_objects',[]) or []
        ego=self.env.agent;h=float(ego.heading_theta);basis=np.array([[math.cos(h),math.sin(h)],[-math.sin(h),math.cos(h)]])
        candidates=[]
        for obj in detected:
            if obj is ego or not all(hasattr(obj,k) for k in ('position','velocity','heading_theta','LENGTH','WIDTH')):continue
            p=basis@(np.asarray(obj.position)[:2]-np.asarray(ego.position)[:2]);d=float(np.linalg.norm(p))
            if d<=self.cfg.lidar_distance:candidates.append((d,float(p[0]),float(p[1]),obj))
        candidates.sort(key=lambda v:v[:3]); visible={id(v[3]) for v in candidates[:self.cfg.neighbor_slots]}
        frame['obstacles']=[{k:v for k,v in b.items() if k not in ('desired_speed_mps','npc_command','lane_change_fraction')} for r,b in zip(self.traffic,frame['obstacles']) if id(r['vehicle']) in visible]
        return frame
