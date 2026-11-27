"""Full native vector + detected-object slots; no future-path or oracle inputs."""
import numpy as np

SLOT_FIELDS=('present','relative_forward_m/50','relative_left_m/50',
             'relative_forward_speed/20','relative_left_speed/20',
             'sin_relative_heading','cos_relative_heading','length_m/10','width_m/10')


def encode(native, ego, detected, slots, distance, elapsed_fraction, lidar_rays=0):
    raw=np.asarray(native,dtype=np.float32)
    if raw.ndim!=1 or not np.isfinite(raw).all():
        raise ValueError('Expected finite native vector, not RGB/dict observation')
    h=float(ego.heading_theta); cs,sn=np.cos(h),np.sin(h)
    basis=np.array([[cs,sn],[-sn,cs]])
    ep=np.asarray(ego.position,dtype=float)[:2]; ev=np.asarray(ego.velocity,dtype=float)[:2]
    candidates=[]
    for obj in detected:
        if obj is ego or not all(hasattr(obj,k) for k in ('position','velocity','heading_theta','LENGTH','WIDTH')):
            continue
        rel=np.asarray(obj.position,dtype=float)[:2]-ep
        d=float(np.linalg.norm(rel))
        if d>distance: continue
        p=basis@rel; v=basis@(np.asarray(obj.velocity,dtype=float)[:2]-ev)
        angle=float(obj.heading_theta)-h
        row=np.array([1.,p[0]/50.,p[1]/50.,v[0]/20.,v[1]/20.,np.sin(angle),np.cos(angle),obj.LENGTH/10.,obj.WIDTH/10.])
        candidates.append((d,float(p[0]),float(p[1]),row))
    candidates.sort(key=lambda item:item[:3])
    extra=np.zeros((slots,len(SLOT_FIELDS)),np.float32)
    for i,item in enumerate(candidates[:slots]): extra[i]=np.clip(item[-1],-1.,1.)
    normalized=raw.copy()
    if lidar_rays:
        if not 0<lidar_rays<len(raw):raise ValueError("Invalid native lidar suffix")
        normalized[:-lidar_rays]-=.5
        normalized[-lidar_rays:]=(normalized[-lidar_rays:]-1.)/np.sqrt(lidar_rays)
    result=np.concatenate((normalized,extra.ravel(),[np.clip(elapsed_fraction,0,1)])).astype(np.float32)
    if not np.isfinite(result).all(): raise FloatingPointError('Nonfinite observation')
    return result


def contract(native_dim,cfg):
    return dict(version='native-centered-lidar-rms-v2',
                native_normalization=dict(non_lidar_offset=.5,lidar_offset=1.,
                    lidar_scale=float(1/np.sqrt(cfg.lidar_rays)),lidar_suffix=cfg.lidar_rays),native_dim=int(native_dim),
                native_slice=[0,int(native_dim)],neighbor_slots=cfg.neighbor_slots,
                neighbor_fields=list(SLOT_FIELDS),neighbor_slice=[int(native_dim),int(native_dim)+9*cfg.neighbor_slots],
                time_index=int(native_dim)+9*cfg.neighbor_slots,total_dim=int(native_dim)+9*cfg.neighbor_slots+1,
                future_trajectory_access=False,detected_objects_only=True,
                observation_of_time_limit_is_not_safe_absorption=True)
