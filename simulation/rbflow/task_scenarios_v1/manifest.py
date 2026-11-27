"""Independent task scenes. Importing this module never starts JAX or MetaDrive.
TRAIN/DEV/TEST_ID share a joint parameter law; stress is reported separately.
Geometry checks are not dynamic feasibility or algorithm-performance guarantees.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import random

SCHEMA = 'toydrive-task-scenarios-v1'
FAMILIES = ('normal', 'follow_brake', 'cut_in', 'obstacle_boundary', 'yield_recover')
ROLES = ('TRAIN', 'DEV', 'TEST_ID', 'TEST_OOD')
DEFINITION = {
    'version': 1, 'map': 'S', 'native_map_seed': 0, 'lane_count': 2,
    'lane_width_m': [3.5, 4.0], 'first_block_length_m': 160.0,
    'ego_spawn_longitude_m': 8.0, 'control_dt_s': .05,
    'episode_max_steps': 1000, 'observation_time_scale_steps': 1000,
    'ego_speed_mps': [6., 12.], 'severity': 'Uniform[0,1]',
    'hard_stratum': 'severity >= 0.75, independent of policy outcome',
    'bumper_gap_m': '4+ego_speed*(2.8-1.2*severity)+Uniform[0,2]',
    'lead_speed_mps': 'max(3,ego_speed-Uniform[0.5,2])',
    'event_onset_s': [.8, 2.], 'brake_ramp_s': [1., 1.6],
    'brake_deceleration_mps2': '1.5+2*severity',
    'cut_in_duration_s': [1.2, 2.], 'yield_low_speed_mps': [.5, 1.5],
    'yield_hold_s': [1., 2.], 'recovery_acceleration_mps2': 1.5,
    'obstacle_bumper_gap_m': '8+ego_speed*(3.6-severity)',
    'adjacent_lead_offset_m': [22., 28.],
    'ood': {'ego_speed': 'multiply only ego speed by 1.5',
            'gap': 'halve nearest gap; translate all NPC gaps by the same amount'},
    'selection': 'no model, outcome or success based rejection',
    'feasibility': 'initial geometry only; dynamic recoverability unverified',
}
DEFAULT_COUNTS = {'TRAIN': 200, 'DEV': 20, 'TEST_ID': 40}  # per family


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path):
    def reject(token):
        raise ValueError('Nonfinite JSON token: '+token)
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=reject)


def write_new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                indent=2, allow_nan=False)+'\n')


def speed_profile(initial, onset, ramp, low, hold, recovered):
    return [[0., initial], [onset, initial], [onset+ramp, low],
            [onset+ramp+hold, low],
            [onset+ramp+hold+max(.5, (recovered-low)/1.5), recovered]]


def physical_payload(scene):
    return {k:scene[k] for k in ('family', 'map', 'native_map_seed', 'lane_count',
        'lane_width_m', 'road_length_m', 'ego_spawn_longitude_m', 'ego_lane',
        'ego_speed_mps', 'actors')}


def _base_scene(seed, role, family, index):
    key = f'{SCHEMA}:{seed}:{role}:{family}:{index}'
    h = hashlib.sha256(key.encode()).hexdigest()
    rng = random.Random(int(h, 16))
    severity = rng.random(); ve = rng.uniform(6., 12.)
    gap = 4.+ve*(2.8-1.2*severity)+rng.uniform(0., 2.)
    lead = max(3., ve-rng.uniform(.5, 2.))
    onset = rng.uniform(.8, 2.); ramp = rng.uniform(1., 1.6)
    hold = rng.uniform(1., 2.); low = max(1.5, lead-(1.5+2*severity)*ramp)
    lane = rng.randrange(2); actors = []
    actor = dict(actor_id='lead', lane=lane, bumper_gap_m=gap,
        lateral_offset_m=0., initial_speed_mps=lead,
        speed_profile=[[0., lead]], lane_change=None)
    if family == 'follow_brake':
        actor['speed_profile'] = speed_profile(lead, onset, ramp, low, hold, lead)
        actors.append(actor)
    elif family == 'cut_in':
        actor.update(lane=1-lane, lane_change=dict(start_s=onset,
            duration_s=rng.uniform(1.2, 2.), to_lane=lane))
        actors.append(actor)
    elif family == 'obstacle_boundary':
        gap = 8.+ve*(3.6-severity)
        actors.append(dict(actor_id='parked', lane=lane, bumper_gap_m=gap,
            lateral_offset_m=0., initial_speed_mps=0., speed_profile=[[0.,0.]],
            lane_change=None))
        actor.update(actor_id='adjacent_lead', lane=1-lane,
                     bumper_gap_m=gap+rng.uniform(22., 28.))
        actors.append(actor)
    elif family == 'yield_recover':
        low = rng.uniform(.5, 1.5); ramp = max(1.5, (lead-low)/(1.5+severity))
        actor['speed_profile'] = speed_profile(lead, onset, ramp, low, hold, lead)
        actors.append(actor)
    elif family != 'normal':
        raise ValueError('Unknown family')
    row = dict(schema=SCHEMA, scenario_id=key, parent_scenario_id=key,
        scene_seed=int(h[:8],16)%2_000_000_000, role=role, family=family,
        severity=severity, difficulty='hard' if severity>=.75 else 'nominal',
        map='S', native_map_seed=0, lane_count=2, lane_width_m=rng.uniform(3.5,4.),
        road_length_m=160., ego_spawn_longitude_m=8., ego_lane=lane,
        ego_speed_mps=ve, actors=actors, perturbation=None,
        distribution='task', feasibility_status='geometry_only_not_certified')
    row['physical_sha256'] = digest(physical_payload(row))
    return row


def _ood_scene(seed, family, index, factor):
    row = _base_scene(seed, 'TEST_OOD', family, 2*index+int(factor=='gap'))
    reference = copy.deepcopy(physical_payload(row))
    if factor == 'ego_speed':
        row['ego_speed_mps'] *= 1.5
    elif factor == 'gap':
        shift = min(a['bumper_gap_m'] for a in row['actors'])*.5
        for actor in row['actors']:
            actor['bumper_gap_m'] -= shift
    else:
        raise ValueError('Unknown stress factor')
    row.update(distribution='single_factor_stress', perturbation=dict(
        factor=factor, reference=reference, reference_sha256=digest(reference)))
    row['physical_sha256'] = digest(physical_payload(row))
    return row


def generate_manifest(suite_seed=20261004, counts=None, ood_per_cell=5):
    if type(suite_seed) is not int or not 0<=suite_seed<2**31:
        raise ValueError('Invalid suite seed')
    counts = dict(DEFAULT_COUNTS if counts is None else counts)
    if set(counts)!=set(DEFAULT_COUNTS) or any(type(n) is not int or n<1 for n in counts.values()):
        raise ValueError('Positive counts per family required for TRAIN/DEV/TEST_ID')
    if type(ood_per_cell) is not int or ood_per_cell<0:
        raise ValueError('Nonnegative OOD cell size required')
    rows = {role:[_base_scene(suite_seed,role,f,i) for i in range(n) for f in FAMILIES]
            for role,n in counts.items()}
    rows['TEST_OOD'] = [_ood_scene(suite_seed,f,i,factor)
        for i in range(ood_per_cell) for f in FAMILIES[1:]
        for factor in ('ego_speed','gap')]
    result = dict(schema=SCHEMA, suite_seed=suite_seed, definition=copy.deepcopy(DEFINITION),
        definition_sha256=digest(DEFINITION), counts_per_family=counts,
        ood_per_cell=ood_per_cell, scenes=rows, status='GENERATED_NOT_SIMULATED',
        environment_steps=0, algorithm_performance_checked=False,
        pairing='same scene IDs for methods; learner seed is not scene seed',
        splitting='independent role streams; no shared parent across splits')
    result['manifest_sha256'] = digest(result)
    validate_manifest(result)
    return result


def validate_scene(row):
    if row.get('schema')!=SCHEMA or row.get('role') not in ROLES or row.get('family') not in FAMILIES:
        raise ValueError('Wrong scene version/family/role')
    if (row['map'],row['native_map_seed'],row['lane_count'])!=('S',0,2):
        raise ValueError('Unsupported geometry in task v1')
    if not 3.5<=row['lane_width_m']<=4. or row['road_length_m']!=160.:
        raise ValueError('Geometry outside registered scope')
    if row['ego_lane'] not in (0,1) or not 0<row['ego_speed_mps']<=18.:
        raise ValueError('Invalid initial ego state')
    for actor in row['actors']:
        profile = actor['speed_profile']
        if actor['lane'] not in (0,1) or actor['bumper_gap_m']<=0:
            raise ValueError('Invalid NPC placement')
        if not profile or profile[0]!=[0.,actor['initial_speed_mps']]:
            raise ValueError('Profile must begin at reset speed')
        if any(t<0 or v<0 or not math.isfinite(t+v) for t,v in profile):
            raise ValueError('Invalid speed schedule')
        if any(a[0]>=b[0] for a,b in zip(profile,profile[1:])):
            raise ValueError('Schedule times not strictly increasing')
        lc = actor['lane_change']
        if lc and (lc['to_lane'] not in (0,1) or lc['start_s']<0 or lc['duration_s']<=0):
            raise ValueError('Invalid lane-change schedule')
    if row['physical_sha256']!=digest(physical_payload(row)):
        raise ValueError('Physical scene digest mismatch')
    if (row['role']=='TEST_OOD') != (row['perturbation'] is not None):
        raise ValueError('Stress provenance mismatch')
    canonical(row)


def validate_manifest(value):
    if value.get('schema')!=SCHEMA or value.get('definition')!=DEFINITION:
        raise ValueError('Unknown task law; change version rather than mutate old law')
    if value.get('definition_sha256')!=digest(DEFINITION):
        raise ValueError('Definition hash mismatch')
    if value.get('manifest_sha256')!=digest({k:v for k,v in value.items() if k!='manifest_sha256'}):
        raise ValueError('Manifest hash mismatch')
    if set(value['scenes'])!=set(ROLES):
        raise ValueError('Four separate scene roles required')
    seen = [set(),set(),set()]
    for role,rows in value['scenes'].items():
        expected = 8*value['ood_per_cell'] if role=='TEST_OOD' else 5*value['counts_per_family'][role]
        if len(rows)!=expected: raise ValueError('Wrong scene count: '+role)
        for row in rows:
            validate_scene(row)
            if row['role']!=role: raise ValueError('Scene role mismatch')
            for registry,key in zip(seen,(row['parent_scenario_id'],row['scene_seed'],row['physical_sha256'])):
                if key in registry: raise ValueError('Duplicate parent/seed/physical scene; no silent resampling')
                registry.add(key)


def load_manifest(path):
    value=read_json(path); validate_manifest(value); return value


def rows_for_role(value,role):
    validate_manifest(value)
    if role not in ROLES: raise ValueError('Choose one role; ID/OOD pooling is forbidden')
    return copy.deepcopy(value['scenes'][role])


class TrainingSceneStream:
    """Deterministic TRAIN-only batches for an explicitly opted-in new trainer."""
    def __init__(self,manifest):
        self.rows=rows_for_role(manifest,'TRAIN')
        self.manifest_sha256=manifest['manifest_sha256']

    def take(self,offset,count):
        if type(offset) is not int or type(count) is not int or min(offset,count)<0:
            raise ValueError('Nonnegative integer cursor and count required')
        return [copy.deepcopy(self.rows[(offset+i)%len(self.rows)]) for i in range(count)]
