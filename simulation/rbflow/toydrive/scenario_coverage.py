"""Explicit physical scenario records for a future coverage experiment.

This module registers simulator inputs, not synthetic replay transitions. It
does not start an environment or expose future cut-in times to a policy.
Legacy RoadEnv and existing checkpoint contracts are deliberately separate.
"""
from dataclasses import asdict, dataclass
import math

from .config import identity


def _number(name, value, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')


def _lane(value):
    if type(value) is not int or value not in (0, 1):
        raise ValueError('Two-lane scenario requires lane 0 or 1')


@dataclass(frozen=True)
class CutIn:
    start_time_s: float
    duration_s: float
    target_lane: int

    def __post_init__(self):
        _number('cut-in start time', self.start_time_s)
        _number('cut-in duration', self.duration_s, positive=True)
        _lane(self.target_lane)


@dataclass(frozen=True)
class Obstacle:
    kind: str
    lane: int
    forward_gap_m: float
    initial_speed_mps: float
    target_speed_mps: float
    cut_in: CutIn | None = None

    def __post_init__(self):
        if self.kind not in ('parked', 'lead'):
            raise ValueError('Unknown obstacle kind')
        _lane(self.lane)
        _number('forward gap', self.forward_gap_m, positive=True)
        _number('initial obstacle speed', self.initial_speed_mps)
        _number('target obstacle speed', self.target_speed_mps)
        if self.kind == 'parked' and (self.initial_speed_mps or self.target_speed_mps or self.cut_in):
            raise ValueError('Parked obstacle cannot move or cut in')
        if self.cut_in is not None:
            if not isinstance(self.cut_in, CutIn) or self.cut_in.target_lane == self.lane:
                raise ValueError('Cut-in must move to the other lane')


@dataclass(frozen=True)
class PhysicalScenario:
    seed: int
    family: str
    ego_initial_speed_mps: float
    obstacles: tuple[Obstacle, ...]
    road: str = 'straight_two_lane_v1'

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 10000000:
            raise ValueError('Invalid scene seed')
        if self.road != 'straight_two_lane_v1':
            raise ValueError('New road geometry requires its own implementation and registration')
        _number('initial ego speed', self.ego_initial_speed_mps)
        object.__setattr__(self, 'obstacles', tuple(self.obstacles))
        if not all(isinstance(o, Obstacle) for o in self.obstacles):
            raise ValueError('Expected explicit obstacle records')
        expected = {'clear': (), 'static': ('parked',), 'dynamic': ('lead',),
                    'mixed': ('parked', 'lead')}
        if self.family not in expected or tuple(o.kind for o in self.obstacles) != expected[self.family]:
            raise ValueError('Obstacle records do not match the scene family')

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        obstacles = []
        for item in value['obstacles']:
            item = dict(item)
            if item.get('cut_in') is not None:
                item['cut_in'] = CutIn(**item['cut_in'])
            obstacles.append(Obstacle(**item))
        value['obstacles'] = tuple(obstacles)
        return cls(**value)

    @property
    def scenario_identity(self):
        # A seed alone does not identify a parameterized scene.
        return identity(dict(schema='toydrive-physical-scenario-v1', **asdict(self)))


def prepare_manifest(rows, *, previously_used_seeds):
    """Validate explicit split choices; never resample or invent ranges.

    Rows contain a physical scenario plus role, stratum, parameter_cell and
    previously_inspected. Parameter cells describe predeclared combinations;
    assigning a cell to both TRAIN and unseen-combination evaluation is an
    error. This check cannot prove that a hand-labelled cell is truly novel.
    """
    reserved = set(previously_used_seeds)
    if any(type(s) is not int or not 0 <= s < 10000000 for s in reserved):
        raise ValueError('Invalid previously used scene keys')
    rows = list(rows)
    if not rows:
        raise ValueError('An explicit nonempty scene list is required')
    seen = set()
    result = []
    cells = {}
    for row in rows:
        if set(row) != {'scenario', 'role', 'stratum', 'parameter_cell', 'previously_inspected'}:
            raise ValueError('Unknown or missing manifest fields')
        scene = PhysicalScenario.from_dict(row['scenario'])
        role, stratum = row['role'], row['stratum']
        if role not in ('train', 'development', 'final', 'stress'):
            raise ValueError('Unknown data role')
        if stratum not in ('in_range', 'unseen_combination', 'outside_range'):
            raise ValueError('Unknown coverage stratum')
        cell = row['parameter_cell']
        if not isinstance(cell, str) or not cell.strip() or type(row['previously_inspected']) is not bool:
            raise ValueError('Explicit parameter cell and inspection flag required')
        if scene.seed in seen or scene.seed in reserved:
            raise ValueError('Duplicate or previously used scene key; no automatic replacement')
        if role == 'train' and stratum != 'in_range':
            raise ValueError('Held-out or pressure conditions cannot be labelled TRAIN')
        if role == 'final' and row['previously_inspected']:
            raise ValueError('Inspected scenes belong to development, not unseen final evaluation')
        cells.setdefault(cell, []).append((role, stratum))
        seen.add(scene.seed)
        result.append(dict(row, scenario=asdict(scene), scenario_identity=scene.scenario_identity))
    for assignments in cells.values():
        if any(role == 'train' for role, _ in assignments) and any(
                stratum == 'unseen_combination' for _, stratum in assignments):
            raise ValueError('Unseen parameter cell also appears in TRAIN')
    payload = dict(schema='toydrive-scenario-coverage-draft-v1', status='DRAFT_NOT_EXECUTABLE',
                   scenes=result, existing_scene_keys_excluded=len(reserved),
                   simulator_transitions_generated=0, algorithm_updates=0,
                   future_script_parameters_are_simulator_inputs_only=True)
    return dict(payload, manifest_identity=identity(payload))
