"""Measured NPC behavior and deterministic replay checks; no learner updates."""
from pathlib import Path
import traceback
import numpy as np
from .environment import TaskEnvConfig, TaskRoadEnv, replay_prefix
from .manifest import load_manifest, rows_for_role
from .rollout import rollout
from toydrive.storage import write_json, save_npz, jsonl_gz, seal


def validate(manifest_path, out, per_family=2):
    manifest = load_manifest(manifest_path)
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    scenes = rows_for_role(manifest, 'DEV')[:5 * per_family]
    env = TaskRoadEnv(TaskEnvConfig()); records = []
    write_json(out/'registration.json', dict(manifest_sha256=manifest['manifest_sha256'],
        scenes=scenes, ego_behavior='diagnostic full brake; never used for training',
        scope='NPC tracking, reset geometry and replay; no dynamic feasibility certificate'))
    try:
        for i, scene in enumerate(scenes):
            env.phase = 'native_validation'
            duration = max([5.] + [a['speed_profile'][-1][0]+2 for a in scene['actors']]
                           + [a['lane_change']['start_s']+a['lane_change']['duration_s']+3
                              for a in scene['actors'] if a['lane_change']])
            trace = rollout(env, scene, lambda x,t: np.array([0.,-1.], np.float32),
                            step_cap=min(900, int(np.ceil(duration/env.cfg.dt))))
            ep = out/f'episode_{i:03d}'; ep.mkdir()
            save_npz(ep/'trajectory.npz', **trace['data'])
            with jsonl_gz(ep/'frames.jsonl.gz') as emit:
                for frame in trace['frames']: emit(frame)
            checks = []
            for j, actor in enumerate(scene['actors']):
                frames = [f['obstacles'][j] for f in trace['frames'][1:]]
                speeds = np.array([np.linalg.norm(f['velocity']) for f in frames])
                target = np.array([f['desired_speed_mps'] for f in frames])
                row = dict(actor_id=actor['actor_id'], speed_rmse_mps=float(np.sqrt(np.mean((speeds-target)**2))),
                    final_speed_error_mps=float(abs(speeds[-1]-target[-1])))
                if len(actor['speed_profile']) > 1:
                    onset = actor['speed_profile'][1][0]
                    times = np.array([f['time'] for f in trace['frames'][1:]])
                    before = float(speeds[times <= onset].mean())
                    minimum = float(speeds.min())
                    after = float(speeds[-min(20,len(speeds)):].mean())
                    row.update(speed_before_mps=before,minimum_speed_mps=minimum,recovered_speed_mps=after,
                        deceleration_observed=before-minimum>.5,reacceleration_observed=after-minimum>.5)
                    assert row['deceleration_observed'] and row['reacceleration_observed'], row
                if actor['initial_speed_mps'] == 0:
                    row['maximum_parked_speed_mps'] = float(speeds.max())
                    assert speeds.max() < .1, row
                if actor['lane_change']:
                    lane = env.lanes[actor['lane_change']['to_lane']]
                    lateral = np.array([lane.local_coordinates(f['position'])[1] for f in frames])
                    delta = np.diff(np.array([f['position'] for f in frames]),axis=0)
                    row.update(final_target_lane_error_m=float(abs(lateral[-1])),
                        maximum_position_step_m=float(np.linalg.norm(delta,axis=1).max()))
                    assert abs(lateral[-1]) < .75, row
                    assert row['maximum_position_step_m'] < 1.5, row
                assert row['final_speed_error_mps'] < 2., row
                checks.append(row)
            # Replay after observing the dynamics, with a fresh native engine.
            env.phase = 'prefix_original'; env.reset(scene)
            actions = []; fingerprints = [env.fingerprint()]
            for _ in range(20):
                a = np.array([0.,-.2],np.float32); env.step(a)
                actions.append(a); fingerprints.append(env.fingerprint())
            env.phase = 'prefix_replay'
            error = replay_prefix(env, scene, actions, fingerprints)
            row = dict(scenario_id=scene['scenario_id'],family=scene['family'],steps=len(trace['infos']),
                checks=checks,replay_max_abs_error=error,initial_geometry=trace['geometry']['initial_geometry'])
            write_json(ep/'checks.json',row); seal(ep); records.append(row)
            write_json(out/'progress.json',dict(completed=len(records),rows=records))
        result = dict(status='NATIVE_BEHAVIOR_AND_REPLAY_PASS',episodes=len(records),rows=records,
            actual_control_steps=env.total_steps,attempts_by_phase=env.attempts,
            learner_updates=0,dynamic_feasibility_certified=False)
        write_json(out/'result.json',result); seal(out)
        return result
    except BaseException:
        write_json(out/'failure.json',dict(error=traceback.format_exc(),completed=len(records),
            actual_control_steps=env.total_steps,attempts_by_phase=env.attempts))
        raise
    finally:
        env.close()


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True)
    p.add_argument('--out',required=True); p.add_argument('--per-family',type=int,default=2)
    args=p.parse_args(); validate(args.manifest,args.out,args.per_family)
