"""Lock actual checkpoint sources and controller-specific four-family manifests."""
from pathlib import Path
import shutil, subprocess, importlib.metadata, sys
from .common import ROOT, FAMILIES, SEEDS, sha, read, write, digest
PROJECT=ROOT.parent/'our/RBflow'
CAMPAIGN=PROJECT/'runs/rbflow_corrected_1m_20261007_v1'

def run():
    if (ROOT/'configs/source_lock.json').exists(): raise FileExistsError('Already frozen; use a new protocol version')
    frozen=ROOT/'adapted/model_source'; frozen.mkdir(exist_ok=True)
    records=[]; contract=read(CAMPAIGN/'train/D/9109/checkpoints/01000000/contract.json')
    locked={}
    for package in ('toydrive','task_scenarios_v1'):
        for p in sorted((PROJECT/package).rglob('*')):
            if not p.is_file() or not (p.suffix=='.py' or p.name.endswith('.py.txt')): continue
            rel=str(p.relative_to(PROJECT)); actual=sha(p)
            if rel in contract['sources'] and actual!=contract['sources'][rel]: raise ValueError('Model source drift: '+rel)
            dst=frozen/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dst); locked[rel]=actual
    # Include scalar digest implementation without importing baseline training machinery.
    for seed in SEEDS:
        cp=CAMPAIGN/f'train/D/{seed}/checkpoints/01000000'
        c=read(cp/'contract.json'); progress=read(cp/'progress.json')
        if c['method']!='D' or c['seed']!=seed or progress['train_steps']!=1000000: raise ValueError('Wrong primary model')
        if c['environment']['observation_time_scale_steps']!=1000: raise ValueError('Wrong time normalization')
        records.append(dict(seed=seed,checkpoint=str(cp),state_sha256=sha(cp/'state.npz'),
            contract_sha256=sha(cp/'contract.json'),seal_sha256=sha(cp/'seal.json'),
            state_hash=c['state_hash'],train_steps=progress['train_steps'],algorithm=c['algorithm'],
            environment=c['environment'],observation=progress['observation_contract']))
    source_manifest=PROJECT/'scenarios/task_scenarios_v1/cohort_20261004_integration/manifest.json'
    original=read(source_manifest); scenes={}
    for role in ('DEV','TEST_ID','TEST_OOD'):
        rows=[s for s in original['scenes'][role] if s['family'] in FAMILIES]
        if any(a['actor_id']=='parked' for s in rows for a in s['actors']): raise ValueError('Static obstacle')
        scenes[role]=rows
    pid=dict(version='native-pid-v1',update_dt_s=.05,speed_unit='m/s',speed_error='actual-target',
        longitudinal_gains=[.35,0.,0.],heading_gains=[1.7,.01,3.5],lateral_gains=[.3,.002,.05],
        integral_reset=True,action_clip=[-1.,1.],lane_change_reference='smoothstep with 0.7s speed lookahead')
    manifests={}
    for track in ('source_aligned','native_pid'):
        controller=contract['sources']['task_scenarios_v1/environment.py'] if track=='source_aligned' else digest(pid)
        transformed={}
        for role,rows in scenes.items():
            transformed[role]=[dict(source_scene=s,source_scenario_id=s['scenario_id'],
                scenario_id=track+':'+s['scenario_id'],dynamic_sha256=digest(dict(physical=s['physical_sha256'],controller=controller)),
                controller_version=controller) for s in rows]
        manifests[track]=dict(track=track,scenes=transformed,controller_version=controller,pid=pid if track=='native_pid' else None,
            inference_only=True,source_manifest_sha256=sha(source_manifest),
            test_status='known benchmark four-family subset' if track=='source_aligned' else 'controller shift; not training-distribution ID')
        write(ROOT/f'configs/{track}_manifest.json',manifests[track])
    write(ROOT/'configs/model_registry.json',dict(models=records,primary_budget=1000000,hazard_event='collision OR offroad',
        historical_root=str(CAMPAIGN),training_updates=0,model_sources=locked))
    write(ROOT/'configs/scenario_contract.json',dict(families=FAMILIES,tracks=list(manifests),pid=pid,
        native_version='0.4.3',physics_dt_s=.01,decision_repeat=5,control_dt_s=.05,horizon=40,
        max_steps=1000,time_normalization_steps=1000,manifest_counts={t:{r:len(v) for r,v in m['scenes'].items()} for t,m in manifests.items()},
        allow_development_attempts=True,formal_changes_require_new_version=True))
    write(ROOT/'configs/evaluator_contract.json',dict(version='risk-representation-v1',sample_stride=10,
        horizons=[10,20,40],score_direction='higher is more dangerous',boundary_clearance_scale_m=1.,
        probability_methods=['hazard_union'],rac=dict(dt=.05,horizon=40,original_dt=.1,
            sigma_ax_reference=.6,sigma_ay_reference=.01,sigma_rule='sqrt(reference_dt/dt) iid acceleration scale',
            risk_level=.5,matrix='quadratic-form P; corrected derivative of original rotation-matrix formula'),
        pf=dict(desired_speed=20.,A_lane=2.,A_car=10.,sigma_factor=3.,scale_factor=100.,slope_scale=.2,
            alpha=.5,beta=.6,follow_time=3.,wedge_vertex=-.5,d_0=50.,u_max=100.),
        g4=dict(min_positive_episodes_pooled=5,min_negative_episodes_pooled=5,
            purpose='minimum identifiability; not statistical power guarantee'),bootstrap_replicates=400))
    upstream={}
    critical={'code_otp':['planner.py','configs.py','utils/simple_agent.py','utils/ellipse.py','plot_results.py','plot_sensitivity_analysis.py'],
        'commonroad-crime':['commonroad_crime/measure/potential/pf.py','commonroad_crime/data_structure/configuration.py','LICENSE'],
        'metadrive':['metadrive/component/vehicle/PID_controller.py','metadrive/policy/idm_policy.py','metadrive/component/vehicle/base_vehicle.py','metadrive/obs/state_obs.py','metadrive/version.py']}
    for name,files in critical.items():
        base=ROOT/'upstream'/name
        upstream[name]=dict(commit=subprocess.check_output(['git','-C',str(base),'rev-parse','HEAD'],text=True).strip(),
            url=subprocess.check_output(['git','-C',str(base),'remote','get-url','origin'],text=True).strip(),
            critical_files={p:sha(base/p) for p in files if (base/p).exists()},
            license_files=[str(p.relative_to(base)) for p in base.glob('LICENSE*')])
    site=Path('/home/carla/ZCY/envs/zcyjax/lib/python3.11/site-packages/metadrive')
    assets=ROOT/'assets/metadrive-0.4.3'
    shutil.copytree(site/'assets',assets,dirs_exist_ok=True)
    asset_files={str(p.relative_to(assets)):sha(p) for p in assets.rglob('*') if p.is_file()}
    write(ROOT/'configs/asset_registry.json',dict(version=(assets/'version.txt').read_text().strip(),origin=str(site/'assets'),
        files=asset_files,download_url='https://github.com/metadriverse/metadrive/releases/download/MetaDrive-0.4.3/assets.zip',
        retrieval='copied existing official versioned resources; all files SHA256 verified'))
    # Installed wheels may differ from tagged source. Both fingerprints remain visible.
    native={p:dict(installed=sha(site/p),tagged=sha(ROOT/'upstream/metadrive/metadrive'/p)) for p in [
        'component/vehicle/PID_controller.py','policy/idm_policy.py','component/vehicle/base_vehicle.py','obs/state_obs.py']}
    write(ROOT/'configs/source_lock.json',dict(frozen_model_sources=locked,upstream=upstream,native_sources=native,
        contracts={p.name:sha(p) for p in (ROOT/'configs').glob('*.json') if p.name!='source_lock.json'}))
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    (ROOT/'configs/runtime_requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in sorted(versions.items()))+'\n')
    print('Prepared', {t:{r:len(v) for r,v in m['scenes'].items()} for t,m in manifests.items()})
if __name__=='__main__': run()
