"""Three CUDA lanes / six CPU environments per lane; no automatic retries."""
from pathlib import Path
import os
import signal
import subprocess
import time
import traceback
from .io import ROOT,resolve,new_output,read_requirements,ledger,sources
from .protocol import load_registration
from toydrive.storage import read,write_json,verify,seal,sha


def telemetry():
    record={'monotonic':time.monotonic()}
    for label,query in (('gpu','--query-gpu=memory.used,memory.free,utilization.gpu'),
                        ('compute','--query-compute-apps=pid,used_gpu_memory')):
        result=subprocess.run(['nvidia-smi',query,'--format=csv,noheader,nounits'],capture_output=True,text=True)
        record[label]=result.stdout.strip() if result.returncode==0 else result.stderr.strip()
        record[label+'_returncode']=result.returncode
    return record


def stop(active):
    for proc,stream,job in active:
        if proc.poll() is None:
            path=Path(job['path'])
            if path.exists():(path/'STOP').touch()
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    for proc,stream,_ in active:
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            proc.wait(timeout=10)
        stream.close()


def wait(active,out,cap):
    last=0.;path=out/'telemetry.json';samples=read(path) if path.exists() else []
    while any(proc.poll() is None for proc,_,_ in active):
        if any(proc.poll() not in (None,0) for proc,_,_ in active):raise RuntimeError('One lane failed; no retry')
        if (out/'STOP').exists():raise InterruptedError('Operator STOP')
        free=os.statvfs(out)
        if free.f_bavail*free.f_frsize<10*2**30:raise RuntimeError('Free disk below 10 GiB')
        if time.monotonic()-last>3:
            ledger(out,cap);samples.append(telemetry());write_json(path,samples);last=time.monotonic()
        time.sleep(.25)
    if any(proc.returncode!=0 for proc,_,_ in active):raise RuntimeError('Baseline worker exited unsuccessfully')
    for _,stream,_ in active:stream.close()


def check_clean_resume(path,plan):
    """No replaying already spent post-checkpoint interaction under a fresh cap."""
    from toydrive.online_safety import read_journal
    verify(path);c=read(path/'contract.json');progress=read(path/'progress.json')
    if c['plan']!=plan:raise ValueError('Resume plan differs')
    roots=[Path(p) for p in progress['prior_attempt_roots']]+[Path(progress['attempt_root'])]
    files={p.resolve() for root in roots for p in root.rglob('*.journal.json')}
    records=[read_journal(p,int(read(p)['cap'])) for p in files]
    prefix=progress['train_steps']+sum(r['steps'] for m in progress['monitors'] for r in m['rows'])
    if not all(r['exact'] for r in records) or sum(r['upper'] for r in records)!=prefix:
        raise ValueError('Post-checkpoint/uncertain interaction exists. Fixed-budget clean-boundary resume refused; retain records and explicitly re-register recovery budget instead.')
    return c,progress,roots


def launch(registration,out,execute,stage='train',campaign=None,role='TEST_ID',resume_checkpoint=None):
    read_requirements();reg,manifest=load_registration(registration);plan=reg['plan']
    profile=reg['resource_profile'];tasks=[];prior_roots=[]
    if (profile['gpu_workers']!=3 or profile['environment_workers_per_gpu_worker']!=6
            or profile['gpu_fraction_per_worker']!=.244 or not profile.get('gpu_preallocate',True)
            or len(profile['cpu_affinities'])!=3 or any(len(p)!=8 for p in profile['cpu_affinities'])):
        raise ValueError('Expected registered 3 CUDA / 6 CPU envs / 8 CPUs / .244 allocation')
    if stage=='evaluate':
        if campaign is None or role not in ('DEV','TEST_ID','TEST_OOD'):raise ValueError('Evaluation needs completed campaign and one role')
        parent=resolve(campaign);verify(parent);matrix=read(parent/'result.json')
        if matrix['status']!='RISK_BASELINE_CAMPAIGN_COMPLETE' or matrix['registration_hash']!=reg['registration_hash']:
            raise ValueError('Incomplete or incompatible training campaign')
        lookup={(v['method'],v['seed']):v['checkpoint'] for v in matrix['jobs']}
        for method in plan['methods']:
            for lane,seed in enumerate(plan['seeds']):
                tasks.append(dict(method=method,seed=seed,lane=lane,checkpoint=lookup[(method,seed)]))
        cap=len(tasks)*len(manifest['scenes'][role])*1000
    else:
        cap=reg['campaign_control_cap']
        if resume_checkpoint:
            path=resolve(resume_checkpoint);c,progress,prior_roots=check_clean_resume(path,plan)
            seed=c['provenance']['seed'];method=c['algorithm']['method']
            if seed not in plan['seeds'] or method not in plan['methods']:raise ValueError('Unregistered recovery model')
            tasks=[dict(method=method,seed=seed,lane=plan['seeds'].index(seed),resume=str(path))]
            cap=reg['per_job']['control_attempt_cap']
        else:tasks=[dict(method=m,seed=s,lane=i) for m in plan['methods'] for i,s in enumerate(plan['seeds'])]
    if not execute:
        print({'stage':stage,'track':plan['mode'],'tasks':tasks,'control_upper_bound':cap,
               'will_run':False,'reason':'--execute is required','source_tests_run':False})
        return
    masks=profile['cpu_affinities'];allcpus={c for p in masks for c in p}
    if len(allcpus)!=24 or not allcpus<=set(os.sched_getaffinity(0)):
        raise ValueError('Registered CPU affinities unavailable')
    if not Path(profile['python']).is_file():raise FileNotFoundError(profile['python'])
    out=new_output(out);active=[];jobs=[];registration=resolve(registration)
    write_json(out/'registration.json',dict(registration_hash=reg['registration_hash'],sources=sources(),
        plan=plan,stage=stage,role=None if stage=='train' else role,control_upper_bound=cap,
        resource_profile=profile,run_requirements_sha256=sha(ROOT/'RUN_REQUIREMENTS.md'),
        explicit_operator_execution=True,automatic_retry=False,resume_checkpoint=resume_checkpoint))
    baseenv=dict(os.environ,JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='true',
        XLA_PYTHON_CLIENT_MEM_FRACTION='.244',TOYDRIVE_ENV_WORKERS='6',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',SDL_VIDEODRIVER='dummy')
    try:
        for batch_start in range(0,len(tasks),3):
            load_registration(registration);active=[]
            for task in tasks[batch_start:batch_start+3]:
                method,seed,lane=task['method'],task['seed'],task['lane']
                job=out/method/str(seed);job.parent.mkdir(exist_ok=True,parents=True)
                command=['taskset','-c',','.join(map(str,masks[lane])),profile['python'],'-u',
                    '-m','risk_baselines_v1.runner',stage,'--registration',str(registration),'--out',str(job)]
                if stage=='train':
                    command+=['--method',method,'--seed',str(seed)]
                    if task.get('resume'):command+=['--resume',task['resume']]
                else:command+=['--checkpoint',task['checkpoint'],'--role',role]
                stream=(out/f'{method}_{seed}.log').open('x')
                try:
                    proc=subprocess.Popen(command,cwd=ROOT,env=baseenv,stdout=stream,
                        stderr=subprocess.STDOUT,start_new_session=True)
                except BaseException:stream.close();raise
                row=dict(task,path=str(job),pid=proc.pid,command=command)
                active.append((proc,stream,row))
            write_json(out/'launch.json',dict(completed_jobs=jobs,active=[j for _,_,j in active]))
            wait(active,out,cap)
            for _,_,task in active:
                job=Path(task['path']);verify(job);result=read(job/'result.json')
                expected='BASELINE_TRAINING_COMPLETE' if stage=='train' else 'BASELINE_EVALUATION_COMPLETE'
                if result['status']!=expected:raise ValueError('Unexpected completion status')
                jobs.append(dict(method=task['method'],seed=task['seed'],path=str(job),
                    checkpoint=result.get('final_checkpoint'),result_sha256=sha(job/'result.json')))
            active=[]
        account=ledger(out,cap,prior_roots)
        write_json(out/'result.json',dict(status='RISK_BASELINE_CAMPAIGN_COMPLETE' if stage=='train' else 'RISK_BASELINE_EVALUATION_COMPLETE',
            stage=stage,role=None if stage=='train' else role,jobs=jobs,registration_hash=reg['registration_hash'],
            partial_matrix=bool(resume_checkpoint),interaction=account,
            sources_unchanged=sources()==reg['sources'],method_advantage_certified=False))
        seal(out)
    except BaseException:
        stop(active)
        write_json(out/'failure.json',dict(error=traceback.format_exc(),completed_jobs=jobs,automatic_retry=False))
        ledger(out,cap,prior_roots);raise
