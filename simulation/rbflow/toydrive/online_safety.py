"""Fail-fast probes and process-interruption accounting; no simulator imports.

These records count RoadEnv._count attempts, not measured actuator motion.
A hard kill between the write-ahead record and acknowledgement leaves one
explicitly uncertain control step per active process. Never call it zero.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')) + '\n'
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(raw)
            stream.flush()
        # Atomic against process termination. This is not a power-loss backup.
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def probability_probe(probability, event):
    import numpy as np
    p = np.asarray(probability, dtype=np.float64)
    labels = np.asarray(event)
    if p.ndim != 1 or p.shape != labels.shape or not p.size:
        raise ValueError('Probe needs nonempty, identical one-dimensional arrays')
    if (not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or not np.isin(labels, [0, 1]).all()):
        raise ValueError('Probe requires finite probabilities and binary labels')
    y = labels.astype(bool)
    # Cast BEFORE clipping: float32(1 - 1e-8) is exactly 1.
    safe = np.clip(p, 1e-8, 1. - 1e-8)
    nll = np.where(y, -np.log(safe), -np.log1p(-safe))
    return dict(rows=len(p), positives=int(y.sum()), negatives=int((~y).sum()),
                brier=float(np.mean((p - y.astype(np.float64))**2)),
                nll=float(nll.mean()), nll_clip=1e-8,
                always_zero_brier=float(y.mean()))


def evaluator_probe(state, replay, cfg, *, predict=None):
    import numpy as np
    if replay is None or not len(replay['x']):
        raise ValueError('Evaluator preflight needs nonempty restored TRAIN replay')
    if predict is None:
        from . import kernels as K
        def predict(x, action):
            _, mean, _ = K.a.risk_components(state['risk'], state['prior'], x, action,
                                             cfg, state['risk_calibration'])
            return np.asarray(mean)[..., 0]
    n = len(replay['x'])
    selected = np.linspace(0, n - 1, min(512, n), dtype=int)
    parts = [np.asarray(predict(replay['x'][ids], replay['action'][ids]))
             for ids in (selected[i:i+128] for i in range(0, len(selected), 128))]
    result = probability_probe(np.concatenate(parts), np.asarray(replay['event'])[selected])
    return dict(result, scope='fixed_deterministic_TRAIN_executed_action_rows; descriptive_only')


def remaining_updates(completed, total, chunk):
    if (any(type(v) is not int for v in (completed, total, chunk)) or chunk < 1
            or not 0 <= completed <= total or completed % chunk or total % chunk):
        raise ValueError('Invalid critic-only completed/total/chunk counters')
    return range(completed, total, chunk)


class StepJournal:
    """One writer per ledger; parent registers every task before submitting it."""
    @staticmethod
    def register(path, cap):
        if type(cap) is not int or cap < 0 or Path(path).exists():
            raise ValueError('Fresh ledger and nonnegative integer cap required')
        atomic_json(path, dict(schema='toydrive-step-journal-v1', cap=cap, attempted=0,
            completed=0, pending=0, phase=None, attempts_by_phase={}, completed_by_phase={},
            pid=None, status='REGISTERED'))

    def __init__(self, path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text())
        self.data.update(pid=os.getpid(), status='ACTIVE')
        atomic_json(self.path, self.data)

    def step(self, env, action):
        d = self.data
        if d['pending'] or d['attempted'] >= d['cap']:
            raise RuntimeError('Journal has in-flight work or exhausted its control-step cap')
        phase = env.phase
        before = env.attempts.get(phase, 0)
        completed = env.counts.get(phase, 0)
        d.update(pending=1, phase=phase)
        atomic_json(self.path, d)
        try:
            return env.step(action)
        finally:
            da = env.attempts.get(phase, 0) - before
            dc = env.counts.get(phase, 0) - completed
            if da not in (0, 1) or dc not in (0, 1) or dc > da:
                raise RuntimeError('RoadEnv step accounting contract changed')
            d['attempted'] += da
            d['completed'] += dc
            d['attempts_by_phase'][phase] = d['attempts_by_phase'].get(phase, 0) + da
            d['completed_by_phase'][phase] = d['completed_by_phase'].get(phase, 0) + dc
            d['pending'] = 0
            atomic_json(self.path, d)

    def finish(self, status):
        self.data['status'] = status
        atomic_json(self.path, self.data)


class JournaledEnv:
    """Transparent accounting decorator; does not alter actions or observations."""
    def __init__(self, env, journal, stop_file=None):
        object.__setattr__(self, '_env', env)
        object.__setattr__(self, '_journal', journal)
        object.__setattr__(self, '_stop_file', Path(stop_file) if stop_file else None)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        setattr(self._env, name, value)

    def step(self, action):
        if self._stop_file is not None and self._stop_file.exists():
            raise InterruptedError('STOP before next environment control step')
        return self._journal.step(self._env, action)


def read_journal(path, cap):
    try:
        d = json.loads(Path(path).read_text())
        if (d['schema'] != 'toydrive-step-journal-v1' or d['cap'] != cap
                or any(type(d[k]) is not int for k in ('attempted', 'completed', 'pending'))
                or not 0 <= d['completed'] <= d['attempted'] <= cap
                or d['pending'] not in (0, 1) or d['attempted'] + d['pending'] > cap
                or sum(d['attempts_by_phase'].values()) != d['attempted']
                or sum(d['completed_by_phase'].values()) != d['completed']):
            raise ValueError('Invalid step journal')
        return dict(lower=d['attempted'], upper=d['attempted'] + d['pending'],
                    exact=not d['pending'], attempts_by_phase=d['attempts_by_phase'],
                    completed_by_phase=d['completed_by_phase'], status=d['status'])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(lower=0, upper=cap, exact=False, attempts_by_phase={},
                    completed_by_phase={}, status='UNREADABLE', error=repr(exc))


def collection_accounting(directory):
    directory = Path(directory)
    spec = json.loads((directory / 'tasks.json').read_text())
    rows = [read_journal(directory / row['journal'], row['cap']) for row in spec['tasks']]
    totals = {key: {} for key in ('attempts_by_phase', 'completed_by_phase')}
    for row in rows:
        for key in totals:
            for phase, count in row[key].items():
                totals[key][phase] = totals[key].get(phase, 0) + count
    return dict(lower=sum(r['lower'] for r in rows), upper=sum(r['upper'] for r in rows),
                exact=all(r['exact'] for r in rows), tasks=rows, **totals)


def job_accounting(job, cap):
    """No double-counting parent aggregates and child task journals."""
    job = Path(job)
    main = job / 'main_steps.json'
    if main.is_file():
        rows = [read_journal(main, cap)]
        try:
            rows += [collection_accounting(p) for p in sorted((job / 'updates').glob('*/collection'))]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return dict(lower=0, upper=cap, exact=False, error=repr(exc))
        lo, hi = sum(r['lower'] for r in rows), sum(r['upper'] for r in rows)
        return dict(lower=lo, upper=hi, exact=all(r['exact'] for r in rows))
    # Legacy or failure before ledger initialization: only trust a final receipt
    # when there are no unacknowledged collections.
    if not any(not (p / 'receipt.json').exists() for p in (job / 'updates').glob('*/collection')):
        for name in ('result.json', 'failure.json'):
            try:
                d = json.loads((job / name).read_text())
                counts = d['current_process_attempted']
                if not isinstance(counts, dict) or any(type(v) is not int or v < 0 for v in counts.values()):
                    continue
                n = sum(counts.values())
                return dict(lower=n, upper=n, exact=True)
            except (OSError, ValueError, KeyError, TypeError):
                pass
    return dict(lower=0, upper=cap, exact=False)


def write_ledger(out, jobs, limit, *, status):
    rows = []
    for job in jobs:
        row = dict(job)
        row['accounting'] = job_accounting(row['path'], row['cap'])
        rows.append(row)
    lo = sum(r['accounting']['lower'] for r in rows)
    hi = sum(r['accounting']['upper'] for r in rows)
    atomic_json(Path(out) / 'budget_ledger.json', dict(schema='toydrive-run-budget-v2',
        status=status, jobs=rows, known_attempted_environment_steps=lo,
        attempted_environment_steps_lower=lo, attempted_environment_steps_upper=hi,
        exact=all(r['accounting']['exact'] for r in rows), max_environment_steps=limit,
        note='Bounds include unacknowledged steps; previous attempts are not reset by a new directory'))
    return lo, hi


def spawn_job(command, log_path, job, label, *, cwd, env):
    log = Path(log_path).open('x')
    try:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    except BaseException:
        log.close()
        raise
    return proc, log, Path(job), label


def stop_jobs(active, timeout=30):
    errors = []
    for proc, log, job, _ in active:
        try:
            if proc.poll() is None:
                if job.is_dir():
                    (job / 'STOP').touch()
                try:
                    proc.terminate()  # parent drains/cancels workers first
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            # A dead leader is not proof that its environment children exited.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        except OSError as exc:
            errors.append(repr(exc))
        finally:
            log.close()
    return errors


def wait_jobs(active, out, minimum_free):
    try:
        while any(p.poll() is None for p, *_ in active):
            if any(p.poll() not in (None, 0) for p, *_ in active):
                raise RuntimeError('Lane failed; cancelling peers without automatic retry')
            usage = os.statvfs(out)
            if usage.f_bavail * usage.f_frsize < minimum_free:
                raise RuntimeError('Run disk stop threshold reached')
            if (Path(out) / 'STOP').exists():
                raise InterruptedError('Run STOP requested')
            time.sleep(.2)
        if any(p.returncode != 0 for p, *_ in active):
            raise RuntimeError('Worker failed')
    finally:
        stop_jobs(active)


def check_worker_receipt(receipt, workers=6):
    tasks = receipt['active_tasks']
    spawned = receipt['spawned_environment_workers']
    required = min(workers, tasks)
    pids = [r['pid'] for r in spawned]
    if (type(tasks) is not int or tasks < 1 or not required <= len(spawned) <= workers
            or len(set(pids)) != len(pids) or not receipt['accounting']['exact']
            or any(not r.get('cpu_affinity') for r in spawned)
            or receipt.get('errors') or receipt.get('status') != 'COMPLETE'):
        raise ValueError('Incomplete collection/resource receipt')
    return required


def run_preflights(specs, profile, out, root, environment, minimum_free):
    """All lanes must pass before baseline/collection may start; no retries."""
    out, root = Path(out), Path(root)
    directory = out / 'preflight'
    directory.mkdir()
    for start in range(0, len(specs), 3):
        active = []
        try:
            for lane, spec in enumerate(specs[start:start+3]):
                label, seed, plan, base, manifest = spec
                result = directory / (str(seed) + '_' + label + '.json')
                command = [profile['python'], '-u', '-m', 'toydrive.online_preflight',
                    '--config', str(plan), '--base-source', str(base),
                    '--training-manifest', str(manifest), '--seed', str(seed),
                    '--cpu-affinity', ','.join(map(str, profile['cpu_affinities'][lane])),
                    '--out', str(result)]
                active.append(spawn_job(command, result.with_suffix('.log'), result,
                                        label, cwd=root, env=environment))
            wait_jobs(active, out, minimum_free)
            for _, _, result, _ in active:
                data = json.loads(result.read_text())
                if data.get('status') != 'PREFLIGHT_PASS' or data.get('environment_steps') != 0:
                    raise RuntimeError('Missing successful no-environment preflight')
        finally:
            stop_jobs(active)


def install_termination_handler():
    def terminate(signum, frame):
        # Avoid a second SIGTERM interrupting the accounting/cleanup finally.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise InterruptedError('Launcher received SIGTERM')
    signal.signal(signal.SIGTERM, terminate)
