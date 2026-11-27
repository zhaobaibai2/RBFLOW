"""Offline M-step control using fixed paired endpoints and TRAIN data only.

The bounded halfspace search is a direction heuristic, not a KKT certificate.
Every accepted candidate is checked against the original nonlinear constraint.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


EXTRA_LOG_NAMES = ('forward_expansion_accepted', 'max_fit_parent_rms',
                   'normalized_q_error2', 'normalized_priority_error2',
                   'parameter_changed', 'endpoint_step_rms',
                   'direction_projected', 'directional_derivative')


@dataclass(frozen=True)
class Controls:
    objective_relative_tolerance: float = 8 * np.finfo(np.float32).eps
    endpoint_tolerance: float = 8 * np.finfo(np.float32).eps
    gradient_tolerance: float = 1e-8
    active_radius_fraction: float = .98
    projection_limit: int = 32
    backtracking_limit: int = 16
    inward_fraction: float = 1e-3


def mean_reachability(actions, probabilities, radius):
    """Necessary lower bound on paired RMS for matching each target mean.

    Passing does not establish distribution/score or shared-actor feasibility.
    """
    a = np.asarray(actions, np.float64)
    p = np.asarray(probabilities, np.float64)
    if (a.ndim != 3 or p.shape != a.shape[:2] or not np.isfinite(a).all()
            or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(1), 1., atol=1e-6, rtol=0)
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError('Invalid fixed target bank or motion radius')
    old_mean = a.mean(1)
    target_mean = np.einsum('bk,bkd->bd', p, a)
    lower = np.linalg.norm(target_mean - old_mean, axis=1) / np.sqrt(a.shape[-1])
    return dict(test='necessary_target_mean_bound_only', radius=float(radius),
                lower_bound_rms=lower.tolist(),
                violates_necessary_bound=(lower > radius + 1e-12).tolist(),
                violating_parent_count=int(np.sum(lower > radius + 1e-12)),
                passing_is_sufficient=False)


def _dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(
        jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def solve(objective, value_gradient, endpoints, actor, reference, radius,
          initial_rate, steps, controls=Controls(), restart_rate=None):
    """Return actual attempted steps; stop rather than pad a stalled trajectory.

    objective returns (value, [mmd, anchor, q_error2, c_error2]). Callers keep
    evaluators, target, noise and reference in immutable closures throughout.
    """
    if steps < 1 or radius <= 0 or not np.isfinite(radius):
        raise ValueError('Positive budget and finite radius required')
    rate = float(initial_rate)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('Positive finite initial rate required')
    restart_rate = rate if restart_rate is None else float(restart_rate)
    if not np.isfinite(restart_rate) or restart_rate <= 0:
        raise ValueError('Positive finite restart rate required')
    objective = jax.jit(objective)
    value_gradient = jax.jit(value_gradient)
    endpoints = jax.jit(endpoints)
    reference = jnp.asarray(reference)

    def constraints(params):
        return jnp.mean((endpoints(params) - reference) ** 2, axis=(1, 2))

    constraint_values = jax.jit(constraints)
    # Differentiate a single selected constraint rather than materializing a
    # parent-by-parameter Jacobian. The endpoint closure uses rematerialization.
    normal_at = jax.jit(jax.grad(lambda params, index: constraints(params)[index]))
    slopes_at = jax.jit(lambda params, direction: jax.jvp(
        constraints, (params,), (direction,))[1])
    current_endpoints = endpoints(actor)
    initial_motion = np.asarray(constraint_values(actor))
    if (not np.isfinite(initial_motion).all() or np.max(initial_motion) > radius ** 2):
        raise ValueError('Initial actor violates the original reference radius')
    work = dict(outer_iterations=0, objective_gradient_evaluations=0,
                objective_value_evaluations=0, constraint_value_evaluations=1,
                constraint_normal_gradient_evaluations=0,
                constraint_directional_derivative_evaluations=0,
                explicit_endpoint_evaluations=1, line_search_candidates=0)
    rows = []
    stop = 'budget_exhausted'
    for _ in range(steps):
        work['outer_iterations'] += 1
        work['objective_gradient_evaluations'] += 1
        (value, terms), gradient = value_gradient(actor)
        value = float(value)
        terms = np.asarray(terms)
        norm = float(jnp.sqrt(_dot(gradient, gradient)))
        work['constraint_value_evaluations'] += 1
        motion2 = np.asarray(constraint_values(actor))
        motion = float(np.sqrt(motion2.max()))
        if not np.isfinite(value) or not np.isfinite(norm):
            rows.append([value, *terms[:2], norm, 0., value, 0., 0., 0., motion,
                         *terms[2:4], 0., 0., 0., np.nan])
            stop = 'nonfinite_objective_or_gradient'
            break
        if norm <= controls.gradient_tolerance:
            rows.append([value, *terms[:2], norm, 0., value, 0., 0., 0., motion,
                         *terms[2:4], 0., 0., 0., 0.])
            stop = 'small_raw_gradient'
            break
        direction = jax.tree_util.tree_map(lambda g: -g, gradient)
        active = motion2 >= (controls.active_radius_fraction * radius) ** 2
        projected = False
        # Cyclic halfspace corrections. A small inward component leaves room
        # for curvature; exact trial feasibility still controls acceptance.
        normals = {}
        for _projection in range(controls.projection_limit):
            if not active.any():
                break
            work['constraint_directional_derivative_evaluations'] += 1
            slopes = np.asarray(slopes_at(actor, direction))
            index = int(np.argmax(np.where(active, slopes, -np.inf)))
            if slopes[index] < 0:
                break
            if index not in normals:
                work['constraint_normal_gradient_evaluations'] += 1
                normals[index] = normal_at(actor, jnp.asarray(index))
            normal = normals[index]
            normal2 = float(_dot(normal, normal))
            if not np.isfinite(normal2) or normal2 <= 1e-30:
                break
            inward = controls.inward_fraction * norm * np.sqrt(normal2)
            correction = (float(slopes[index]) + inward) / normal2
            direction = jax.tree_util.tree_map(
                lambda d, n: d - correction * n, direction, normal)
            projected = True
        slope = float(_dot(gradient, direction))
        if active.any():
            work['constraint_directional_derivative_evaluations'] += 1
        slopes = np.asarray(slopes_at(actor, direction)) if active.any() else None
        direction_ok = (np.isfinite(slope) and slope < 0 and
                        (slopes is None or np.all(slopes[active] <= 0)))
        accepted = False
        expanded = False
        attempts = 0
        selected_rate = 0.
        endpoint_step = 0.
        new_value = value
        new_motion = motion
        changed = False
        # A relative threshold at float32 resolution, rather than a rate-scaled
        # decrement that vanishes when the rate becomes tiny.
        required_drop = controls.objective_relative_tolerance * max(abs(value), 1e-3)
        observations = dict(unchanged=False, motion_blocked=False, tiny=False)

        def candidate(trial_rate):
            work['line_search_candidates'] += 1
            params = jax.tree_util.tree_map(lambda a, d: a + trial_rate * d, actor, direction)
            parameter_changed = any(bool(jnp.any(a != b)) for a, b in zip(
                jax.tree_util.tree_leaves(actor), jax.tree_util.tree_leaves(params)))
            if not parameter_changed:
                observations['unchanged'] = True
                return None
            work['explicit_endpoint_evaluations'] += 1
            generated = endpoints(params)
            actual_motion = float(jnp.sqrt(jnp.max(jnp.mean(
                (generated - reference) ** 2, axis=(1, 2)))))
            displacement = float(jnp.sqrt(jnp.mean((generated - current_endpoints) ** 2)))
            if not np.isfinite(actual_motion) or actual_motion > radius:
                observations['motion_blocked'] = True
                return None
            work['objective_value_evaluations'] += 1
            trial_value = float(objective(params)[0])
            if displacement <= controls.endpoint_tolerance:
                observations['tiny'] = True
                return None
            if (np.isfinite(trial_value) and value - trial_value >= required_drop
                    and trial_value <= value + 1e-4 * trial_rate * slope):
                return params, generated, trial_value, actual_motion, displacement
            return None

        if direction_ok:
            if projected:
                # A corrected direction gets a fresh search instead of inheriting
                # a tiny rate from the previously blocked direction.
                rate = max(rate, restart_rate)
            for attempt in range(controls.backtracking_limit + 1):
                attempts = attempt + 1
                trial = candidate(rate)
                if trial is not None:
                    accepted = True
                    extra = candidate(rate * 2.)
                    if extra is not None:
                        trial = extra
                        rate *= 2.
                        expanded = True
                    actor, current_endpoints, new_value, new_motion, endpoint_step = trial
                    selected_rate = rate
                    changed = True
                    break
                rate *= .5
        rows.append([value, *terms[:2], norm, selected_rate, new_value,
                     float(accepted), attempts, float(expanded), new_motion,
                     *terms[2:4], float(changed), endpoint_step, float(projected), slope])
        if not accepted:
            if not direction_ok:
                stop = 'feasible_direction_search_limited'
            elif observations['motion_blocked']:
                stop = 'motion_limited_no_resolvable_progress'
            elif observations['unchanged'] or observations['tiny']:
                stop = 'numerical_stall'
            else:
                stop = 'line_search_no_resolvable_descent'
            break
    return actor, jnp.asarray(rate), np.asarray(rows, np.float64).reshape(-1, 16), dict(
        reason=stop, attempted_steps=len(rows), computational_work=work,
        computational_work_definition='logical function calls, not FLOPs; nested flow work and compilation time included in elapsed time',
        effective_updates=int(sum(row[6] for row in rows)),
        constrained_stationarity_certified=False,
        controls=vars(controls), original_reference_preserved=True)
