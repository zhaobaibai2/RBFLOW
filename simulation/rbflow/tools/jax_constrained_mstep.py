"""Device-resident constrained search, with dynamic banks and reusable JITs.

Model computations remain float32. Scalar decisions use float64 to preserve
Python/NumPy host arithmetic in the original solver. No gradients pass through
this controller; its internal objectives retain exact chunked gradients.
"""
from functools import lru_cache
import jax
import jax.numpy as jnp
import numpy as np
from tools.constrained_mstep import Controls

WORK_NAMES = ('outer_iterations', 'objective_gradient_evaluations',
              'objective_value_evaluations', 'constraint_value_evaluations',
              'constraint_normal_gradient_evaluations',
              'constraint_directional_derivative_evaluations',
              'explicit_endpoint_evaluations', 'line_search_candidates')
REASONS = ('budget_exhausted', 'small_raw_gradient', 'nonfinite_objective_or_gradient',
           'feasible_direction_search_limited', 'motion_limited_no_resolvable_progress',
           'numerical_stall', 'line_search_no_resolvable_descent', 'invalid_initial_reference')


def dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(
        jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def compiled_controller(objective, value_gradient, endpoints, *, steps, radius,
                        controls=Controls(), restart_rate, normal_gradient=None,
                        objective_at_endpoints=None):
    """Callbacks accept (actor, bank); bank values never enter compilation keys."""
    if steps < 1 or radius <= 0 or not np.isfinite(radius):
        raise ValueError('Positive budget and finite radius required')
    if restart_rate <= 0 or not np.isfinite(restart_rate):
        raise ValueError('Positive finite restart rate required')
    capacity = max(1, controls.projection_limit)
    threshold = np.float32((controls.active_radius_fraction * radius) ** 2)

    def run(actor, bank, reference, initial_rate):
        f64 = lambda x: jnp.asarray(x, dtype=jnp.float64)
        inc = lambda work, index: work.at[index].add(jnp.int32(1))
        def model(function, *args):
            return function(*args)
        generated = model(endpoints, actor, bank)
        constraints = lambda g: jnp.mean((g-reference)**2, axis=(1, 2))
        initial_motion = constraints(generated)
        initial_valid = jnp.all(jnp.isfinite(initial_motion)) & (f64(jnp.max(initial_motion)) <= f64(radius)**2)
        work = jnp.zeros((8,), jnp.int32).at[3].set(1).at[6].set(1)
        logs = jnp.zeros((steps, 16), jnp.float64)

        def constraint_values(params):
            return constraints(model(endpoints, params, bank))

        def slope_values(params, direction):
            return jax.jvp(constraint_values, (params,), (direction,))[1]

        def normal_value(params, index):
            if normal_gradient is not None:
                return normal_gradient(params,bank,reference,index)
            return jax.grad(lambda p: constraint_values(p)[index])(params)

        def iteration(carry):
            actor, current, rate, logs, work, count, reason = carry
            work = inc(inc(inc(work, 0), 1), 3)
            (raw_value, terms), gradient = model(value_gradient, actor, bank)
            value = f64(raw_value)
            norm = f64(jnp.sqrt(dot(gradient, gradient)))
            motion2 = constraints(current)
            motion = f64(jnp.sqrt(jnp.max(motion2)))
            finite = jnp.isfinite(value) & jnp.isfinite(norm)
            small = norm <= f64(controls.gradient_tolerance)

            def stopped(work):
                reason = jnp.where(finite, jnp.int32(1), jnp.int32(2))
                slope = jnp.where(finite, f64(0), f64(jnp.nan))
                row = jnp.stack((value, f64(terms[0]), f64(terms[1]), norm,
                    f64(0), value, f64(0), f64(0), f64(0), motion,
                    f64(terms[2]), f64(terms[3]), f64(0), f64(0), f64(0), slope))
                return actor, current, rate, work, row, reason

            def search(work):
                active = motion2 >= jnp.asarray(threshold, motion2.dtype)
                active_any = jnp.any(active)
                direction = jax.tree_util.tree_map(lambda g: -g, gradient)
                cache_indices = jnp.full((capacity,), -1, jnp.int32)
                cache_normals = jax.tree_util.tree_map(lambda g: jnp.zeros((capacity,)+g.shape, g.dtype), gradient)

                def projection_condition(c):
                    return active_any & c[6] & (c[5] < controls.projection_limit)

                def projection(c):
                    direction, cache_indices, cache_normals, cache_count, work, attempts, continuing, projected = c
                    slopes = slope_values(actor, direction)
                    work = inc(work, 5)
                    index = jnp.argmax(jnp.where(active, slopes, -jnp.inf)).astype(jnp.int32)

                    def correct(_):
                        matches = cache_indices == index
                        hit = jnp.any(matches)
                        slot = jnp.argmax(matches).astype(jnp.int32)
                        def cached(_):
                            normal = jax.tree_util.tree_map(lambda a: a[slot], cache_normals)
                            return normal, cache_indices, cache_normals, cache_count, work
                        def uncached(_):
                            normal = normal_value(actor, index)
                            indices = cache_indices.at[cache_count].set(index)
                            normals = jax.tree_util.tree_map(lambda a, n: a.at[cache_count].set(n), cache_normals, normal)
                            return normal, indices, normals, cache_count+1, inc(work, 4)
                        normal, indices, normals, cached_count, new_work = jax.lax.cond(hit, cached, uncached, operand=None)
                        normal2 = f64(dot(normal, normal))
                        valid = jnp.isfinite(normal2) & (normal2 > f64(1e-30))
                        inward = f64(controls.inward_fraction) * norm * jnp.sqrt(normal2)
                        correction = (f64(slopes[index])+inward)/normal2
                        updated = jax.tree_util.tree_map(lambda d, n: d-correction.astype(n.dtype)*n, direction, normal)
                        updated = jax.tree_util.tree_map(lambda a, b: jnp.where(valid, a, b), updated, direction)
                        return updated, indices, normals, cached_count, new_work, attempts+1, valid, projected | valid
                    def finish(_):
                        return direction, cache_indices, cache_normals, cache_count, work, attempts+1, jnp.bool_(False), projected
                    return jax.lax.cond(slopes[index] < 0, finish, correct, operand=None)

                projection_state = (direction, cache_indices, cache_normals, jnp.int32(0), work,
                                    jnp.int32(0), jnp.bool_(True), jnp.bool_(False))
                direction, _, _, _, work, _, _, projected = jax.lax.while_loop(
                    projection_condition, projection, projection_state)
                slope = f64(dot(gradient, direction))
                def active_check(work):
                    slopes = slope_values(actor, direction)
                    return jnp.all(jnp.where(active, slopes <= 0, True)), inc(work, 5)
                feasible, work = jax.lax.cond(active_any, active_check,
                    lambda w: (jnp.bool_(True), w), work)
                direction_ok = jnp.isfinite(slope) & (slope < 0) & feasible
                required_drop = f64(controls.objective_relative_tolerance)*jnp.maximum(jnp.abs(value), f64(1e-3))

                def candidate(trial_rate, work):
                    work = inc(work, 7)
                    params = jax.tree_util.tree_map(lambda a, d: a+trial_rate.astype(d.dtype)*d, actor, direction)
                    changed = jnp.any(jnp.stack([jnp.any(a != b) for a, b in zip(
                        jax.tree_util.tree_leaves(actor), jax.tree_util.tree_leaves(params))]))
                    def same(work):
                        return params, current, value, motion, f64(0), jnp.bool_(False), jnp.array([True,False,False]), work
                    def changed_trial(work):
                        output = model(endpoints, params, bank)
                        work = inc(work, 6)
                        actual_motion = f64(jnp.sqrt(jnp.max(jnp.mean((output-reference)**2, axis=(1,2)))))
                        displacement = f64(jnp.sqrt(jnp.mean((output-current)**2)))
                        motion_ok = jnp.isfinite(actual_motion) & (actual_motion <= f64(radius))
                        def evaluate(work):
                            result = (model(objective, params, bank) if objective_at_endpoints is None
                                      else objective_at_endpoints(output,bank))
                            trial_value = f64(result[0])
                            work = inc(work, 2)
                            tiny = displacement <= f64(controls.endpoint_tolerance)
                            valid = (~tiny & jnp.isfinite(trial_value)
                                & ((value-trial_value) >= required_drop)
                                & (trial_value <= value+f64(1e-4)*trial_rate*slope))
                            return trial_value, valid, tiny, work
                        trial_value, valid, tiny, work = jax.lax.cond(motion_ok, evaluate,
                            lambda w: (value,jnp.bool_(False),jnp.bool_(False),w),work)
                        return params, output, trial_value, actual_motion, displacement, valid, jnp.stack((False,~motion_ok,tiny)), work
                    return jax.lax.cond(changed, changed_trial, same, work)

                search_rate = jnp.where(projected & direction_ok, jnp.maximum(rate,f64(restart_rate)),rate)
                # params, endpoints, rate, selected_rate, value, motion, displacement,
                # accepted, expanded, attempts, observations, logical work.
                initial = (actor,current,search_rate,f64(0),value,motion,f64(0),
                           jnp.bool_(False),jnp.bool_(False),jnp.int32(0),jnp.zeros((3,),bool),work)
                def backtrack_condition(c):
                    return direction_ok & ~c[7] & (c[9] < controls.backtracking_limit+1)
                def backtrack(c):
                    _,_,trial_rate,_,_,_,_,_,_,attempts,flags,work=c
                    params,output,trial_value,actual_motion,displacement,valid,observed,work=candidate(trial_rate,work)
                    flags=flags | observed
                    def accepted(work):
                        extra,extra_output,extra_value,extra_motion,extra_displacement,expanded,extra_flags,work=candidate(trial_rate*2,work)
                        chosen=jax.tree_util.tree_map(lambda e,p:jnp.where(expanded,e,p),extra,params)
                        chosen_output=jnp.where(expanded,extra_output,output)
                        chosen_rate=jnp.where(expanded,trial_rate*2,trial_rate)
                        return chosen,chosen_output,chosen_rate,chosen_rate,jnp.where(expanded,extra_value,trial_value),jnp.where(expanded,extra_motion,actual_motion),jnp.where(expanded,extra_displacement,displacement),jnp.bool_(True),expanded,attempts+1,flags|extra_flags,work
                    def rejected(work):
                        return actor,current,trial_rate/2,f64(0),value,motion,f64(0),jnp.bool_(False),jnp.bool_(False),attempts+1,flags,work
                    return jax.lax.cond(valid,accepted,rejected,work)
                params,output,new_rate,selected_rate,new_value,new_motion,displacement,accepted,expanded,attempts,flags,work=jax.lax.while_loop(backtrack_condition,backtrack,initial)
                stop=jnp.where(~direction_ok,3,jnp.where(flags[1],4,jnp.where(flags[0]|flags[2],5,6))).astype(jnp.int32)
                stop=jnp.where(accepted,jnp.int32(0),stop)
                row=jnp.stack((value,f64(terms[0]),f64(terms[1]),norm,selected_rate,new_value,
                    f64(accepted),f64(attempts),f64(expanded),new_motion,f64(terms[2]),f64(terms[3]),
                    f64(accepted),displacement,f64(projected),slope))
                return params,output,new_rate,work,row,stop
            actor,current,rate,work,row,reason=jax.lax.cond(~finite | small,stopped,search,work)
            return actor,current,rate,logs.at[count].set(row),work,count+1,reason

        carry=(actor,generated,f64(initial_rate),logs,work,jnp.int32(0),jnp.int32(0))
        actor,_,rate,logs,work,count,reason=jax.lax.while_loop(
            lambda c:(c[5]<steps)&(c[6]==0)&initial_valid,iteration,carry)
        reason=jnp.where(initial_valid,reason,jnp.int32(7))
        return actor,rate,logs,work,count,reason

    # This context is local to compilation/execution, not a global training
    # precision change. Endpoint/gradient tensors retain their original dtype.
    compiled = jax.jit(run)
    def execute(actor, bank, reference, initial_rate):
        rate=float(initial_rate)
        if not np.isfinite(rate) or rate<=0:
            raise ValueError('Positive finite initial rate required')
        with jax.experimental.enable_x64():
            actor,rate,logs,work,count,reason=compiled(actor,bank,reference,jnp.asarray(rate,jnp.float64))
            rate_cpu,logs_cpu,work_cpu,count_cpu,reason_cpu=jax.device_get((rate,logs,work,count,reason))
        if int(reason_cpu)==7:
            raise ValueError('Initial actor violates the original reference radius')
        rows=np.asarray(logs_cpu)[:int(count_cpu)]
        return actor,jnp.asarray(float(rate_cpu)),rows,dict(reason=REASONS[int(reason_cpu)],
            attempted_steps=len(rows),computational_work=dict(zip(WORK_NAMES,map(int,work_cpu))),
            computational_work_definition='logical objective/constraint checks; cached endpoints eliminate repeated forward evaluations',
            effective_updates=int(rows[:,6].sum()),constrained_stationarity_certified=False,
            controls=vars(controls),original_reference_preserved=True,
            execution='cached_jit_device_while_loop',model_precision='unchanged_float32',
            control_scalar_precision='float64_matches_original_host_arithmetic',
            host_synchronizations='one compact result transfer per solve; none in inner search',
            endpoints_reused_for_objective=objective_at_endpoints is not None,
            normal_gradient_skips_zero_cotangent_chunks=normal_gradient is not None,
            compiled_cache_entries=compiled._cache_size())
    execute.compiled=compiled
    return execute


@lru_cache(maxsize=16)
def mmd_solver(cfg, steps=256, controls=Controls()):
    from toydrive import kernels as K
    from toydrive.endpoint_mstep import weighted_mmd2
    def per_chunk(params, xc, zc, yc, pc, scale2):
        xx=jnp.broadcast_to(xc[:,None],zc.shape[:-1]+(cfg.obs_dim,))
        generated=flow_float32(params,xx,zc,cfg)
        mmd=jnp.mean(weighted_mmd2(generated,yc,pc,scale2))
        anchor=jnp.mean(jnp.sum((generated-yc)**2,axis=-1))
        motion=jnp.max(jnp.sqrt(jnp.mean((generated-yc)**2,axis=(1,2))))
        return mmd+cfg.cfm_reference_weight*anchor,(mmd,anchor,motion)
    def objective(params, bank):
        chunks=bank[:4];scale2=bank[4];n=len(chunks[0])
        def add(carry,data):
            value,terms=per_chunk(params,*data,scale2)
            return (carry[0]+value,carry[1]+terms[0],carry[2]+terms[1],jnp.maximum(carry[3],terms[2])),None
        (value,mmd,anchor,_),_=jax.lax.scan(add,(jnp.array(0.,jnp.float32),)*4,chunks)
        return value/n,jnp.stack((mmd/n,anchor/n,jnp.array(0.,jnp.float32),jnp.array(0.,jnp.float32)))
    def gradient(params,bank):
        chunks=bank[:4];scale2=bank[4];n=len(chunks[0]);zero=jax.tree_util.tree_map(jnp.zeros_like,params)
        def add(carry,data):
            (value,terms),grad=jax.value_and_grad(per_chunk,has_aux=True)(params,*data,scale2)
            total,mmd,anchor,motion,accum=carry
            accum=jax.tree_util.tree_map(lambda a,b:a+b,accum,grad)
            return (total+value,mmd+terms[0],anchor+terms[1],jnp.maximum(motion,terms[2]),accum),None
        (value,mmd,anchor,_,grad),_=jax.lax.scan(add,(jnp.array(0.,jnp.float32),jnp.array(0.,jnp.float32),jnp.array(0.,jnp.float32),jnp.array(0.,jnp.float32),zero),chunks)
        terms=jnp.stack((mmd/n,anchor/n,jnp.array(0.,jnp.float32),jnp.array(0.,jnp.float32)))
        return (value/n,terms),jax.tree_util.tree_map(lambda g:g/n,grad)
    def endpoints(params,bank):
        def generate(data):
            xc,zc=data;xx=jnp.broadcast_to(xc[:,None],zc.shape[:-1]+(cfg.obs_dim,))
            return flow_float32(params,xx,zc,cfg)
        shape=(len(bank[0])*16,bank[1].shape[2],2)
        return jax.lax.map(jax.checkpoint(generate),bank[:2]).reshape(shape)
    def normal_gradient(params,bank,reference,index):
        # Parent constraints are independent. The old reverse pass traversed
        # all eight chunks although seven receive an exactly zero cotangent.
        # Keep the original 16-parent matrix shapes/reductions and differentiate
        # only the chunk containing this parent; no samples/constraints removed.
        chunk=index//16;local=index%16
        xc,zc=bank[0][chunk],bank[1][chunk]
        yc=reference.reshape(len(bank[0]),16,*reference.shape[1:])[chunk]
        xx=jnp.broadcast_to(xc[:,None],zc.shape[:-1]+(cfg.obs_dim,))
        def selected(p):
            generated=flow_float32(p,xx,zc,cfg)
            return jnp.mean((generated-yc)**2,axis=(1,2))[local]
        return jax.grad(selected)(params)
    def objective_at_endpoints(generated,bank):
        n=len(bank[0]);chunks=(generated.reshape(n,16,*generated.shape[1:]),bank[2],bank[3])
        def add(carry,data):
            g,y,p=data
            mmd=jnp.mean(weighted_mmd2(g,y,p,bank[4]))
            anchor=jnp.mean(jnp.sum((g-y)**2,axis=-1))
            value=mmd+cfg.cfm_reference_weight*anchor
            return (carry[0]+value,carry[1]+mmd,carry[2]+anchor),None
        (value,mmd,anchor),_=jax.lax.scan(add,(jnp.array(0.,jnp.float32),)*3,chunks)
        return value/n,jnp.stack((mmd/n,anchor/n,jnp.array(0.,jnp.float32),jnp.array(0.,jnp.float32)))
    return compiled_controller(objective,gradient,endpoints,steps=steps,radius=cfg.max_actor_rms,
                               controls=controls,restart_rate=cfg.actor_lr,
                               normal_gradient=normal_gradient,
                               objective_at_endpoints=objective_at_endpoints)


def flow_float32(actor,x,noise,cfg):
    """Same registered field/integration; explicit dtypes for local FP64 control.

    JAX 0.4.25 cannot safely lower nested jits traced under mixed global dtype
    contexts. Explicit float32 time/constants preserve the deployed map while
    allowing only controller scalars to use the old host's float64 arithmetic.
    """
    from toydrive import kernels as K
    steps=cfg.flow_solver_steps or cfg.nfe
    method=cfg.flow_solver_method if cfg.flow_solver_steps is not None else 'euler'
    dtype=noise.dtype
    dt=jnp.asarray(1./steps,dtype)
    half_dt=jnp.asarray(.5/steps,dtype)
    sixth_dt=jnp.asarray(1./steps/6.,dtype)
    two=jnp.asarray(2.,dtype)
    def advance(z,i):
        t=i.astype(dtype)*dt
        v=K.c.velocity(actor,x,z,t,cfg)
        if method=='euler':
            next_z=z+dt*v
        elif method=='heun':
            next_z=z+half_dt*(v+K.c.velocity(actor,x,z+dt*v,(i+1).astype(dtype)*dt,cfg))
        else:
            k2=K.c.velocity(actor,x,z+half_dt*v,t+half_dt,cfg)
            k3=K.c.velocity(actor,x,z+half_dt*k2,t+half_dt,cfg)
            k4=K.c.velocity(actor,x,z+dt*k3,t+dt,cfg)
            next_z=z+sixth_dt*(v+two*k2+two*k3+k4)
        return next_z,None
    endpoint,_=jax.lax.scan(advance,noise,jnp.arange(steps,dtype=jnp.int32))
    return jnp.tanh(endpoint)


def solve_mmd(actor,x,noise,target,probabilities,scale2,initial_rate,cfg,steps=256):
    if len(x)%16:
        raise ValueError('Fitting bank must divide into 16-parent chunks')
    n=len(x)//16
    bank=(x.reshape(n,16,cfg.obs_dim),noise.reshape(n,16,*noise.shape[1:]),
          target.reshape(n,16,*target.shape[1:]),probabilities.reshape(n,16,*probabilities.shape[1:]),scale2)
    return mmd_solver(cfg,steps)(actor,bank,target,initial_rate)
