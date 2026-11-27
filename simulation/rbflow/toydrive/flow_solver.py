"""Explicit ODE solver for a frozen ToyDrive velocity field.

``cfg`` is the velocity-field contract, including the historical leak derived
from ``cfg.nfe``. ``steps`` and ``method`` affect integration only. The default
action map is unchanged; opt-in settings create a new source contract.
"""
from functools import partial

import jax
import jax.numpy as jnp

from . import kernels


@partial(jax.jit, static_argnames=('field', 'cfg', 'steps', 'method'))
def integrate_field(field, actor, x, noise, cfg, *, steps, method='euler'):
    """Integrate one fixed field; ``steps`` never enters the field definition."""
    if type(steps) is not int or steps < 1:
        raise ValueError('steps must be a positive integer')
    if method not in ('euler', 'heun', 'rk4'):
        raise ValueError('method must be euler, heun or rk4')
    dt = 1.0 / steps

    def advance(z, i):
        t = i * dt
        v = field(actor, x, z, t, cfg)
        if method == 'euler':
            next_z = z + dt * v
        elif method == 'heun':
            predictor = z + dt * v
            next_z = z + 0.5 * dt * (v + field(actor, x, predictor, (i + 1) * dt, cfg))
        else:
            k2 = field(actor, x, z + 0.5 * dt * v, t + 0.5 * dt, cfg)
            k3 = field(actor, x, z + 0.5 * dt * k2, t + 0.5 * dt, cfg)
            k4 = field(actor, x, z + dt * k3, t + dt, cfg)
            next_z = z + (dt / 6.0) * (v + 2 * k2 + 2 * k3 + k4)
        return next_z, None

    endpoint, _ = jax.lax.scan(advance, noise, jnp.arange(steps))
    return endpoint


def latent_endpoint(actor, x, noise, cfg, *, steps, method='euler'):
    return integrate_field(kernels.c.velocity, actor, x, noise, cfg,
                           steps=steps, method=method)


def actions(actor, x, noise, cfg, *, steps, method='euler'):
    """Apply the unchanged action tanh after explicitly chosen integration."""
    return jnp.tanh(latent_endpoint(actor, x, noise, cfg, steps=steps, method=method))
