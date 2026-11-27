"""Outcome-independent actor dose and reproducible episode exploration counts.

This module has no JAX or simulator imports. An actor *attempt* spends credit,
including rejection/no-op: acceptance must not create a retry budget.
"""
import math
import numpy as np

SCHEDULE_PROTOCOL = 'critic_credit_actor_blocks_v1'
EXPLORATION_PROTOCOL = 'stochastic_round_v1'


def validate_schedule(settings, update_chunk):
    interval = settings['actor_every_critic_updates']
    if (type(interval) is not int or type(update_chunk) is not int or update_chunk < 1
            or interval < update_chunk or interval % update_chunk):
        raise ValueError('actor_every_critic_updates must be a positive multiple of update_chunk')
    if settings['exploration_assignment'] not in ('legacy_floor', EXPLORATION_PROTOCOL):
        raise ValueError('Unknown exploration assignment protocol')
    return interval


def init_schedule(interval, update_origin=0):
    if type(interval) is not int or interval < 1 or type(update_origin) is not int or update_origin < 0:
        raise ValueError('Invalid actor interval or critic update origin')
    return dict(actor_schedule=SCHEDULE_PROTOCOL, actor_every_critic_updates=interval,
                actor_credit=0, actor_update_origin=update_origin, actor_blocks=0)


def accrue_actor_credit(progress, updates):
    if type(updates) is not int or updates < 0:
        raise ValueError('Count completed critic updates only')
    progress['actor_credit'] += updates
    return progress['actor_credit'] >= progress['actor_every_critic_updates']


def consume_actor_credit(progress):
    interval = progress['actor_every_critic_updates']
    if progress['actor_credit'] < interval:
        raise ValueError('No actor block credit available')
    progress['actor_credit'] -= interval
    progress['actor_blocks'] += 1


def validate_progress(progress, replay_updates):
    """Check conservation at a completed boundary, never silently migrate v1."""
    if progress.get('actor_schedule') != SCHEDULE_PROTOCOL:
        raise ValueError('Old collection-clock checkpoint: use its original code, not schedule resume')
    for key in ('actor_every_critic_updates', 'actor_credit', 'actor_update_origin', 'actor_blocks'):
        if type(progress.get(key)) is not int or progress[key] < 0:
            raise ValueError('Invalid saved schedule field: ' + key)
    interval = progress['actor_every_critic_updates']
    if interval < 1 or not 0 <= progress['actor_credit'] < interval:
        raise ValueError('Unspent due actor block at checkpoint boundary')
    if (int(replay_updates) - progress['actor_update_origin'] !=
            progress['actor_blocks'] * interval + progress['actor_credit']):
        raise ValueError('Actor/critic credit conservation failed')


def exploration_indices(active, fraction, seed, round_index, mode='legacy_floor'):
    """Randomize the fractional count AND assignment, independent of outcomes.

    For six active episodes and f=.25, use one or two with equal probability.
    The expected episode fraction is .25, not a guarantee about step fraction.
    Legacy mode retains the original random stream and floor count.
    """
    active = list(active)
    if (not active or len(set(active)) != len(active) or not math.isfinite(fraction)
            or not 0 <= fraction <= 1 or mode not in ('legacy_floor', EXPLORATION_PROTOCOL)):
        raise ValueError('Invalid exploration request')
    expected = len(active) * fraction
    count = math.floor(expected)
    if mode == EXPLORATION_PROTOCOL:
        rounding = np.random.default_rng(np.random.SeedSequence([seed, round_index, 0x524E44]))
        count += int(rounding.random() < expected - count)
    rng = np.random.default_rng(np.random.SeedSequence([seed, round_index, 0x4D4958]))
    return set(rng.choice(active, count, replace=False).tolist())


def exploration_receipt(episodes, requested_fraction, assignment):
    count = len(episodes)
    explored = [e for e in episodes if e['behavior'] == 'correlated_action_exploration']
    total_steps = sum(e['steps'] for e in episodes)
    exploratory_steps = sum(e['steps'] for e in explored)
    return dict(assignment=assignment, requested_episode_fraction=requested_fraction,
                completed_episodes=count, exploration_episodes=len(explored),
                realized_episode_fraction=len(explored) / count if count else None,
                completed_transitions=total_steps, exploration_transitions=exploratory_steps,
                realized_transition_fraction=exploratory_steps / total_steps if total_steps else None)
