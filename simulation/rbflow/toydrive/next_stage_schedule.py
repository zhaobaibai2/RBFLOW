"""Fixed critic-first versus early-interleaved update schedule."""
from __future__ import annotations


def build_schedule(*, order, total_critic, pretrain_or_tail, blocks,
                   critic_per_block, chunk):
    if order not in ('critic_first', 'early_interleaved'):
        raise ValueError('Unknown registered update order')
    values = (total_critic, pretrain_or_tail, blocks, critic_per_block, chunk)
    if any(type(v) is not int or v < 1 for v in values):
        raise ValueError('Positive integer update budget required')
    if (total_critic != pretrain_or_tail + blocks * critic_per_block
            or pretrain_or_tail % chunk or critic_per_block % chunk):
        raise ValueError('Critic/actor budget does not conserve')
    pre_or_tail = pretrain_or_tail // chunk
    between = critic_per_block // chunk
    schedule = []
    if order == 'critic_first':
        schedule.extend(('critic', 'pretrain', -1, chunk) for _ in range(pre_or_tail))
    for block in range(blocks):
        schedule.extend(('critic', 'interleave', block, chunk) for _ in range(between))
        schedule.append(('actor', 'block', block, 1))
    if order == 'early_interleaved':
        schedule.extend(('critic', 'tail', -1, chunk) for _ in range(pre_or_tail))
    if (sum(v[3] for v in schedule if v[0] == 'critic') != total_critic
            or sum(v[0] == 'actor' for v in schedule) != blocks):
        raise AssertionError('Schedule total mismatch')
    return tuple(schedule)


def schedule_counts(schedule, completed):
    if type(completed) is not int or not 0 <= completed <= len(schedule):
        raise ValueError('Invalid completed schedule cursor')
    done = schedule[:completed]
    return dict(critic_updates=sum(v[3] for v in done if v[0] == 'critic'),
                critic_pretrain_updates=sum(v[3] for v in done if v[1] == 'pretrain'),
                critic_tail_updates=sum(v[3] for v in done if v[1] == 'tail'),
                actor_blocks=sum(v[0] == 'actor' for v in done))


def pilot_collection_quota(completed, *, total, milestone, maximum):
    """Stop exactly at a registered evaluation boundary despite short episodes."""
    if (any(type(v) is not int for v in (completed, total, milestone, maximum))
            or not 0 <= completed < total or not 0 < milestone < total or maximum < 1):
        raise ValueError('Invalid pilot collection boundary')
    boundary = milestone if completed < milestone else total
    return min(maximum, boundary - completed)
