"""Small, replay-free atomic pretrain resume slots for the bounded pilot."""
from __future__ import annotations

from pathlib import Path

from .storage import load_state, read, save_state, write_json


def save_pretrain_slot(directory, state, progress, *, plan_identity, source_identity):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pointer_path = directory / 'latest.json'
    current = read(pointer_path)['slot'] if pointer_path.exists() else 1
    if current not in (0, 1):
        raise ValueError('Invalid pretrain slot pointer')
    slot_number = 1 - current
    slot = directory / ('slot_' + str(slot_number))
    slot.mkdir(exist_ok=True)
    save_state(slot / 'state.npz', state,
               dict(plan_identity=plan_identity, source_identity=source_identity,
                    stage='critic_pretrain'))
    write_json(slot / 'pretrain_progress.json', progress)
    write_json(pointer_path, dict(slot=slot_number,
        completed=progress['pretrain_completed']))


def load_pretrain_slot(directory):
    directory = Path(directory)
    pointer = read(directory / 'latest.json')
    if pointer['slot'] not in (0, 1):
        raise ValueError('Invalid pretrain slot pointer')
    slot = directory / ('slot_' + str(pointer['slot']))
    state, metadata = load_state(slot / 'state.npz')
    progress = read(slot / 'pretrain_progress.json')
    if pointer['completed'] != progress['pretrain_completed']:
        raise ValueError('Pretrain resume slot/receipt mismatch')
    return state, metadata, progress
