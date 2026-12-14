"""Report and validate the four outcomes in a built asteroid-capture recording."""

import argparse

import numpy as np

from sidereel.core import G
from sidereel.playback.player import load_playback


def binding_intervals(run, host):
    times, angles, bound = [], [], []
    for sample in run['samples']:
        ids = sample['ids']
        star, planet, visitor = (ids.index(key) for key in ('sun', host, 'incoming_a'))
        mass = sample['mass']
        positions, velocities = np.asarray(sample['r']), np.asarray(sample['v'])
        r = positions[visitor] - positions[planet]
        v = velocities[visitor] - velocities[planet]
        distance = np.linalg.norm(r)
        hill = np.linalg.norm(positions[planet] - positions[star]) * (mass[planet] / (3 * mass[star])) ** (1 / 3)
        energy = 0.5 * (v @ v) - G * (mass[planet] + mass[visitor]) / distance
        times.append(sample['time'])
        angles.append(np.arctan2(r[1], r[0]))
        bound.append(distance < hill and energy < 0)

    angles = np.asarray(angles)
    indices = np.flatnonzero(bound)
    sections = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    intervals = []
    for section in sections:
        if len(section):
            angle = np.unwrap(angles[section])
            turns = abs(angle[-1] - angle[0]) / (2 * np.pi)
            intervals.append((times[section[0]], times[section[-1]], turns))
    return intervals


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(recording):
    worlds = {world['name']: world['runs'][0] for world in recording['worlds']}
    miss, hit, temporary, lasting = (
        worlds[name] for name in ('Near miss', 'Collision', 'Temporary capture', 'Lasting capture')
    )
    base = miss['samples'][0]
    for outcome, run in worlds.items():
        host = 'neptune_contact' if outcome == 'Collision' else 'neptune_analogue'
        start = run['samples'][0]
        for before, after in (('sun', 'sun'), ('neptune_analogue', host), ('incoming_a', 'incoming_a')):
            i, j = base['ids'].index(before), start['ids'].index(after)
            require(all(base[field][i] == start[field][j] for field in ('r', 'v', 'mass')),
                    f'{outcome}: shared initial state differs for {after}.')
        require(run['solver'] == lasting['solver'] or all(
            run['solver'][key] == lasting['solver'][key] for key in ('integrator', 'adaptive')
        ), f'{outcome}: integrator or adaptive policy differs.')

    require(hit['status'] == 'stopped' and any(
        event['kind'] == 'collision' and set(event['bodies']) == {'incoming_a', 'neptune_contact'}
        for event in hit['events']), 'Collision did not stop on the expected contact.')
    print(f"Collision: Neptune analogue, t = {hit['time_end']:.5f} yr (intentional stop).")
    for run in (miss, temporary, lasting):
        require(run['status'] == 'complete' and run['time_end'] >= 3.2 - 1e-8,
                'A non-collision reel did not reach the observation cutoff.')

    planet = 'neptune_analogue'
    require(not binding_intervals(miss, planet), 'Near miss unexpectedly bound to the planet.')
    print('Near miss: no planet binding.')
    temporary_intervals = binding_intervals(temporary, planet)
    # Select the longest *post-approach* interval rather than a momentary badge
    # while A is still oscillating in the incoming binary.
    post_approach = [span for span in temporary_intervals if span[0] > 0.06]
    require(bool(post_approach), 'Temporary binding was not recorded.')
    start, end, turns = max(post_approach, key=lambda span: span[1] - span[0])
    require(end > start and temporary_intervals[-1][1] < 3.2,
            'Temporary binding did not end before cutoff.')
    print(f'Temporary capture: {start:.5f}–{end:.5f} yr; {(end-start)*365.25:.2f} days, {turns:.3f} circuits.')
    permanent_intervals = binding_intervals(lasting, planet)
    require(bool(permanent_intervals), 'No lasting binding interval found.')
    start, end, turns = permanent_intervals[-1]
    require(end >= 3.2 - 1e-8 and start < 0.063 and turns >= 46,
            'Lasting case did not remain bound through cutoff for 46 complete circuits.')
    print(f'Lasting capture: {start:.5f}–{end:.5f} yr; {end-start:.3f} yr, {int(turns)} complete circuits.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording')
    check(load_playback(parser.parse_args().recording))
