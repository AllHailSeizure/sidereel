"""Record two matched SideReel comparisons of detached nonspinning compact binaries."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from sidereel.core import G
from sidereel.initialization import build_system
from sidereel.model import BodySpec, InitialBody, InitialSetup, RelativisticPolicy
from sidereel.reels import DAYS_PER_YEAR, REEL_PLAYBACK_SCHEMA
from sidereel.relativity import SPEED_OF_LIGHT, peters_coalescence_time, relativistic_context

MASS = 30.0  # Solar masses per body.
RG = G * 2 * MASS / SPEED_OF_LIGHT**2
KM_PER_AU = 149597870.700
SECONDS_PER_YEAR = DAYS_PER_YEAR * 86400
ORBITS = 12
STEPS_PER_ORBIT = 400
IDS = ['compact-a', 'compact-b']


def build_pair(separation_rg):
    r0 = separation_rg * RG
    u = 1 / separation_rg
    eta = .25
    speed = math.sqrt(2 * G * MASS / r0 * (1 - (4 + 2*eta)*u) / (1 - (1 + 3*eta)*u))
    period = 2 * math.pi * r0 / speed
    bodies = tuple(
        InitialBody(key, BodySpec(f'Compact object {letter}', 'star', MASS, None, color=color),
                    (side * r0 / 2, 0.), (0., side * speed / 2))
        for key, letter, side, color in zip(IDS, 'AB', (-1, 1), ('#8ecae6', '#ffb703'))
    )
    dt = period / STEPS_PER_ORBIT
    endpoint = ORBITS * period
    lifetime = peters_coalescence_time(r0, MASS, MASS)
    worlds, rows = [], []
    for radiation in (False, True):
        name = '1PN + radiation reaction' if radiation else 'Conservative 1PN'
        setup = InitialSetup('Detached compact binary', bodies, dt,
                             relativistic=RelativisticPolicy(enabled=True, radiation=radiation))
        system = build_system(setup).system
        samples, events = [], []
        with relativistic_context(setup):
            for step in range(0, ORBITS * STEPS_PER_ORBIT + 1, 10):
                if step:
                    system.step(10)
                t = system.time
                separation = float(np.linalg.norm(system.r[1] - system.r[0]))
                prediction = r0 * (1 - t / lifetime)**.25
                rows.append((name, t * SECONDS_PER_YEAR, separation * KM_PER_AU, prediction * KM_PER_AU))
                samples.append(dict(time=t, dt=dt if step else 0., ids=IDS, r=system.r.tolist(),
                                    v=system.v.tolist(), mass=system.masses.tolist()))
                if step in (0, 6 * STEPS_PER_ORBIT, ORBITS * STEPS_PER_ORBIT):
                    events.append(dict(time=t, kind='separation_checkpoint', bodies=IDS,
                                       message=f'{t * SECONDS_PER_YEAR:.3f} s: separation '
                                               f'{separation * KM_PER_AU:.2f} km '
                                               f'({100 * (separation/r0 - 1):+.5f}% from start).'))
        run = dict(
            status='complete', requested_years=endpoint, time_end=samples[-1]['time'],
            bodies=[dict(id=b.id, name=b.spec.name, kind=b.spec.kind, mass=b.spec.mass, color=b.spec.color)
                    for b in setup.bodies],
            samples=samples, events=events,
            assumptions=[
                'Two nonspinning 30-solar-mass point masses with identical 1PN circular starting states.',
                f'Start at {separation_rg} total GM/c²; fixed Yoshida steps; stop after 12 initial periods.',
                ('Conservative 1PN and dissipative 2.5PN radiation reaction.' if radiation
                 else 'Conservative 1PN only; radiation reaction off.'),
                'No stellar surfaces, horizons, contact, tides, mass transfer, or merger.',
                'Separation is coordinate distance, not an observable inferred from a waveform.',
            ],
        )
        worlds.append(dict(name=name, runs=[run], physics={}))
    return dict(schema=REEL_PLAYBACK_SCHEMA, source_name=f'Detached inspiral ({separation_rg} GM/c²)',
                requested_years=endpoint, dimensions=2, worlds=worlds, composites=[]), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    folder = parser.parse_args().directory
    folder.mkdir(parents=True, exist_ok=True)

    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 4), layout='constrained')
    for distance, ax in zip((60, 120), fig.subplots(1, 2)):
        recording, rows = build_pair(distance)
        stem = folder / f'inspiral-{distance}rg'
        with stem.with_suffix('.sidereel').open('w', encoding='utf-8') as f:
            json.dump(recording, f, allow_nan=False, separators=(',', ':'))
        with stem.with_suffix('.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['reel', 'seconds', 'separation_km', 'peters_circular_estimate_km'])
            writer.writerows(rows)
        initial = rows[0][2]
        for world in recording['worlds']:
            values = [(t, 100 * (r / initial - 1)) for name, t, r, _ in rows if name == world['name']]
            ax.plot(*zip(*values), label=world['name'])
        prediction = [(t, 100 * (r / initial - 1)) for _, t, _, r in rows[:len(rows)//2]]
        ax.plot(*zip(*prediction), '--', color='#444444', label='Leading circular Peters estimate')
        ax.set(xlabel='Simulated seconds', ylabel='Separation change (%)',
               title=f'Start: {distance} GM/c² ({initial:,.0f} km)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(folder / 'separation.png', dpi=160)


if __name__ == '__main__':
    main()
