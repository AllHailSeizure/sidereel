"""Build SideReel's S2-inspired weak-field precession comparison."""

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from sidereel.core import G
from sidereel.initialization import build_system
from sidereel.model import BodySpec, InitialBody, InitialSetup, RelativisticPolicy
from sidereel.reels import REEL_PLAYBACK_SCHEMA
from sidereel.relativity import relativistic_context, schwarzschild_perihelion_advance

MASS = 4_261_000.0
SEMIMAJOR = 1031.3158086
ECCENTRICITY = 0.884649
YEARS = 50.0
DT = 0.002
OUTER = SEMIMAJOR * (1 + ECCENTRICITY)
START_SPEED = math.sqrt(G * MASS * (2 / OUTER - 1 / SEMIMAJOR))
IDS = ['sgr-a', 's2-tracer']
NAMES = ['Newtonian', 'Conservative 1PN']
COLORS = ['#8ecae6', '#ffb703']
TO_ARCMIN = 180 * 60 / math.pi


def _record(setup):
    prepared = build_system(setup)
    system = prepared.system

    def sample(dt):
        return {'time': system.time, 'dt': dt, 'ids': IDS, 'r': system.r.tolist(),
                'v': system.v.tolist(), 'mass': system.masses.tolist()}

    rows = [(0., 0.)]
    samples = [sample(0.)]
    events = [{'time': 0., 'kind': 'apocentre', 'bodies': IDS,
               'message': 'Starting apocentre (farthest point): 0 arcmin.'}]
    prev = system.r[1] - system.r[0]
    rate = 0.
    steps = round(YEARS / setup.dt)
    with relativistic_context(setup):
        for i in range(1, steps + 1):
            system.step()
            current = system.r[1] - system.r[0]
            current_rate = float(np.dot(current, system.v[1] - system.v[0]))
            if rate > 0 >= current_rate:
                fraction = rate / (rate - current_rate)
                x, y = prev + fraction * (current - prev)
                angle = math.atan2(y, x) * TO_ARCMIN
                time = system.time - (1 - fraction) * setup.dt
                rows.append((time, angle))
                events.append({'time': time, 'kind': 'apocentre', 'bodies': IDS,
                               'message': f'Apocentre {len(rows) - 1}: {angle:+.4f} arcmin from start.'})
                samples.append(sample(setup.dt))
            elif i % 10 == 0 or i == steps:
                samples.append(sample(setup.dt))
            prev, rate = current, current_rate

    if len(rows) != 4:
        raise RuntimeError('Expected three complete radial periods plus the starting point.')
    run = {
        'status': 'complete', 'requested_years': YEARS, 'samples': samples, 'events': events,
        'bodies': [{'id': b.id, 'name': b.spec.name, 'kind': b.spec.kind,
                    'mass': b.spec.mass, 'color': b.spec.color} for b in setup.bodies],
        'assumptions': ['Nonspinning point mass and massless tracer in a planar S2-inspired orbit.',
                        'The point mass is displayed as a central body, not a surface or horizon.',
                        'Fixed Yoshida steps; no radiation reaction, collisions, tides or drag.',
                        'Apocentres interpolated between integration steps; times in Julian years.',
                        'Apocentre angle from start: ' + ', '.join(
                            f'orbit {i}: {angle:+.4f} arcmin' for i, (_, angle) in enumerate(rows[1:], 1))],
    }
    return run, rows


def build(step=DT):
    initial = InitialSetup('S2-inspired orbit', (
        InitialBody(IDS[0], BodySpec('Sgr A* point mass', 'star', MASS, None, color='#f1f1f1'),
                    (0., 0.), (0., 0.)),
        InitialBody(IDS[1], BodySpec('S2-like tracer', 'particle', 0., None, color='#86cbf2'),
                    (OUTER, 0.), (0., START_SPEED)),
    ), step)
    setups = [initial, replace(initial, relativistic=RelativisticPolicy(enabled=True, radiation=False))]
    worlds, measurements = [], []
    for name, setup in zip(NAMES, setups):
        run, rows = _record(setup)
        worlds.append({'name': name, 'runs': [run], 'physics': {}})
        measurements.append(rows)
    return {'schema': REEL_PLAYBACK_SCHEMA, 'source_name': 'S2-inspired precession',
            'requested_years': YEARS, 'dimensions': 2, 'worlds': worlds, 'composites': []}, measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path('s2-demo'))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    recording, measurements = build()
    with (args.directory / 's2-precession.sidereel').open('w', encoding='utf-8') as f:
        json.dump(recording, f, allow_nan=False, separators=(',', ':'))
    with (args.directory / 'apocentres.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['reel', 'apocentre', 'years', 'angle_from_start_arcmin'])
        for name, rows in zip(NAMES, measurements):
            writer.writerows((name, i, time, angle) for i, (time, angle) in enumerate(rows))

    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 4.6), layout='constrained')
    ax = fig.subplots()
    theory = schwarzschild_perihelion_advance(SEMIMAJOR, ECCENTRICITY, MASS) * TO_ARCMIN
    ax.plot(range(4), [n * theory for n in range(4)], ':', linewidth=3,
            color='#555555', label=f'Leading Schwarzschild estimate ({theory:.2f}′/orbit)', zorder=3)
    for name, color, rows in zip(NAMES, COLORS, measurements):
        ax.plot(range(len(rows)), [angle for _, angle in rows], 'o-', color=color, label=name)
    ax.set(xticks=range(4), xlabel='Completed radial orbits',
           ylabel='Apocentre direction change (arcmin)', title='S2-inspired orbit: only 1PN changes')
    ax.legend(loc='upper left')
    ax.grid(alpha=.2)
    fig.savefig(args.directory / 'precession.png', dpi=160)


if __name__ == '__main__':
    main()
