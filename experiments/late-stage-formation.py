"""Build the SideReel #179 demo: python experiments/late-stage-formation.py [output]."""

import argparse
import json
from pathlib import Path

from sidereel.formation import FormationExperiment, VelocityChange, make_late_stage_setup
from sidereel.observatory import formation_run
from sidereel.reels import REEL_PLAYBACK_SCHEMA

SEED = 48
DURATION_YEARS = 1.0
STEP_YEARS = 0.025
CHANGE = VelocityChange('embryo-009', (1.0, 0.0),
                        'At year 0, add 1 AU/year to the x velocity of Embryo 9 only.')


def build_demo(*, step=STEP_YEARS):
    """Compare late-stage embryo assembly from one checkpoint, not planet birth from dust."""
    setup = make_late_stage_setup(count=80, seed=SEED, dt=step, radii='encounter')
    control = FormationExperiment(setup, ejection_radius=8.0, sample_stride=1, seed=SEED)
    changed = control.branch(CHANGE)
    worlds = []
    for name, experiment in [('Control', control), ('Embryo 9: +1 AU/yr in x', changed)]:
        experiment.integrate(DURATION_YEARS, finish=True)
        if experiment.status != 'complete':
            raise RuntimeError(f'{name}: {experiment.status}: {experiment.reason}')
        worlds.append({'name': name, 'runs': [formation_run(experiment)], 'physics': {}})
    return {
        'schema': REEL_PLAYBACK_SCHEMA,
        'source_name': 'Late-stage embryo assembly',
        'dimensions': 2,
        'requested_years': DURATION_YEARS,
        'worlds': worlds,
        'composites': [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path, default=Path('late-stage-formation.sidereel'))
    args = parser.parse_args()
    with args.output.open('w', encoding='utf-8') as stream:
        json.dump(build_demo(), stream, allow_nan=False, separators=(',', ':'))
        stream.write('\n')


if __name__ == '__main__':
    main()
