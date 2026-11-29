"""Default: play a .sidereel file, or open the player. Explicit flags: offline movie (--export), legacy Matplotlib GUI, or PNG (--output)."""
import argparse
import math
import sys
from pathlib import Path
from .core import make_system, SOLAR_RADIUS_AU
from .data import STARS, PLANETS
from .populations import Population, with_population


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    from .experiment_file import is_experiment_command, main as experiment_main
    if is_experiment_command(arguments):
        return experiment_main(arguments)
    if not arguments or (len(arguments) == 1 and not arguments[0].startswith('-')):
        from .desktop import main as desktop_main
        return desktop_main() if not arguments else desktop_main(arguments)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--export', type=Path, help='Export a recorded .sidereel movie (requires --output)')
    parser.add_argument('--format', choices=('gif', 'mp4'))
    parser.add_argument('--layout', default='auto', help='auto, single, or ROWSxCOLUMNS')
    parser.add_argument('--world', action='append', help='World name; repeat to select panels')
    parser.add_argument('--variable-value', type=float, help='Recorded shared variable value')
    parser.add_argument('--fps', type=float, default=24)
    parser.add_argument('--years-per-frame', type=float, default=.01)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=960)
    parser.add_argument('--star', choices=STARS, default='sun')
    parser.add_argument('--load', type=Path, help='Load a versioned starting setup JSON')
    parser.add_argument('--planet', choices=PLANETS, action='append')
    parser.add_argument('--output', type=Path, help='Output path for --export, or save a still image instead of opening the GUI')
    parser.add_argument('--years', type=float, default=0., help='With --output: evolve before saving the PNG (nonnegative; default 0)')
    parser.add_argument('--sample-stride', type=int, default=10, help='With --output: recording output stride in physics steps (default 10)')
    parser.add_argument('--max-recording-mib', type=int, default=256, help='With --output: in-memory recording budget (default 256 MiB)')
    parser.add_argument('--population', choices=('ring', 'disk', 'belt'))
    parser.add_argument('--count', type=int, default=200, help='Massless particles (1-2000)')
    parser.add_argument('--inner', type=float, default=2., help='Inner population radius in AU from star')
    parser.add_argument('--outer', type=float, help='Outer radius in AU; defaults to inner for rings, 3.5 otherwise')
    parser.add_argument('--seed', type=int, default=0, help='Nonnegative population seed')
    parser.add_argument('--angles', choices=('random', 'even'), default='random')
    args = parser.parse_args(arguments)
    if args.export:
        if not args.output:
            parser.error('--export requires --output')
        from .export import export_movie
        try:
            export_movie(args.export, args.output, format=args.format, layout=args.layout,
                         worlds=args.world, variable_value=args.variable_value, fps=args.fps,
                         years_per_frame=args.years_per_frame, size=(args.width, args.height))
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
        return 0
    recording_only = ('--sample-stride', '--max-recording-mib')
    if not args.output:
        if args.years:
            parser.error('--years applies only with --output; interactive GUIs open in PREP at t=0')
        if any(argument.split('=', 1)[0] in recording_only for argument in arguments):
            parser.error('--sample-stride and --max-recording-mib apply only with --output')
    construction = {'--star', '--planet', '--population', '--count', '--inner', '--outer', '--seed', '--angles'}
    if args.load is not None and any(argument.split('=', 1)[0] in construction for argument in arguments):
        parser.error('--load cannot be combined with explicit body/population construction flags')
    planets = args.planet or ['earth','jupiter']
    import matplotlib
    if args.output:
        matplotlib.use('Agg')
    from .plotting import App, draw_system
    import matplotlib.pyplot as plt
    try:
        if not math.isfinite(args.years) or args.years < 0:
            raise ValueError('--years must be nonnegative')
        population = None
        loaded = None
        if args.load is not None:
            from .persistence import load_setup
            from .initialization import build_system
            loaded = load_setup(args.load)
        if args.population:
            outer = args.outer if args.outer is not None else args.inner if args.population == 'ring' else 3.5
            population = Population(args.population, args.count, args.inner, outer, args.seed, args.angles)
            # Validate before opening a window, as well as on each rebuild.
            with_population(make_system(args.star, planets), population,
                            STARS[args.star].radius*SOLAR_RADIUS_AU)
        if args.output:
            from .initialization import build_system, legacy_setup
            from .recording import Calculation, CalculationRequest
            setup = loaded if loaded is not None else legacy_setup(args.star, planets, population=population)
            prepared = build_system(setup)
            result = None
            if args.years:
                calc = Calculation(setup, CalculationRequest(args.years, args.sample_stride, args.max_recording_mib*1048576))
                while not calc.done:
                    calc.advance(150)
                prepared, result = calc.prepared, calc.result
            fig,ax = plt.subplots(figsize=(9,9))
            scene = draw_system(ax, prepared, result.frames if result else ())
            ax.set_title(setup.name, color='#edf4f7')
            if result:
                detail = result.reason
                if result.status == 'complete':
                    from .stellar_merger import outcome_text
                    detail = outcome_text(prepared) or detail
                scene.result_info.set_text(f'{result.status.upper()} / {result.completed_steps:,} steps\n'
                    f'Requested {result.requested_end_time:.8g} yr / actual {result.actual_end_time:.8g} yr\n'
                    f'Source {result.setup_digest[:12]}\n{detail}')
            args.output.parent.mkdir(parents=True,exist_ok=True)
            fig.savefig(args.output,dpi=150)
            plt.close(fig)
            if result is not None and result.status != 'complete':
                print(f'{result.status}: {result.reason}', file=sys.stderr)
                return 2
        else:
            # Keep callbacks and animation alive until the GUI closes.
            _app = App(args.star,planets, population=population, setup=loaded)
            plt.show()
            return 0
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
