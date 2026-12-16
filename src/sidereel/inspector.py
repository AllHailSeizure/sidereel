"""Readable, Qt-independent sections built only from recorded run data."""
from dataclasses import dataclass

from .display_names import display_name
from .playback.player import run_label
from .recording import playback_provenance
from .reels import DAYS_PER_YEAR
from .run_events import event_bodies, recorded_events, run_status


@dataclass(frozen=True)
class Row:
    text: str
    tooltip: str = ''
    event_index: int | None = None


@dataclass(frozen=True)
class Section:
    title: str
    rows: tuple[Row, ...]


def label(key):
    return str(key).replace('_', ' ').replace('-', ' ').capitalize()


def format_years(value):
    """Display an event or status time with two decimal places."""
    return f'{float(value):.2f} yr'


def flatten(value, prefix=''):
    """Flatten nested records and sequences without exposing JSON syntax."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from flatten(child, f'{prefix} / {label(key)}' if prefix else label(key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value, 1):
            yield from flatten(child, f'{prefix} / {index}')
    else:
        shown = 'None recorded' if value is None else ('Yes' if value is True else 'No' if value is False else str(value))
        full = f'{prefix}: {shown}'
        if prefix.lower().endswith('setup digest') and len(shown) > 16:
            yield Row(f'{prefix}: {shown[:12]}…', full)
        else:
            yield Row(full)


def sections(run, world_name, variable=None, *, experiment=None, scan=None, reel=False):
    """Return Status, Events, Run, Assumptions and Provenance in display order."""
    start = run.get('time_start', 0)
    end = run.get('time_end', start + run.get('duration_years', 0))
    duration = run.get('duration_years', end - start)
    stored_events = recorded_events(run)
    status = run_status(run, stored_events)
    sandbox = reel or 'conditions' in run
    if sandbox and status == 'complete':
        summary = f'Finished · {duration * DAYS_PER_YEAR:.4g} days'
    elif sandbox and run.get('requested_years') is not None:
        requested_days = run['requested_years'] * DAYS_PER_YEAR
        summary = f'Ended early at day {duration * DAYS_PER_YEAR:.4g} of {requested_days:.4g} · {label(status)}'
    elif status == 'complete':
        summary = f'Finished · {format_years(duration)}'
    else:
        requested = run.get('requested_years')
        target = format_years(requested) if requested is not None else 'unknown yr'
        summary = f'Ended early at {format_years(end)} of {target} · {label(status)}'
    status_rows = [Row(summary)]
    if run.get('reason'):
        status_rows.append(Row(run['reason'].strip()))
    elif status != 'complete':
        status_rows.append(Row('Calculation in progress' if status == 'running' else
                               'Cancelled' if status in ('cancelled', 'canceled') else 'No stop reason recorded'))
    if scan and scan.get('stopped_because') and not run.get('trial_from'):
        reason = scan['stopped_because']
        status_rows.append(Row('Open scan stopped: ' + {'condition': 'watched condition reached',
                                                       'max_runs': 'maximum run count reached'}.get(reason, label(reason))))
    caption_run = dict(run, variable=variable if variable is not None else run.get('variable'))
    events = [Row(event_line(event, world_name, caption_run, experiment, reel=reel),
                  tooltip=(event.get('message') or '') if event.get('kind') == 'scheduled_resize_skipped' else '',
                  event_index=index)
              for index, event in enumerate(stored_events, 1)]
    if sandbox:
        span = f'{start * DAYS_PER_YEAR:.4g}–{end * DAYS_PER_YEAR:.4g} days'
        run_rows = [Row(f'Reel: {world_name}')]
    else:
        span = f'{start:.6g}–{end:.6g} yr'
        run_rows = [Row('World: ' + world_name), Row(run_label(world_name, caption_run, experiment))]
    if run.get('trial_from'):
        run_rows.append(Row(f"Trial from: {run['trial_from']}"))
    run_rows.append(Row(f"Samples: {len(run.get('samples', []))} · Time span: {span}"))
    run_rows.extend(flatten(run.get('solver', {}), 'Solver'))
    provenance = playback_provenance(run)
    if run.get('branch_point'):
        provenance['branch_change'] = run['branch_point']
    return (Section('Status', tuple(status_rows)),
            Section('Events', tuple(events or [Row('No events recorded')])),
            Section('Run', tuple(run_rows)),
            Section('Assumptions', tuple(Row(item) for item in run.get('assumptions') or [])
                    or (Row('None recorded for this run'),)),
            Section('Provenance', tuple(flatten(provenance)) or (Row('None recorded for this run'),)))


def event_line(event, scenario_name, run, experiment=None, *, reel=False):
    """Show the subject, its capture host if recorded, the time and the run."""
    names = {body['id']: body for body in run.get('bodies', [])}
    bodies = event_bodies(event)
    subject = event.get('body_id') or (bodies[0] if bodies else None)
    name = display_name(subject, names) if subject else 'No body recorded'
    if event.get('kind') == 'capture' and len(bodies) > 1 and bodies[1]:
        name = f'{name} captured by {display_name(bodies[1], names)}'
    if event.get('kind') == 'scheduled_resize':
        name = event.get('message') or f'{name} radius changed'
    elif event.get('kind') == 'scheduled_resize_skipped':
        name = f'{name} resize skipped'
    time = f"day {event['time'] * DAYS_PER_YEAR:.4g}" if reel or 'conditions' in run else format_years(event['time'])
    title = scenario_name if reel else run_label(scenario_name, run, experiment)
    return f'{name} • {time} • {title}'
