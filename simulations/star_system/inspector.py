"""Readable, Qt-independent sections built only from recorded run data."""
from dataclasses import dataclass

from .display_names import display_name
from .player import run_label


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


def recorded_events(run):
    events = list(run.get('formation_events') or []) + list(run.get('events') or [])
    if run.get('branch_point'):
        events.append(dict(run['branch_point'], kind='branch', message='Disclosed branch change'))
    return sorted(events, key=lambda event: event['time'])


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


def sections(run, world_name, variable=None, *, experiment=None, scan=None):
    """Return Status, Events, Run, Assumptions and Provenance in display order."""
    start = run.get('time_start', 0)
    end = run.get('time_end', start + run.get('duration_years', 0))
    duration = run.get('duration_years', end - start)
    status = run.get('status', 'incomplete')
    if status == 'complete':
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
    if scan and scan.get('stopped_because'):
        reason = scan['stopped_because']
        status_rows.append(Row('Open scan stopped: ' + {'condition': 'watched condition reached',
                                                       'max_runs': 'maximum run count reached'}.get(reason, label(reason))))
    caption_run = dict(run, variable=variable if variable is not None else run.get('variable'))
    events = [Row(event_line(event, world_name, caption_run, experiment), event_index=index)
              for index, event in enumerate(recorded_events(run), 1)]
    run_rows = [Row('World: ' + world_name), Row(run_label(world_name, caption_run, experiment)),
                Row(f"Samples: {len(run.get('samples', []))} · Time span: {start:.6g}–{end:.6g} yr")]
    run_rows.extend(flatten(run.get('solver', {}), 'Solver'))
    provenance = dict(run.get('provenance') or {})
    for key in ('setup_digest', 'solver_build'):
        if key not in provenance and key in run:
            provenance[key] = run[key]
    if run.get('branch_point'):
        provenance['branch_change'] = run['branch_point']
    return (Section('Status', tuple(status_rows)),
            Section('Events', tuple(events or [Row('No events recorded')])),
            Section('Run', tuple(run_rows)),
            Section('Assumptions', tuple(Row(item) for item in run.get('assumptions') or [])
                    or (Row('None recorded for this run'),)),
            Section('Provenance', tuple(flatten(provenance)) or (Row('None recorded for this run'),)))


def event_line(event, scenario_name, run, experiment=None):
    """Show the subject, its capture host if recorded, the time and the run."""
    names = {body['id']: body for body in run.get('bodies', [])}
    bodies = event.get('bodies') or event.get('parent_ids') or []
    subject = event.get('body_id') or (bodies[0] if bodies else None)
    name = display_name(subject, names) if subject else 'No body recorded'
    if event.get('kind') == 'capture' and len(bodies) > 1 and bodies[1]:
        name = f'{name} captured by {display_name(bodies[1], names)}'
    return f"{name} • {format_years(event['time'])} • {run_label(scenario_name, run, experiment)}"
