"""Resolve event outcomes from the event records stored in playback files."""

MERGER_KINDS = frozenset(('merge', 'merger', 'stellar_merger'))
CONTACT_OUTCOMES = MERGER_KINDS | {'stop', 'graze', 'fragment', 'absorption', 'unmodeled', 'ignored'}


def event_bodies(event):
    body_id = event.get('body_id')
    return event.get('parent_ids') or event.get('bodies') or ((body_id,) if body_id else ())


def event_kind(event):
    kind = event.get('kind', 'event')
    if kind == 'collision' and event_bodies(event):
        # Legacy watch-only files record the specific outcome in the solver message.
        message = event.get('message') or ''
        if message.startswith('Stop on contact:'):
            return 'stop'
        if message.startswith(('Merge (', 'Modeled stellar merger at ')):
            return 'merger'
    return kind


def iter_run_events(run):
    for field in ('formation_events', 'collision_events', 'events'):
        yield from run.get(field) or ()


def _occurrence(event):
    return event['time'], frozenset(event_bodies(event)), event.get('message', '')


def recorded_events(run):
    """Prefer native events over equivalent watch projections of the same occurrence."""
    events = list(iter_run_events(run))
    specific_contacts = {_occurrence(event) for event in events if event.get('kind') in CONTACT_OUTCOMES}
    if run.get('branch_point'):
        events.append(dict(run['branch_point'], kind='branch', message='Disclosed branch change'))

    recorded = []
    seen = set()
    for event in events:
        kind = event.get('kind')
        occurrence = _occurrence(event)
        if kind == 'reserve' or (kind == 'collision' and occurrence in specific_contacts):
            continue
        # Before contact stops were typed, a numerical halt could be written as
        # a watch collision with no participants. Its reason is in the status.
        if (kind == 'collision' and not event_bodies(event) and run.get('status') == 'halted'
                and event.get('message') == run.get('reason')):
            continue
        identity = ('merger' if kind in MERGER_KINDS else kind, occurrence)
        if identity not in seen:
            recorded.append(event)
            seen.add(identity)
    return sorted(recorded, key=lambda event: event['time'])


def run_status(run, events):
    """Read the terminal status, including legacy contact stops labelled halted."""
    status = run.get('status', 'incomplete')
    reason = run.get('reason')
    if status == 'halted' and reason and any(
            event_kind(event) == 'stop' and event_bodies(event)
            and event['time'] == run.get('time_end') and event.get('message') == reason for event in events):
        return 'stopped'
    return status
