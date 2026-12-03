"""Ordered groups of recorded reels and their saved playback metadata."""

REEL_PLAYBACK_SCHEMA = 'sidereel-playback-v3'
DAYS_PER_YEAR = 365.25


def validate_composites(worlds, composites):
    if not isinstance(composites, list):
        raise ValueError('Composites must be a list.')
    reel_names = {world['name'] for world in worlds}
    names = set(reel_names)
    for composite in composites:
        if not isinstance(composite, dict) or set(composite) != {'name', 'reels'}:
            raise ValueError('Each composite needs a name and an ordered list of reels.')
        name, reels = composite['name'], composite['reels']
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError('Composite names must be nonempty and distinct from reel and composite names.')
        if not isinstance(reels, list) or not reels or any(
                not isinstance(reel, str) or reel not in reel_names for reel in reels):
            raise ValueError(f'Composite {name!r} must reference at least one recorded reel.')
        names.add(name)


def reel_sequences(worlds, composites):
    """Return composites followed by the individual reels, with shared recording objects."""
    by_name = {world['name']: world for world in worlds}
    groups = []
    for composite in composites:
        members = [by_name[name] for name in composite['reels']]
        groups.append(dict(name=composite['name'], members=members,
                           runs=[member['runs'][0] for member in members], physics={}))
    return groups + list(worlds)


def default_sequences(sequences, limit=4):
    grouped = {member['name'] for sequence in sequences for member in sequence.get('members', ())}
    return [index for index, sequence in enumerate(sequences) if sequence['name'] not in grouped][:limit]
