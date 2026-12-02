"""Resolve presentation names without changing body identifiers."""
from collections.abc import Mapping

from .data import CATALOG


def display_name(body_id, bodies=None):
    """Use an authored/recorded name, then the catalog, then the original id."""
    body = (bodies or {}).get(body_id)
    name = body.get('name') if isinstance(body, Mapping) else getattr(body, 'name', None)
    return name or getattr(CATALOG.get(body_id), 'name', None) or body_id


def system_names(state):
    """Display names for a prepared system or recorded state frame."""
    bodies = dict(zip(state.body_ids, getattr(state, 'body_specs', ())))
    return {key: display_name(key, bodies) for key in state.body_ids}
