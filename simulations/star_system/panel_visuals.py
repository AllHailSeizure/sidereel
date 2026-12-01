"""Shared offline world-panel visuals, matching the Sun–Jupiter flyby reference."""
from bisect import bisect_right
import math
from types import SimpleNamespace

from matplotlib.patches import Circle, Wedge

from .formation import _sample_energy
from .display_names import display_name

BACKGROUND = '#070d18'
PANEL = '#0b1422'
GRID = '#31485f'
ORBIT = '#1e3048'
AXIS = '#a9bdd0'
TITLE = '#e7eff7'
FOOTER_INK = '#8298b0'
COLORS = {'sun': '#ffd56a', 'jupiter': '#d5aa85', 'visitor': '#7ed0ff'}
GAS_DISK_COLOR = '#3d5a80'
GAS_DISK_ALPHA = .22


def body_color(key, stored, overrides=None, *, name=None):
    """Resolve session view colours by display name, preserving recorded defaults."""
    return (overrides or {}).get(name or display_name(key), COLORS.get(key.lower(), stored))


def body_colors(playback):
    """Ordered union of displayed bodies across all worlds and runs."""
    from .player import _PALETTE, _bodies, _plot_ids
    colors = {}
    for world in playback.get('worlds') or [playback]:
        for run in world['runs']:
            bodies = _bodies(run)
            for number, key in enumerate(_plot_ids(run)):
                body = bodies.get(key, {})
                name = display_name(key, bodies)
                stored = body.get('color') or _PALETTE[number % len(_PALETTE)]
                colors.setdefault(name, body_color(key, stored))
    return colors


def body_dot(ax, key, body, overrides=None):
    role = key.lower()
    size = {'sun': 120, 'jupiter': 64, 'visitor': 36}.get(
        role, 8 if body.get('kind') == 'particle' else 16)
    color = body_color(key, body.get('color') or '#80cfcb', overrides,
                       name=display_name(key, {key: body}))
    dot = ax.scatter([], [], s=size, color=color, linewidths=.4, zorder=5)
    dot.set_gid('body:' + key)
    return dot


def gas_disk_bounds(run):
    """Return the recorded radial limits in AU, or the legacy limits for enabled drag."""
    disk = run.get('gas_disk')
    if isinstance(disk, dict):
        inner, outer = disk.get('inner_au'), disk.get('outer_au')
        if all(type(radius) in (int, float) and math.isfinite(radius) for radius in (inner, outer)) and 0 <= inner < outer:
            return inner, outer
    physics = run.get('physics') or {}
    if physics.get('gas_dust_drag'):
        from .gas_dust import DISK_INNER, DISK_OUTER, GIANT_DISK_INNER, GIANT_DISK_OUTER
        if physics.get('gas_disk_model') == 'annular':
            return DISK_INNER, DISK_OUTER
        return GIANT_DISK_INNER, GIANT_DISK_OUTER
    return None


class PanelVisuals:
    """Retain decorations so movie frames only update their positions and badge."""

    def __init__(self, ax, run):
        self.run = run
        ax.set_facecolor(PANEL)
        self.orbit = Circle((0, 0), 5.204, fill=False, linestyle=':', linewidth=.7,
                            edgecolor=ORBIT, zorder=1, gid='jupiter-orbit')
        ax.add_patch(self.orbit)
        self.disk = None
        bounds = gas_disk_bounds(run)
        if bounds is not None:
            inner, outer = bounds
            disk = run.get('gas_disk')
            primary = disk.get('primary_id') if isinstance(disk, dict) else None
            self.disk_primary = primary or next(
                (body['id'] for body in run.get('bodies', []) if body.get('kind') == 'star'), None)
            self.disk = Wedge((0, 0), outer, 0, 360, width=outer - inner, facecolor=GAS_DISK_COLOR,
                              edgecolor='none', alpha=GAS_DISK_ALPHA, zorder=0, gid='gas-disk')
            ax.add_patch(self.disk)
        self.glow = ax.scatter([], [], s=420, color='#ffb703', alpha=.18,
                               linewidths=0, zorder=4, gid='sun-glow')
        self.badge = ax.text(.03, .96, '', transform=ax.transAxes, fontsize=9,
                             fontweight='bold', va='top', zorder=10, gid='binding-state',
                             bbox=dict(boxstyle='round,pad=0.25', facecolor='#1E1A17',
                                       linewidth=.8, alpha=.88))

    def update(self, time, positions):
        sun = next((p for key, p in positions.items() if key.lower() == 'sun'), None)
        self.glow.set_offsets([sun] if sun is not None else [[float('nan'), float('nan')]])
        center = tuple(sun) if sun is not None else (0, 0)
        self.orbit.center = center
        if self.disk is not None:
            primary = positions.get(self.disk_primary, center)
            self.disk.set_center(tuple(primary))
        label = binding_state(self.run, time)
        color = '#90be6d' if label == 'Bound' else '#9aafc4'
        self.badge.set_text(label)
        self.badge.set_color(color)
        self.badge.get_bbox_patch().set_edgecolor(color)


def binding_state(run, time):
    """Use the reference's instantaneous two-body energy, in all recorded dimensions."""
    samples = run['samples']
    index = max(0, bisect_right([s['time'] for s in samples], time) - 1)
    sample = samples[index]
    ids = [key.lower() for key in sample['ids']]
    if 'visitor' not in ids:
        merged = any(e.get('time', 0) <= time and
                     'visitor' in [key.lower() for key in e.get('parent_ids', [])] and
                     e.get('kind') in ('merge', 'merger', 'collision', 'absorption')
                     for e in run.get('events', []))
        return 'Merged' if merged else 'Unbound'
    metadata = {b['id'].lower(): b for b in run.get('bodies', [])}
    bodies = []
    for i, key in enumerate(ids):
        if key not in ('sun', 'visitor'):
            continue
        if not sample.get('v') or not sample.get('mass'):
            return 'Unbound'
        r, v = sample['r'][i], sample['v'][i]
        if index + 1 < len(samples):
            right = samples[index + 1]
            matching = next((j for j, k in enumerate(right['ids']) if k.lower() == key), None)
            if matching is not None and right.get('v') and time >= sample['time']:
                fraction = (time - sample['time']) / (right['time'] - sample['time'])
                r = [a + fraction * (b - a) for a, b in zip(r, right['r'][matching])]
                v = [a + fraction * (b - a) for a, b in zip(v, right['v'][matching])]
        bodies.append(SimpleNamespace(id=key, r=r, v=v,
                                      mass=sample['mass'][i] or metadata.get(key, {}).get('mass', 0)))
    if len(bodies) != 2 or bodies[0].r == bodies[1].r:
        return 'Unbound'
    energy, _ = _sample_energy(SimpleNamespace(bodies=bodies), 'sun', 'visitor')
    return 'Bound' if energy is not None and energy < 0 else 'Unbound'
