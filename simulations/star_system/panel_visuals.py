"""Shared offline world-panel visuals, matching the Sun–Jupiter flyby reference."""
from bisect import bisect_right
from types import SimpleNamespace

from matplotlib.patches import Circle, Wedge

from .formation import _sample_energy

BACKGROUND = '#1E1A17'
PANEL = '#1E1A17'
GRID = '#7A6E62'
ORBIT = '#8C7B68'
AXIS = '#C9B89A'
TITLE = '#F2E6CF'
FOOTER_INK = '#B8A890'
COLORS = {'sun': '#ffd56a', 'jupiter': '#d5aa85', 'visitor': '#7ed0ff'}
FOOTER = 'Gold Sun · Tan Jupiter · Cyan visitor · Shaded ring is the giant-orbit gas disk'


def body_color(key, stored):
    return COLORS.get(key.lower(), stored)


def body_dot(ax, key, body):
    role = key.lower()
    size = {'sun': 120, 'jupiter': 64, 'visitor': 36}.get(
        role, 8 if body.get('kind') == 'particle' else 16)
    dot = ax.scatter([], [], s=size, color=body_color(key, body.get('color') or '#80cfcb'),
                     linewidths=.4, zorder=5)
    dot.set_gid('body:' + key)
    return dot


class PanelVisuals:
    """Retain decorations so movie frames only update their positions and badge."""

    def __init__(self, ax, run):
        self.run = run
        ax.set_facecolor(PANEL)
        self.orbit = Circle((0, 0), 5.204, fill=False, linestyle=':', linewidth=.7,
                            edgecolor=ORBIT, zorder=1, gid='jupiter-orbit')
        ax.add_patch(self.orbit)
        self.disk = None
        if run.get('physics', {}).get('gas_dust_drag', False):
            self.disk = Wedge((0, 0), 6.4, 0, 360, width=2.2, facecolor='#3d5a80',
                              edgecolor='none', alpha=.22, zorder=0, gid='gas-disk')
            ax.add_patch(self.disk)
        self.glow = ax.scatter([], [], s=420, color='#ffb703', alpha=.18,
                               linewidths=0, zorder=4, gid='sun-glow')
        self.badge = ax.text(.03, .96, '', transform=ax.transAxes, fontsize=9,
                             fontweight='bold', va='top', zorder=10, gid='binding-state',
                             bbox=dict(boxstyle='round,pad=0.25', facecolor=BACKGROUND,
                                       linewidth=.8, alpha=.88))

    def update(self, time, positions):
        sun = next((p for key, p in positions.items() if key.lower() == 'sun'), None)
        self.glow.set_offsets([sun] if sun is not None else [[float('nan'), float('nan')]])
        center = tuple(sun) if sun is not None else (0, 0)
        self.orbit.center = center
        if self.disk is not None:
            self.disk.set_center(center)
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
