# Compare worlds in one experiment

A world contains named catalog or custom bodies and physics modules. One experiment
controls every world. Create the layout with `sidereel --new experiment.json`,
edit it, then run `sidereel --build experiment.json` and open
`sidereel experiment.sidereel`.

```json
{
  "schema": "sidereel-experiment-v1",
  "dimensions": 2,
  "worlds": [
    {
      "name": "Gravity",
      "bodies": {"catalog": ["sun", "earth"], "new": null},
      "physics": {"collision": null, "tides": false, "gas_dust_drag": false}
    },
    {
      "name": "With Jupiter and tides",
      "bodies": {"catalog": ["sun", "earth", "jupiter"], "new": null},
      "physics": {"collision": null, "tides": true, "gas_dust_drag": false}
    }
  ],
  "experiment": {
    "independent_variable": {
      "parameter": "speed", "body": "earth", "start": 1, "stop": 2, "step": 0.5
    },
    "fixed_duration": {"years": 1},
    "open_scan": null,
    "watch_for": ["collision", "capture", "merger", "escape"]
  }
}
```

World names must be nonempty and unique. Dimensions apply to every world. Bodies
and modules retain the existing catalog and physics validation. The variable body must exist in every world. A failed build
names the missing body and the world. Exactly one `experiment` object belongs
outside `worlds`; a world cannot override it.

Shared catalog bodies use identical initial positions and velocities for each
variable value. Catalog pair placements are resolved once in a star-relative
frame, with each planet on its catalog circular orbit's initial ray and each
star at rest at the origin. For a catalog body shared by worlds with different
stars, its first world's placement is used throughout. Three-dimensional states
use the existing preset inclination. Adding a body never recenters the other
bodies or corrects their momentum.

A `bodies` list can mix catalog keys and custom objects:

```json
"bodies": [
  "sun", "jupiter",
  {
    "id": "visitor", "name": "Visitor", "kind": "planet",
    "mass": 0.000001, "radius": 0.05, "color": "#c9b28d",
    "r": [7.404, 0.4943772132704153, 0.1248646106748358],
    "v": [-2.8, 2.1539093277063124, 0.08776027637626287]
  }
]
```

Custom objects require `id`, `name`, `mass` (solar masses), `radius` (AU),
`r` (position in AU), and `v` (velocity in AU per Julian year). Both vectors
must contain exactly `dimensions` finite numbers. IDs and names must be
nonempty strings. IDs must be unique within a world and cannot use any catalog
key. Unknown and missing fields are errors. Optional `kind` defaults to
`planet` and accepts `star`, `planet`, `moon`, `asteroid`, or `particle`.
Mass and radius must be finite and positive for massive bodies. For a test
particle, use `"kind": "particle"`, `"mass": 0`, and `"radius": null` for a
point tracer. A particle may also specify a positive radius. Test particles run
on the calculation path, including collision-only comparisons. Formation
requires massive bodies in every world. Optional `color` is a matplotlib color
string or null. Each world requires one placed catalog star. Custom stars can
be companions with explicit states. A catalog star with only custom companions
is also supported.

The existing object form, `"bodies": {"catalog": ["sun"], "new": [...]}`,
accepts the same custom objects in `new`; null continues to mean none. Saved
experiment metadata uses this object form.

To use a catalog body that has no automatic placement, reference its key and
provide a distinct instance ID and explicit state. For example, add this entry
to a planar experiment's body list alongside `"sun"` and `"saturn"`:

```json
{"id": "icy_visitor", "catalog": "enceladus", "reference_id": "saturn", "r": [0.00159, 0.0], "v": [0.0, 2.66]}
```

The vectors are illustrative and do not reconstruct Enceladus's actual orbit.
The catalog supplies its physical properties, not a host or initial orbit.
For moons, supply an existing planet's ID as `reference_id` and give the
position and velocity relative to that planet. Other catalog bodies use
star-relative vectors. Units are AU and AU per Julian year. To place multiple
instances of one definition, give each instance a different non-catalog ID.
To vary mass, use a mass sweep. Distance and speed sweeps still require
star-relative placement.

The [bundled physical catalog](../src/sidereel/catalog-sources.json) includes
33 additional moons across Mars, Jupiter, Saturn, Uranus, Neptune, and Pluto.
Their gravitational parameters and mean radii come from
[JPL's satellite tables](https://ssd.jpl.nasa.gov/sats/phys_par/). Mass is
the ratio of the moon's GM to [the DE440 solar GM](https://ssd.jpl.nasa.gov/astro_par.html);
radius is converted from km to AU. The catalog retains reported uncertainties in
the original units. This expansion leaves out rows without a positive mass
estimate better constrained than its reported one-sigma uncertainty.
Automatic circular placements and existing presets are unchanged.

The catalogue also includes Eris, Haumea, and Makemake, four named main-belt
asteroids, ten exoplanets, and four additional stars. For the new records, each
property lists its source and published uncertainty when available. Dwarf
planet masses come from [JPL's compilation](https://ssd.jpl.nasa.gov/planets/phys_par.html);
newer occultation radii are used for Eris and Haumea. Asteroid sizes use
volume-equivalent diameters from the [VLT/SPHERE survey](https://doi.org/10.1051/0004-6361/202141781).
Exoplanet conversions use [IAU nominal radii and GM ratios](https://www.iau.org/static/resolutions/IAU2015_English.pdf).
An exoplanet's transit radius is treated as spherical; it is not a surface map.

A catalog star with known mass and radius can be the primary. When the star
isn't in the legacy circular-orbit list, give every companion an explicit state.
For an example, build `sidereel-cli --build experiments/trappist-1.json`.
It places all seven TRAPPIST-1 planets on initially circular, coplanar orbits
at the semimajor axes reported by [Agol et al.](https://doi.org/10.3847/PSJ/ABD022),
with illustrative phases. This short sandbox run is not an ephemeris,
a reconstruction of the resonant system, or a test of its long-term stability.

Custom states use the catalog star-relative frame: the primary is at rest at
the origin. In 3D the catalog orbits have the preset inclination; custom `r` and
`v` are already in those axes and receive no extra rotation. Adding a custom
body never recenters or changes another body's momentum. Single-world files
with custom bodies also place their catalog primary at rest at the origin;
legacy single-world files without custom bodies keep their original placement.
A custom ID shared by worlds must have an identical definition (including name,
kind, radius, color, and state) wherever it appears. It may be absent from other
worlds unless it is the independent variable's target. A variable target must
exist in every world. Mass sweeps target massive bodies and keep their vectors
fixed. Distance and speed use the existing star-relative distance and velocity
scaling.

Build the four-world example with
`sidereel --build experiments/flyby-worlds.json`. It sweeps Visitor mass from
50% to 150% in 10% steps for two years, comparing Base flyby, + Tides,
+ Gas drag, and + Saturn. The visitor radius of 0.05 AU is a disclosed drag
cross-section, not a rocky surface. The drag world uses
`"gas_dust_drag": {"enabled": true, "disk": "giant"}` to select the existing
Jupiter-orbit disk from 4.2 to 6.4 AU. Boolean/null drag settings keep the
default `annular` disk from 0.8 to 2.4 AU. The home catalog lists this file
alongside other examples.

Each member initializes its disk with the selected primary's mass and keeps
that point-mass potential fixed as the disk follows the primary's position.
The playback member's `gas_disk` record stores its model, radial bounds,
primary ID, potential mass in solar masses, and sound speed.

Solver selection applies to the whole file. If any world needs the formation
path (drag, supported close-pass tides, or body detail), every world uses it.
Multi-world formation builds use adaptive stepping, including when the shared
`adaptive` setting is false. Otherwise every world uses the Yoshida path and
the shared step setting. The selected path applies the same contact handling
to every world; declared collision modules still select their contact outcome.
With no collision module, formation stops on contact. Physics modules remain
opt-in per world. Single-world files retain their original solver and step
settings. Each run's `solver` record discloses `path`, `adaptive`, and
`collision_mode`; each world's physics report also describes the effective settings.

The output holds every world and every variable value together. An open scan
stops when any world reaches the requested condition, or the shared run limit
is reached. Every world records that final value. Collision, capture, merger,
and escape events are recorded for world summaries even if omitted from
`watch_for`. As elsewhere, these are events detected by the selected physics
modules and recorded trajectory checks.

The player opens a grid of up to four worlds. The run slider chooses one
variable value for all panels; transport and speed controls share one clock.
A world that ends early holds its last recorded state while the others finish.
Each compact header centers the world's name, an independent **Fit/Inner/Outer** scale
(auto-fit / ±2 / ±35 AU), **⇄** to swap any world or recorded branch into that panel,
and **⛶** to expand it. Press **⛶** again or **Esc** to return. Clicking a header focuses that world’s playback controls. The **Inspector** covers
every world in the loaded playback file, including worlds outside the 2×2 grid;
event rows are labelled with their world.
All worlds, including those beyond the first four, are available through **⇄**.

**View > World list** (**Ctrl+L**) toggles the event-summary list. Double-click a
list entry to inspect it full screen. World assignment uses the header swap menu.
**View > Sweep** (the default) and **Overlay** are mutually exclusive.
**View > Distance** applies to all panels: **Graph** shows AU gridlines and labelled
axes; **Labels** (default) shows AU ticks and `x (AU)` / `y (AU)` labels without
gridlines; **Off** hides grid, ticks and axis labels. **View > View settings...**
contains speed/reset settings and the overlay observable.
Playback progress sits beside Play/Pause and one elapsed/total time display;
the variable-labelled run slider stays below it. **View > Jump to event** lists
the focused run’s events with times and is disabled when none are recorded.
Every panel starts on Fit, preserving the old Sweep auto-fit framing of the
trajectories. The header cycles Fit → Inner → Outer → Fit independently per
panel and keeps its state when switching runs. Overlay is unchanged.
Where an explicit base mass is recorded, values are shown as percentages of it;
otherwise the recorded units are used.

Body history and parcel ancestry are available in View settings only while a
single world is full screen. Panel views never draw ancestry rings. Branches
share the panel clock and hold their end state when their recording finishes.
Full end-of-run notes are available in the panel tooltip and Inspector.
The player reads finished samples and never calls the integrator.

Old experiment JSON with top-level `bodies` and `physics` still builds as a
single world with its original placement. Old playback files still load. New
multi-world playback documents use `sidereel-playback-v2`, with a `worlds` list
containing each world's `name`, physics report, and runs. Each world's runs have
the same variable sequence. The top-level `runs` and physics report mirror the
first world for existing single-world inspection helpers. Readers accept both
playback layouts.

World panels form a near-square 2×2 grid with transport and run controls below.
Plot faces are space navy (`#0b1422`, surrounded by `#070d18`), also in movies.
The window remains `#1E1A17`. A separate camera-brown (`#2E2722`) Inspector
column on the right has no title. Tabs cover Captures, Collisions, Close
encounters, Escapes, Run errors and other recorded event categories. Status
keeps the status summary, Run, Assumptions and Provenance; event links seek
the shared playback clock.

### A scheduled radius change in Sandbox

In a Sandbox reel, add **Scheduled Radius Change**, select a body, and set
the event time in days and the new radius in AU. Keep a reel without that
condition as the matched control. JSON Sandbox files use, for example:

```json
{"kind": "resize", "body": "sun", "at_years": 0.25, "radius_au": 0.01}
```

The size changes at the specified instant, without moving the body or changing
its mass, velocity, or spin angular momentum. Enabled tides use the new size
when their other inputs support tidal coupling. The Inspector labels the
change and lets you jump to it. The renderer does not animate changing body
size. If the larger surface would overlap another massive body or engulf a
tracer, the resize is skipped and recorded. This is a controlled step change,
not a gradual stellar evolution or engulfment model.
