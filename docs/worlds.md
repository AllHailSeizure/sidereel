# Compare worlds in one experiment

A world contains a named set of catalog bodies and physics modules. One experiment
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
and modules retain the existing catalog and physics validation; custom bodies
remain reserved. The variable body must exist in every world. A failed build
names the missing body and the world. Exactly one `experiment` object belongs
outside `worlds`; a world cannot override it.

Shared catalog bodies use identical initial positions and velocities for each
variable value. Catalog pair placements are resolved once in a star-relative
frame, with each planet on its catalog circular orbit's initial ray and each
star at rest at the origin. For a catalog body shared by worlds with different
stars, its first world's placement is used throughout. Three-dimensional states
use the existing preset inclination. Adding a body never recenters the other
bodies or corrects their momentum.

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
Use each panel's **Full screen** button to expand it. **World panels**,
**Full screen world**, and **World list** link all three views. In the list,
select a world, choose a panel slot, and press **Add / swap world into panel**.
The same controls are available above the grid. Choose **Empty panel** to
remove a panel. The list includes all worlds and summarizes collisions,
captures, mergers, and escapes for the selected variable value.

Live view, overlays, and inner/outer views remain available within each world.
The body, event, ancestry, and recorded-state controls inspect the selected
world. Sweep overlays compare that world's variable values. Branched-run
comparisons still compare recordings within one world; worlds describe separate
body sets and physics rules. The player reads finished samples and never calls
the integrator.

Old experiment JSON with top-level `bodies` and `physics` still builds as a
single world with its original placement. Old playback files still load. New
multi-world playback documents use `sidereel-playback-v2`, with a `worlds` list
containing each world's `name`, physics report, and runs. Each world's runs have
the same variable sequence. The top-level `runs` and physics report mirror the
first world for existing single-world inspection helpers. Readers accept both
playback layouts.
