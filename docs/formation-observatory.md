# Inspecting recorded formation runs

Open a calculated `.sidereel` file with `sidereel path/to/run.sidereel` or the
player's Open playback file button. Sweep is the default. All plots use the xy projection, including recordings with z coordinates.
The player reads stored samples; it never advances the calculation.

Use the playback progress slider beside Play/Pause to move in either direction,
including separate recorded states at an identical event time. **View > Jump to event**
pauses at an event’s recorded time and shows its details; the submenu is disabled
when the focused run has no events. Use the progress slider to inspect both
sides of a contact. The shared display shows elapsed / total simulated years. The Inspector below the plot shows
assumptions, provenance and end-of-run notes; its details scroll. A collision is an event, and
does not change a complete recording into an incomplete one.

Expand a single world with **⛶**, then choose a body in View settings to see its parcel contributions in solar masses. White rings mark
the earlier bodies carrying a survivor's parcels. For a removed body, Body history
lists its recorded existence and the following absent state. Its removal event
and recorded status remain inspectable. Old files without parcel data explicitly
show “not recorded”; no ancestry amounts are inferred.

Use the panel header **⇄** menu to put each recorded branch into a synced panel.
The separate Left/Right comparison row is gone. Each panel uses the latest stored
sample at or before the shared playhead, holding its final state after it ends,
without interpolation. Click a panel header to focus its **Inspector**: assumptions,
provenance, checkpoint id, disclosed changes, and the stored before/after branch
states remain available there. **⛶** expands a world; **Esc** returns to panels.
Body history and parcel rings are available only for a single full-screen world.

For already calculated prototype branches, headless code can package the two
histories into the same playback format:

```python
import json
from pathlib import Path
from simulations.star_system.observatory import formation_playback

# left and right are already calculated FormationExperiment instances.
Path('branches.sidereel').write_text(json.dumps(formation_playback(left, right)))
```

The ordinary experiment builder also preserves formation inspection data. Optional
run fields `assumptions`, `provenance`, `formation_events`, and `removed_bodies`
and `branch_point` retain the prototype's disclosed metadata. Each formation sample adds a
`contributions` mapping from body id to parcel id/mass records. These additions
preserve compatibility with existing playback documents; `events` keeps its
existing watch-filtered meaning while `formation_events` retains all formation
outcomes, including events outside the watch filter. No physics changes are needed.

Formation runs record the configured macro step ceiling in `dt_max`. Each sample
stores the accepted macro timestep in `dt`, with zero for the opening and branch
states. Both sides of a contact carry the enclosing macro timestep, including a
step shortened by stop on contact. The final accepted state is retained even when
it falls between output strides. Checkpoints from before per-sample timesteps
were stored use the ceiling when exporting those older samples.
