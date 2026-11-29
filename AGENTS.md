# AGENTS.md

## Design principles

The run (the `.sidereel` file) is the entire scope of the experiment: every world in it.

The Inspector summarises the whole run: bodies, colours, events and outcomes from every world, not just the worlds on screen.

Viewports are only how you look at individual worlds, and how many you see is limited by screen size. Nothing outside rendering should depend on which worlds are visible.

Any list, legend, summary, or export metadata must draw from all worlds in the run. A body that only exists in an off-screen world still appears.
