# Draft an experiment from plain language

An assistant can draft a normal JSON setup without being part of Sidereel.
Give it the [world format](worlds.md), an example, and an explicit comparison.
Review the file before running it. Use the same builder and player as for a
hand-written experiment; a successful build checks the setup, not your intent.

## A two-world Jupiter flyby

> Starting with the tidal-flyby mass sweep example, keep the Sun, Jupiter and
> Visitor definitions and initial vectors identical in both worlds. Sweep the
> Visitor through 50%, 100% and 150% of its one-millionth-solar-mass base mass
> in each world. Change only close-pass tides between worlds. Keep the shared
> duration at 0.006 Julian years. Return the setup JSON and summarize what
> varies, what stays fixed, and the model's limits.

Build the [example setup](../experiments/tidal-flyby-mass-sweep.json) and open
the recording:

```sh
sidereel-cli --build experiments/tidal-flyby-mass-sweep.json
sidereel-cli experiments/tidal-flyby-mass-sweep.sidereel
```

- The sweep is in **absolute solar masses**: `5e-7`, `1e-6`, `1.5e-6`.
  The same `visitor` definition appears in both worlds; only the shared sweep
  changes its mass. Its synthetic radius (0.0003 AU) stays fixed.
- Custom position and velocity are **relative to the Sun**, in AU and AU per
  Julian year. The vectors start the visitor on an illustrative close approach
  with a nominal Jupiter-relative pericenter of 0.0025 AU. They are not an
  observed trajectory, and the same vectors are used for all masses.
- Both worlds use the adaptive formation solver with stop on contact. Only
  `physics.tides` changes between worlds. The toggle is for the model's
  close-pass energy kick, not the separate lasting-tides model.
- In the player, the mass slider changes both panels together. Focus the
  tides-on panel and use **View > Jump to event** to inspect the first tide
  event (the first Jupiter entry in the 150% trial). This encounter takes hours,
  so the current year-only menu rounds its time to 0.00 yr. The model reports
  a tide kick and eventual contact at each mass;
  the paired controls fly past. A capture event here is temporary binding,
  not permanent capture or evidence of real-world tidal efficiency.

The builder rejects invalid keys, missing sweep targets and incompatible
shared body definitions. It cannot know whether a valid mass sweep targets
the body you intended or whether a valid vector uses the right physical frame.
Check the target ID, units, paired initial conditions, solver reports, and
events before interpreting a generated comparison.

## Which interface to build first?

| Route | What it buys | What it costs |
| --- | --- | --- |
| Format guide + examples | Inspectable, editable setup; works with any assistant and no model in Sidereel | Users have to supply docs and review intent; catalog and units can still be misunderstood |
| In-app prompt | Draft and review in one place; the app can supply the current setup | Model configuration, permissions, errors and UI maintenance; needs a diff before applying |
| Natural-language CLI | Scriptable drafts and easier scripted comparison | Model configuration and failure handling without the app's visual review; keep drafts separate from building |
| Read-only MCP or agent skill | Outside assistants can look up allowed settings and catalog data | A skill can start with the docs; a server adds versioned endpoints and deployment |

Start with the format guide, examples, and ordinary builder. If more examples
expose repeated mistakes, add a machine-readable description of the supported
fields and units, backed by the same parser tests. Don't make model access a
requirement to build or play an experiment.
