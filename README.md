![Sidereel](docs/branding/sidereel-logo-splash.svg)

# Sidereel

A Newtonian N-body sandbox. Regular starting experiments integrate in three dimensions, and the overhead view projects that motion onto the plane. Build a system, watch gravity work, keep the picture.

![Sun, Earth, and Jupiter through one year](docs/orbit.gif)

One year of the Sun, Earth, and Jupiter, rendered by `sidereel-cli`.

## Features

- Unsoftened Newtonian gravity. Regular presets store three components. An explicit star-and-planet system can stay planar. Masses pull on each other. Test particles only fall.
- A fixed-step Yoshida integrator. A close encounter halts the run and keeps the last good state.
- A player for a finished `.sidereel` file. Sweep is the default: up to four top-down world panels with orbit trails and a shared clock. Overlay is optional. A three-dimensional recording is the same top-down projection.
- The same current presets as sweep files under `experiments/` in the source checkout. `sidereel --build` records them.
- The earlier Observatory sandbox is still in the package: a PyQt6 window, a sidebar (Menu, or M), and live insertion. `sidereel` opens the player.
- Add a moon by choosing its planet and a center-to-center distance in kilometers. Gravity moves the moon after that; the planet does not hold it in place.
- Add a catalog or custom body while a run is paused. Drop it in the scene, drag the velocity arrow, then confirm. The clock and the other bodies stay put. Reset returns to the starting setup.
- A CLI that integrates the system and writes a PNG. No display required.
- Save the initial setup, or save the current state as a new setup. Calculate a recording, then play the samples. Playback speed does not recalculate the motion.
- Optional perfect merge for nonstellar contact. Point tracers are absorbed with no mass feedback. In perfect-merge mode, stellar contact is logged as unmodeled and does not produce a remnant. The default still halts on an unresolved close encounter and does not merge.
- Optional tidal dissipation on close passes of massive bodies. It is off unless the experiment turns it on, so a tide-free run is unchanged.
- Optional outside pulls for very wide orbits: a linear galactic tide from the solar neighborhood, and optional seeded stellar flybys. Off unless the experiment file turns the module on.
- An isolated planet holds its period to a relative 1e-7. At 1 AU, solar gravity sits about 30 ppm above JPL's GM, inside a 1e-4 bound.
- A late-stage formation prototype that follows rocky embryos, records which parcels built each body, and compares two runs from one checkpoint.

See [model validation and limits](docs/model-validation.md) for the 3D angular-momentum benchmark and what the checks do not establish.

## Prerequisites and installation

Download a standalone Windows or Linux x64 executable from [GitHub Releases](https://github.com/AllHailSeizure/sidereel/releases). The Linux build targets Ubuntu 24.04 and needs the Qt system libraries `libegl1`, `libopengl0`, and `libxcb-cursor0`. After downloading it, run `chmod +x sidereel-linux-x64`.

Python 3.10 or newer.

```bash
pipx install sidereel
```

`sidereel` opens the player with the full-logo splash and brass/amber theme. The bundled Josefin Sans UI fonts use the SIL Open Font License (included with the fonts); Qt falls back to DejaVu Sans or system sans if they cannot load. `sidereel-cli` renders and builds experiment files.

Install from git:

```bash
pipx install git+https://github.com/AllHailSeizure/sidereel
```

From a checkout:

```bash
pip install -e .
```

On Debian and Ubuntu the desktop also needs `libegl1` and `libopengl0`.

## Usage

Play a finished recording:

```bash
sidereel experiment.sidereel
```

Run `sidereel` with no file to choose a finished recording with **Open playback file**.

```bash
sidereel
```

Build a recording from your experiment JSON by replacing `path/to/experiment.json` with its path.

```bash
sidereel --build "path/to/experiment.json"
```

`--build` checks the JSON and writes a `.sidereel` file beside it. To start from a blank experiment, run `sidereel --new experiment.json` and edit the result. It contains dimensions, a list of named worlds (catalog or custom bodies and opt-in physics), and one shared experiment. `sidereel-cli` renders a catalog system and accepts `--new` and `--build`.

The playback file holds the samples and duration for one run, or for each run of a sweep or an open scan. One output contains every world and variable value. Existing single-world experiment and playback files keep loading. Compare worlds in up to four synced panels, expand any world, or browse event summaries and swap worlds into panels. See [Comparing worlds](docs/worlds.md).

The examples listed on the player home screen are JSON files you can build with the same command. Find them in the [source checkout](experiments/).

`physics.relativistic_corrections` adds pairwise 1PN and 2.5PN terms (perihelion precession and gravitational-wave inspiral) and stays off until set true. `physics.stellar_mass_loss` lets each star lose mass in an isotropic wind that leaves the system, and stays off until set true. A top-level gravity-model field is refused.

### Player

**Sweep** is the default. Up to four synced top-down world panels with orbit trails and one shared time display. The plots use dark space navy (`#070d18` surrounding `#0b1422` plot faces) panels with a gold Sun and translucent glow, tan Jupiter, and a cyan visitor regardless of recorded body colours. A dotted circle marks Jupiter’s catalog orbit. When gas drag is enabled, a shaded annulus follows the primary and uses the recorded disk bounds. The rounded badge reports the visitor’s current Sun-relative two-body binding energy (Bound for negative energy, otherwise Unbound); Merged appears after a recorded visitor merge removes it. Older recordings without velocity or mass data show Unbound. Movie exports share these visuals. The footer legend includes body names and colour swatches from every world and sweep member in the recording, plus a gas-disk entry if any member has a disk. A three-dimensional recording uses that same view: the first two components, drawn as a top-down projection.

**Overlay** compares completed sweep members at one physical time, colored by the swept value. Choose heliocentric distance (the default), speed, or trajectories only. Each overlay uses the playhead time within the interval covered by all its completed members and the nearest shared endpoint outside that interval. The plot shows the comparison time and labels the samples used for interpolation or holding. Trajectories and scalars interpolate the recorded positions and velocities between compatible states. At an exact contact time, the overlay selects the last sample at that time, usually the post-contact state. Body history keeps both contact frames accessible. Halted and cancelled runs remain available in Sweep and are excluded from Overlay.

**File > Export analysis** offers PNG and SVG images of the overlay and a CSV covering every recorded world and sweep member. The `world` column identifies the source world. Rows with `row_type=native` keep the original sample times and contact phases. Additional `comparison` rows give interpolated values at the common epoch or held values at their source epoch. `comparison_time_years` reports the common epoch, and the comparison sample columns report which recorded times supplied the result. `equal_time=yes` identifies states at the shared epoch, including interpolated states.

Overlay distance and speed use all recorded components relative to the primary in each sample. The CSV uses the same frame for `x_au`, `y_au`, and `z_au`, keeping the recorded axis directions and leaving `z_au` blank for planar samples. The primary is the most massive recorded star in the sample, or the first body if no star is present.

Each panel header has a centered world name, **Fit/Inner/Outer** scale (auto-fit / ±2 / ±35 AU), **⇄** world/branch swap and **⛶** full screen (Esc returns). **View > World list** (Ctrl+L) toggles the list. **View > Distance** offers **Graph** (AU gridlines and labelled axes), **Labels** (AU tick numbers and x/y axis labels without gridlines, the default), and **Off** (no grid, ticks or labels). **View > View settings...** contains speed/reset controls and overlay observable. The read-only **Inspector** shows the focused panel’s assumptions and provenance. Body history and ancestry are available only in full screen. File offers Open, Export and Quit; Help offers About Sidereel.

Play/Pause, the playback progress slider and one elapsed/total time display sit below the panels, followed by the variable-labelled run slider. **View > Jump to event** lists the focused run’s events and times; it is disabled when there are none. Every panel starts on Fit, preserving the old Sweep auto-fit framing of the trajectories. The header cycles Fit → Inner → Outer → Fit independently per panel and keeps its state across run changes. Overlay is unchanged. Secondary controls are in View settings:

| Control | Action |
| --- | --- |
| Within the run | Simulated years advanced per wall-clock second |
| Between runs | How long the player dwells after a run ends before it steps to the next |
| Reset each run | Each run, including one chosen with the slider, starts at its first sample. Clear it and the playhead keeps its timestamp, clamped to that run |
| Pause | Hold the playhead. The button then reads Play |
| Run slider | Switch which recorded member is on screen. Hidden when the file has one run. Moving it does not recalculate |

The preset files in the source checkout are one controlled variable each, and they follow the three-dimensional presets. The capture flyby example stays on the planar legacy setup. Where a range was left open, the file is a single run at the value that preset already uses. The duration written in those files is a proposal: one year, and half a year for the capture flyby.

| File | Swept value |
| --- | --- |
| `experiments/solar-system.json` | Sun mass, one run at the catalog value; planets fixed |
| `experiments/heavier-star.json` | Sun mass from 1 to 2, step 0.1; catalog vectors fixed |
| `experiments/earth-moon.json` | Earth mass, one run at the catalog value; Moon at 384,400 km |
| `experiments/asteroid-ring.json` | Ring radius, one run at 3.2 AU; 32 even angles, seed 7 |
| `experiments/sun-earth-jupiter.json` | Sun mass, one run at the catalog value |
| `experiments/sun-jupiter-ring.json` | Jupiter mass from 0 (Jupiter removed, the matched control) to the catalog mass, five equal steps; ring fixed |
| `experiments/binary-star-merger.json` | One run, no swept variable, published head-on window |
| `experiments/flyby-worlds.json` | Custom visitor mass from 50% to 150%; compare base, tides, gas drag, and Saturn. Non-menu example; [format and frame](docs/worlds.md) |
| `experiments/capture-flyby.json` | Approach speed from 0.5 to 2 AU per Julian year, step 0.5. An example, not a menu preset. It can show a temporary flyby |
| `experiments/asteroid-capture.json` | Matched near miss, collision, temporary binding, and 46-orbit capture. [Build and watch](docs/asteroid-capture.md). |

Sun–Jupiter ring places 32 mass-zero rocks evenly around the Sun at 3.2 AU (seed 7). Rotating view keeps the Sun–Jupiter direction fixed. Hollow L4 and L5 marks are geometric guides, not rocks. Select a rock to read its separation from Jupiter and how long the drawn trail is. Matched no-Jupiter run uses the same rock starting vectors. Collision mode is none, and a halt or a shorter run is labeled as incomplete.

Add body works in the starting setup and during a paused run. A click drops the body, the arrow sets its speed and direction, and confirm adds it without rewinding the clock. The circular arrow is only a two-body start around the body you pick, including a second star. Reset drops a live insertion and returns to the starting setup.

Render the year in the picture:

```bash
sidereel-cli --star sun --planet earth --planet jupiter --years 1 --output output/sidereel.png
```

Starting positions only. The default is the Sun, Earth, and Jupiter:

```bash
sidereel-cli --output output/start.png
```

Inner planets, half a year:

```bash
sidereel-cli --star sun --planet mercury --planet venus --planet earth --years 0.5 --output output/inner.png
```

`--star` is `proxima`, `sun`, `sirius`, or `rigel`. Repeat `--planet` for each body: `mercury`, `venus`, `earth`, `mars`, `jupiter`, `saturn`, `uranus`, `neptune`, `pluto`, `ceres`.

`--years` works only with `--output`. So do `--sample-stride` and `--max-recording-mib`. Name bodies without `--output` and the Matplotlib window opens instead.

In a checkout, `python -m sidereel` is the same program. `sidereel-cli --help` lists every flag.

### Movie export

Export a finished recording to a smooth movie without calculating physics:

```bash
python -m sidereel --export flyby.sidereel --output flyby.gif \
  --layout 2x2 --fps 24 --years-per-frame 0.01
python -m sidereel --export flyby.sidereel --output flyby.mp4 \
  --fps 30 --years-per-frame 0.005
```

GIF uses Pillow; MP4 uses the FFmpeg binary included with imageio-ffmpeg.
Both work after a normal pip install, with a system `ffmpeg` on PATH as a fallback.
The output suffix selects the format, or set `--format gif` / `--format mp4`. `--fps` controls movie speed;
`--years-per-frame` controls simulation time between frames. Smaller steps give
smoother motion between stored samples, but cannot recover unrecorded dynamics.
The final recorded instant is included. GIF timing is rounded to hundredths of
a second by the GIF format.

Worlds default to an automatic grid (four worlds use 2×2). Repeat `--world NAME`
to choose and order panels; use one `--world NAME --layout single` for a full
screen world, or specify `--layout ROWSxCOLUMNS`. `--variable-value NUMBER` picks
the same recorded variable value in every world (default: the first value).
`--width` and `--height` set pixel dimensions (default 960×960; use even dimensions
for MP4). Both playback formats are supported. Panels use fixed shared x/y AU
limits and one synchronized clock; shorter recordings hold their final state.
Positions interpolate linearly for persistent body IDs. New or removed bodies
switch at their recorded sample; equal-time event states use the last state.

In the player, **File > Export...** opens the same export options, initially
selecting the current variable/run. Choose an output path and press Save.
Rendering runs synchronously; the dialog returns when the movie is written.

## Formation prototype

`sidereel.formation` starts from a star and massive embryos, merges them on contact, and keeps the mass each parcel contributed. Save a checkpoint, change one velocity, and play both runs across the years they share. The bundled embryo radii are inflated, and the run does not include gas or fragmentation. The measured benchmark and the recommended scope are in [docs/formation-feasibility.md](docs/formation-feasibility.md).

## License

MIT. Copyright 2026 Nate Bosma. See [LICENSE](LICENSE).


The panels form a 2×2 grid beside a camera-brown (`#2E2722`) Inspector column with no title. Transport, progress, time and run sliders remain beneath the panels. Inspector tabs include Captures, Collisions, Close encounters, Escapes and Run errors, plus tabs for other recorded event categories. Status keeps the run summary, Run, Assumptions and Provenance. Event links seek the shared clock. The Qt window remains `#1E1A17`.
