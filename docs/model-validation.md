# Model validation and limits

These are benchmarks of specific implementations and setups, not accuracy
guarantees for every recording. A good conservation result does not guarantee
that orbital phase, close encounters, or long-term stability are accurate.

## Angular momentum in three dimensions

For isolated Newtonian point masses with fixed masses, no external torque and
no transitions (such as a merger), expect the orbital angular-momentum vector
to stay constant. Measure it about the same origin in an inertial frame:
`System.angular_momentum_vector()` gives the sum of `m * (r × v)` in solar
masses × AU²/year. A planar input returns `(0, 0, Lz)`. The older
`System.invariants()` tuple still returns signed `Lz` in its third slot. A
polar orbit in the yz plane has `Lz = 0` even though it has angular momentum
along +x.

The [regression tests](../tests/test_angular_momentum.py) compare the vector
with the analytic barycentric two-body value (reduced mass times
`sqrt(G * total_mass * a * (1 - e²))` along the orbit normal). Both fixtures
use 1 and 0.001 solar masses, a semimajor axis of 1 AU, and fixed Yoshida
steps of period/600 for 10 orbits. The peak relative vector error, sampled
every 20 steps on one Linux run, was about **1.2 × 10⁻¹⁴** for the circular
polar orbit and **1.3 × 10⁻¹⁴** for the inclined eccentric orbit (`e = 0.3`).
The regression limit is 10⁻¹¹ for both, not a bound for arbitrary systems.

Regular orbital presets start in a **shared plane** tilted by 0.05 radians
about the x axis. They use three components, but the preset does not seed
mutual inclinations. The player draws an xy projection. See
[formation numerics](formation-numerics.md#dimensionality) for custom states
and other setup conventions.

## Other checked observables

| Model | Integrator and step in the cited test | Observable and local test bound |
| --- | --- | --- |
| Newtonian orbital phase | Fixed Yoshida, period/1,200 | A 1 AU, eccentricity 0.3 test particle stays within 10⁻⁶ AU of the Kepler position over one orbit. [Test](../tests/test_star_system.py) |
| Inclined formation gravity, with contact handling enabled | Positive-time swept Verlet, fixed macro step period/600 | A 30° circular embryo at 1 AU moves above the xy plane; the orbital angular-momentum direction changes by less than the 1.5° regression limit after a quarter orbit. [Test](../tests/test_formation.py), [measured fixture](formation-numerics.md#dimensionality) |
| Weak-field post-Newtonian gravity | Fixed Yoshida, period/600 for Mercury; period/200 for a circular binary | The correction to Mercury's advance, measured with and without the module, agrees with the leading-order value within 0.05 arcsec/century. The radiation-only binary's initial decay rate agrees with the orbit-averaged reference within 1%. [Tests](../tests/test_relativity.py) |
| Close-pass tide | Isolated energy-removal kick, no integrated timestep in this unit check | In one two-body pass, the removed relative energy matches the prescribed kick and linear momentum is unchanged. This is not an orbital angular-momentum conservation check. [Test](../tests/test_tides.py) |
| Oblateness and spin | Fixed Yoshida, period/800 for eight orbits | The ascending node of a 400 km Earth orbit regresses near −5.01°/day, within 1% of the quadrupole prediction with either a fixed or evolving spin axis. Without oblateness it stays within 0.02°/day of zero. [Tests](../tests/test_body_detail.py) |
| Lasting tide | Fixed Yoshida, lunar period/800 | A four-orbit, calibrated Earth–Moon case reproduces 3.82 cm/year recession within 0.05 cm/year; the fitted lag is not a prediction for another system. Spin is modeled separately from the orbit. [Test](../tests/test_lasting_tides.py) |
| Isotropic stellar wind | Fixed Yoshida, 0.01 year, for 10 years | With a light companion starting on a circular orbit, the orbit's separation agrees with the slow-loss scaling (inverse remaining mass) within 2%. This is not a supernova model. [Test](../tests/test_stellar_mass_loss.py) |
| Outside pulls | Fixed Yoshida, 6.25, 3.125 and 1.5625 years in a flyby refinement test | Halving the step reduces the one-body flyby impulse error against a known-path calculation. The force can exchange momentum with bodies outside the run. [Test](../tests/test_outside_pulls.py) |
| Formation with gas drag and contact | Positive-time swept Verlet; adaptive maximum 0.025 years in the matched drag check | The gas-on annulus test changes a body's velocity and records positive dissipated kinetic energy relative to gas off. Formation also checks mass and momentum ledgers at mergers and ejections. These checks do not validate a fluid disk or require constant orbital angular momentum for the remaining bodies. [Drag test](../tests/test_combined_physics.py), [ledger test](../tests/test_formation.py) |
| Dedicated head-on stellar contact | Swept-contact solver; macro step 1/20 of the initial two-body gravitational timescale, then half and quarter steps | Contact time approaches the analytic radial fall time with refinement (finest error below 10⁻⁷ years). Only the dedicated model for two catalog Sun-like stars released from rest estimates a remnant; this is not a general stellar merger model. In perfect-merge runs, contact involving a star is instead logged as unmodeled and allowed to continue without a remnant. [Tests](../tests/test_stellar_merger.py), [formation contact test](../tests/test_formation.py) |

Do not apply the isolated Newtonian vector bound to a run with tides, drag,
oblateness, mass loss, radiation reaction, outside pulls, or bodies entering or leaving the
recorded set. Depending on the model, orbital angular momentum can be exchanged
with spin, transferred out of the tracked bodies, or lost to radiation. The
Newtonian diagnostic is also not the post-Newtonian conserved quantity for the
conservative 1PN case.
