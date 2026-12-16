# S2-inspired precession: Newton versus 1PN

Both reels start from exactly the same state: a massless tracer at the far end of an eccentric orbit around a nonspinning 4.261-million-solar-mass point. In the second reel only, SideReel adds the conservative first post-Newtonian correction (1PN) to Newtonian gravity.

## Play the comparison

From the repository root with SideReel installed:

```sh
python experiments/s2-precession.py
sidereel s2-demo/s2-precession.sidereel
```

Start with `precession.png`. The angular change is small enough to miss in two full-orbit panels. The plot shows the direction of the farthest point (apocentre) after each orbit. In the regular player, focus either panel, then use **View > Jump to event** to visit each apocentre in time order. The Inspector’s Status page lists the angles; the CSV gives the interpolated event times and angles. At the third apocentre, 1PN turns the orbit by 36.51 arcminutes from its starting direction; the Newtonian control changes by only 0.0025 arcminutes.

## What the model covers

This is a planar, isolated, weak-field orbit designed to validate an observable, not a fit to S2's motion on the sky. The central mass, eccentricity and semimajor axis come from [GRAVITY Collaboration (2020), Table E.1](https://www.aanda.org/articles/aa/pdf/2020/04/aa37813-20.pdf#page=13). The angular advance is measured in the orbital plane. The orbit begins at apocentre with a Newtonian starting speed. Both reels use fixed 0.002-Julian-year Yoshida steps for 50 years, with no radiation reaction, tides, drag or collisions.

For distant stellar orbits, 1PN is a useful first desktop experiment because the angle can be checked against the leading Schwarzschild result. For light paths or near-hole trajectories, use separate geodesics in a fixed spacetime and validate against analytic cases. An evolving merger or accretion flow is not an extension of this point-particle demo. No horizon, spin, relativistic gas, or black-hole body type is added by this example.
