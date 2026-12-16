# Late-stage embryo assembly: two futures from one start

This one-year toy experiment starts after the star and rocky embryos already exist. It shows assembly by mergers, not the birth of planets from gas and dust. The two reels start from the same seeded annulus (seed 48, 80 embryos and one deliberately unbound control body). At year zero, the second reel adds 1 AU/year to the x component of Embryo 9's velocity. That is the only edit to the opening state.

## Build and open

From the repository root with SideReel installed:

```sh
python experiments/late-stage-formation.py
sidereel late-stage-formation.sidereel
```

You can also open the generated file in the regular player. The panels use the same clock. Focus a panel and use **View > Jump to event** to find the final merge listed here:

| Reel | Three-embryo remnant at year 1 | Final merge | All merges |
| --- | --- | ---: | ---: |
| Control | Embryos 4, 9 and 19 | 0.4947 yr | 7 |
| Embryo 9: +1 AU/yr in x | Embryos 26, 9 and 29 | 0.7753 yr | 6 |

Expand the panel and pick the remnant under **Choose a body**. Its parcel list shows 2 × 10⁻⁶ solar masses from each of those three embryos. Scrub to earlier times to see which bodies carried those parcels before they combined. Both reels record the pre-seeded unbound body leaving at 0.300 yr. That ejection is a control for event playback, not scattering caused by the velocity edit.

## Read the result in context

The encounters use deliberately inflated radii (0.04 AU per embryo at the start) so there are visible contacts within a year. The perfect-merge rule puts contacting bodies into one remnant and keeps mass and linear momentum; it does not model grazing, fragmentation, or gas. The listed ancestry and merge counts also held when the fixed step was halved from 0.025 to 0.0125 yr. This is a comparison within the model, not a prediction of real growth rates or a gas-to-planet handoff.

See [formation feasibility](formation-feasibility.md) and [formation playback](formation-observatory.md) for the model and inspection controls.
