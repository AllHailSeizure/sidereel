# What if the Sun disappeared?

```sh
sidereel-cli --build experiments/sun-removal.json
sidereel experiments/sun-removal.sidereel
```

Compare **Starting Setup** with **Remove Sun at 0.25 yr**. Both start from the
same planar Sun–Earth state and run for half a Julian year. The only change is
instantaneous removal of the Sun after a quarter year (91.3125 days).

1. In Sweep view, click the removal panel to focus it. Choose its scheduled
   removal under **View > Jump to event**.
2. Scrub just before and after the event. The Sun disappears, but Earth has no
   jump in position or velocity. It then follows the tangent to its old orbit
   while the control keeps orbiting.
3. For a visual comparison at the same scale, click each panel's Fit label
   until both show Inner. At the end, the coasting Earth has moved about 1.571 AU
   since removal.

This is an idealized intervention in a Newtonian simulation, not a model of
how a physical star could disappear. The Sweep comparison uses the recorded
coordinates. There is no star-relative distance or speed after removal; older
player builds may incorrectly display zero in Overlay and CSV.
