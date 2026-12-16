# Detached compact-binary inspiral

Run `python experiments/compact-inspiral.py output-directory` from an installed SideReel checkout with its usual Python dependencies. This produces two standard `.sidereel` files, sampled separation tables, and `separation.png`. Open either recording in the regular SideReel player. Keep both reels visible and paused, then scrub the shared slider; the **Separation checkpoint** Inspector category jumps to the start, midpoint, and cutoff. For physical seconds and precise separation, use the plot or CSV. The player's day readout is not designed for these second-scale runs, and the orbit panels may independently fit their scales, so apparent panel size is not a reliable measure of decay.

In each recording, both reels start with the same barycentric positions and 1PN circular velocities for two nonspinning 30-solar-mass point masses. Both use conservative 1PN. Only the second reel adds 2.5PN radiation reaction. The 60 and 120 GM/c² cases are separate comparisons, each using 12 of its own initial orbital periods and 400 fixed Yoshida steps per initial period. Here M is total mass. No merger was modeled or observed.

| Starting separation | Cutoff | Shrinkage with radiation | Leading circular estimate |
| --- | ---: | ---: | ---: |
| 60 GM/c² (5,316 km) | 10.61 s | 0.9517% | 0.8984% |
| 120 GM/c² (10,632 km) | 29.64 s | 0.1618% | 0.1551% |

Both conservative controls drifted by less than 0.00001%. The leading [Peters circular decay](https://journals.aps.org/pr/abstract/10.1103/PhysRev.136.B1224) is a reference curve, not an exact match to the higher-order evolution. These are coordinate separations, not observations or waveform estimates. Point-mass post-Newtonian evolution here does not model contact, common envelopes, transfer, radiation from material, mergers, or remnants.
