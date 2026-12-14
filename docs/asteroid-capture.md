# Watch an asteroid capture

```sh
sidereel-cli --build experiments/asteroid-capture.json
sidereel experiments/asteroid-capture.sidereel
python experiments/check-asteroid-capture.py experiments/asteroid-capture.sidereel
```

In the regular player, leave **View → Sweep** selected and turn on **View → Planet close-up (±0.05 AU)**. All four reels share the same clock. Scrub around year **0.062** to compare the encounters; scrub later to see which visitor is still circling the planet. The collision panel holds its final contact state while the other three run to **3.2 Julian years**.

The Sun, Neptune analogue, and Visitor A start at identical positions, velocities and masses in all four worlds. This is a planar, Newtonian toy system, not a reconstruction of Triton. The two visitors are deliberately massive, roughly dwarf-planet mass, and there is no drag, tide or kick.

| Reel | Only differences from the near miss |
|---|---|
| Near miss | Visitor A passes the Neptune analogue on its own. |
| Collision | Same path into an enlarged planet surface: radius **0.003 AU** instead of **0.00016459 AU**. Enables stop-on-contact; this intentionally inflated radius is a contact control, not a model of Neptune. |
| Temporary capture | Adds a companion at the same position as the lasting reel’s companion, but with **1.5×** its mass and a different velocity. A briefly satisfies the binding test around year 0.062, then leaves. It does not complete a planetary orbit during that interval. |
| Lasting capture | Adds Visitor B, the incoming binary companion. A stays bound after the exchange for the rest of the run, completing **46 circuits**; B leaves the Hill sphere. |

The collision rule selects the same adaptive swept-contact integrator for all four worlds. The other three have no collision response enabled. The checker measures **negative Neptune-relative specific energy and residence inside the instantaneous Hill sphere**, from the recorded samples. The first capture badge is only an entry event, and a Sun-relative escape badge is not an exit from Neptune orbit. The finite run demonstrates capture through the observation window, not permanent stability.
