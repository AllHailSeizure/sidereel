"""Apply authored interventions at recorded simulation times."""

from bisect import bisect_right
from dataclasses import replace
import math

from .history import StateFrame
from .initialization import _validate_surfaces, resize_body


class ReelSchedule:
    def __init__(self, duration, conditions):
        self.duration = duration
        self.removals = {}
        self.resizes = {}
        self.ramps = []
        self.events = []
        boundaries = {duration}
        for condition in conditions:
            kind = condition['kind']
            if kind == 'remove':
                at = condition['at_years']
                self.removals.setdefault(at, []).append(condition['body'])
                boundaries.add(at)
            elif kind == 'resize':
                at = condition['at_years']
                self.resizes.setdefault(at, []).append((condition['body'], condition['radius_au']))
                boundaries.add(at)
            elif kind == 'mass_ramp':
                start, end = condition['start_years'], condition['end_years']
                self.ramps.append((condition['body'], start, end, condition['percent'] / 100))
                boundaries.update((start, end))
        self.boundaries = sorted(boundaries)

    def end_of_step(self, time, dt):
        return min(time + dt, self.boundaries[bisect_right(self.boundaries, time)])

    def apply_mass(self, prepared, start, end):
        changes = {}
        for body_id, origin, finish, fraction in self.ramps:
            if body_id not in prepared.body_ids:
                continue
            before = self._fraction(start, origin, finish)
            after = self._fraction(end, origin, finish)
            if before != after:
                index = prepared.body_ids.index(body_id)
                changes[index] = changes.get(index, 1) * (1 + fraction * after) / (1 + fraction * before)
        if not changes:
            return prepared
        system = prepared.system
        masses, specs = system.masses.copy(), list(prepared.body_specs)
        for index, factor in changes.items():
            masses[index] *= factor
            if not math.isfinite(masses[index]) or masses[index] <= 0:
                raise ValueError(f'Scheduled mass change left {specs[index].name} with an unusable mass.')
            specs[index] = replace(specs[index], mass=float(masses[index]))
        updated = system.with_state(system.r.copy(), system.v.copy(), system.time, masses=masses)
        wind = tuple((key, initial * changes.get(prepared.body_ids.index(key), 1), exposure)
                     for key, initial, exposure in prepared.stellar_wind_exposure if key in prepared.body_ids)
        return replace(prepared, system=updated, body_specs=tuple(specs), stellar_wind_exposure=wind)

    @staticmethod
    def _fraction(time, start, end):
        return min(1, max(0, (time - start) / (end - start)))

    def apply_boundary(self, prepared):
        result = self._remove_bodies(prepared)
        for body_id, radius in self.resizes.get(result.system.time, ()):
            event = {'time': float(result.system.time), 'bodies': [body_id]}
            try:
                updated = resize_body(result, body_id, radius)
                _validate_surfaces(updated.system.r, updated.body_specs)
            except ValueError as exc:
                self.events.append(dict(event, kind='scheduled_resize_skipped',
                                        message=f'Scheduled resize skipped: {exc}'))
                continue
            index = result.body_ids.index(body_id)
            spec = result.body_specs[index]
            self.events.append(dict(event, kind='scheduled_resize', old_radius_au=spec.radius, radius_au=radius,
                                    message=f'{spec.name} radius: {spec.radius:.6g} → {radius:.6g} AU.'))
            result = updated
        if result is prepared:
            return prepared, ()
        before = replace(StateFrame.capture(prepared), event_phase='pre')
        return result, (before, replace(StateFrame.capture(result), event_phase='post'))

    def _remove_bodies(self, prepared):
        system = prepared.system
        requested = self.removals.get(system.time, ())
        remove = [body_id for body_id in requested if body_id in prepared.body_ids]
        if not remove:
            return prepared
        keep = [index for index, body_id in enumerate(prepared.body_ids) if body_id not in remove]
        if not keep:
            self.events.append({'kind': 'scheduled_removal', 'time': float(system.time), 'bodies': remove,
                                'message': 'Scheduled removal skipped because no bodies would remain.'})
            return prepared
        for body_id in remove:
            name = prepared.body_specs[prepared.body_ids.index(body_id)].name
            self.events.append({'kind': 'scheduled_removal', 'time': float(system.time), 'bodies': [body_id],
                                'message': f'{name} was removed by a reel condition.'})
        updated = system.with_state(system.r[keep], system.v[keep], system.time, masses=system.masses[keep])
        updated.detail = system.detail.sliced(keep) if system.detail is not None else None
        return replace(
            prepared, system=updated, body_ids=tuple(prepared.body_ids[i] for i in keep),
            body_specs=tuple(prepared.body_specs[i] for i in keep),
            reference_ids=tuple(prepared.reference_ids[i] for i in keep),
            open_passages=tuple(pair for pair in prepared.open_passages if not set(pair).intersection(remove)),
            stellar_wind_exposure=tuple(entry for entry in prepared.stellar_wind_exposure if entry[0] not in remove),
        )
