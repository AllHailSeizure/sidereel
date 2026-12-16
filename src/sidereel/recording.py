"""Bounded calculation of immutable, timestamped world states using the live solver."""
from dataclasses import dataclass, fields, is_dataclass, replace
import math
import sys
import time
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from .core import ADAPTIVE_DT_MIN, ADAPTIVE_GROWTH, adaptive_floor_reason, adaptive_macro_step
from .history import StateFrame
from .initialization import build_system
from .persistence import SOLVER_BUILD, _current_environment, setup_digest
from .model import InitialSetup
from .collisions import advance_prepared

MIB = 1024 * 1024
DEFAULT_MAX_BYTES = 256 * MIB
RECORDING_BUDGET_REACHED = (
    'Recording memory budget reached. Reduce duration or body/count settings, '
    'increase sample stride, or choose a larger budget.')


def playback_provenance(run):
    """Read per-run provenance, including fields stored at the top level by older writers."""
    provenance = dict(run.get('provenance') or {})
    for key in ('setup_digest', 'solver_build', 'execution_environment'):
        if key in run:
            provenance.setdefault(key, run[key])
    return provenance


@dataclass(frozen=True)
class CalculationRequest:
    duration_years: float
    sample_stride: int = 1
    max_bytes: int = DEFAULT_MAX_BYTES

    def __post_init__(self):
        try:
            valid_duration = not isinstance(self.duration_years, bool) and math.isfinite(self.duration_years) and self.duration_years > 0
        except (TypeError, OverflowError):
            valid_duration = False
        if not valid_duration:
            raise ValueError('Duration must be finite and positive, in years.')
        for name in ('sample_stride', 'max_bytes'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer.')


@dataclass(frozen=True)
class RecordedRun:
    """One produced trajectory.

    setup_digest identifies the source document's starting conditions.
    execution_environment is the NumPy that integrated this run, and
    solver_build identifies the integrator implementation. Neither is part
    of the setup digest.
    """
    setup_digest: str
    source_name: str
    requested_end_time: float
    resolved_end_time: float
    frames: tuple[StateFrame, ...]
    status: str
    reason: str = ''
    requested_steps: int = 0
    completed_steps: int = 0
    sample_stride: int = 1
    source_setup: InitialSetup | None = None
    execution_environment: Mapping[str, str] | None = None
    solver_build: str = ''

    def __post_init__(self):
        object.__setattr__(self, 'frames', tuple(self.frames))
        if self.status not in ('complete', 'stopped', 'halted', 'cancelled') or not self.frames:
            raise ValueError('A recording needs frames and an explicit terminal status.')
        if any(b.time < a.time for a, b in zip(self.frames, self.frames[1:])):
            raise ValueError('Recorded sample times must be nondecreasing.')
        if self.execution_environment is not None:
            if not isinstance(self.execution_environment, Mapping):
                raise ValueError('Execution environment must be a mapping.')
            object.__setattr__(self, 'execution_environment', MappingProxyType(dict(self.execution_environment)))
        if type(self.solver_build) is not str:
            raise ValueError('Solver build must be a string.')

    @property
    def actual_end_time(self):
        return self.frames[-1].time

    @property
    def provenance(self):
        return {
            'setup_digest': self.setup_digest,
            'solver_build': self.solver_build,
            'execution_environment': None if self.execution_environment is None else dict(self.execution_environment),
        }


def recording_storage_bytes(value):
    """Conservative retained Python/NumPy storage, including immutable byte buffers.

    Shared definitions are charged again per frame, leaving margin rather than
    promising that raw numeric array sizes equal the entire recording cost.
    """
    seen = set()

    def size(value):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        result = sys.getsizeof(value)
        if isinstance(value, np.ndarray):
            return result + (size(value.base) if value.base is not None else 0)
        if is_dataclass(value):
            return result + sys.getsizeof(getattr(value, '__dict__', {})) + sum(size(getattr(value, f.name)) for f in fields(value))
        if isinstance(value, Mapping):
            # MappingProxyType does not report the size of the wrapped dict.
            extra = 0 if isinstance(value, dict) else sys.getsizeof(dict(value))
            return result + extra + sum(size(k)+size(v) for k, v in value.items())
        if isinstance(value, (tuple, list)):
            return result + sum(size(v) for v in value)
        return result

    return size(value) + 64  # container slots and growth margin


def frame_storage_bytes(frame):
    return recording_storage_bytes(frame)


def check_recording_estimate(steps, stride, sample_bytes, max_bytes):
    # Initial state, ordinary samples, and room for an off-stride terminal.
    estimated = sample_bytes * (2 + (steps + stride - 1)//stride)
    if estimated > max_bytes:
        raise ValueError(f'Estimated recording storage {estimated/MIB:.2f} MiB exceeds '
                         f'{max_bytes/MIB:.2f} MiB available. Reduce duration or body/count settings, '
                         'increase sample stride, or choose a larger recording budget.')
    return estimated


class Calculation:
    """Incremental runner. advance is bounded by step count and optional wall budget.

    A checkpoint is kept for every accepted whole step, even off the output
    stride, so cancellation/halting always includes the last valid state.
    """
    def __init__(self, setup, request, *, force_verlet=False, observe_frame=None, reel_schedule=None):
        self.request = request
        self.source_setup = setup
        self.prepared = build_system(setup)
        self.adaptive = setup.adaptive
        self._force_verlet = force_verlet
        self._observe_frame = observe_frame
        self._reel_schedule = reel_schedule
        self.dt_max = float(self.prepared.system.dt)
        # A Yoshida macro that fails its own mid-step check is retried smaller.
        # The cap climbs back through the shared growth rule after a step lands.
        self._adaptive_cap = self.dt_max
        self.source_name, self.setup_digest = setup.name, setup_digest(setup)
        # The machine and build that integrate this run. Distinct from the
        # source document's environment and from setup_digest.
        self.execution_environment = MappingProxyType(_current_environment())
        self.solver_build = SOLVER_BUILD
        ratio = request.duration_years / self.prepared.system.dt
        if not math.isfinite(ratio):
            raise ValueError('Duration exceeds the supported step count; reduce duration or increase output stride.')
        self.total_steps = max(1, math.ceil(math.nextafter(ratio, -math.inf)))
        if self.total_steps*self.prepared.system.dt < request.duration_years:
            self.total_steps += 1
        self.resolved_end_time = self.total_steps*self.prepared.system.dt
        if reel_schedule is not None:
            self.total_steps += len(reel_schedule.boundaries) - 1
            self.resolved_end_time = request.duration_years
        self.completed_steps, self.status, self.reason = 0, None, ''
        self._checkpoint = StateFrame.capture(self.prepared)
        self._frames = [self._checkpoint]
        self._checkpoint_bytes = frame_storage_bytes(self._checkpoint) + 256
        self._bytes = self._checkpoint_bytes
        self.estimated_bytes = check_recording_estimate(
            self.total_steps, request.sample_stride, self._bytes, request.max_bytes)
        self.budget_exhausted = False
        if self._observe_frame is not None:
            self._observe_frame(self._checkpoint)

    @property
    def done(self):
        return self.status is not None

    @property
    def progress(self):
        if self.adaptive or self._reel_schedule is not None:
            if self.status == 'complete':
                return 1.0
            return min(1.0, float(self.prepared.system.time)/self.request.duration_years)
        return self.completed_steps/self.total_steps

    @property
    def result(self):
        if not self.done:
            return None
        return RecordedRun(self.setup_digest, self.source_name, self.request.duration_years,
                           self.resolved_end_time, tuple(self._frames), self.status, self.reason,
                           self.total_steps, self.completed_steps, self.request.sample_stride, self.source_setup,
                           self.execution_environment, self.solver_build)

    def _finish(self, status, reason=''):
        if self._frames[-1] is not self._checkpoint:
            self._frames.append(self._checkpoint)
        self.status, self.reason = status, reason

    def cancel(self):
        if not self.done:
            self._finish('cancelled', 'Cancelled by user; partial recording retained.')
        return self.result

    def advance(self, max_steps, budget_seconds=None):
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
            raise ValueError('max_steps must be a nonnegative integer.')
        if budget_seconds is not None and (not math.isfinite(budget_seconds) or budget_seconds <= 0):
            raise ValueError('Wall budget must be finite and positive.')
        deadline = None if budget_seconds is None else time.perf_counter()+budget_seconds
        advanced = 0
        while not self.done and advanced < max_steps:
            detail_before = None if self.prepared.system.detail is None else self.prepared.system.detail.copy()
            previous_dt = float(self.prepared.system.dt)
            scheduled = self.dt_max
            if self.adaptive:
                scheduled = adaptive_macro_step(
                    previous_dt, min(self.dt_max, self._adaptive_cap), ADAPTIVE_DT_MIN,
                    self.prepared.system.resolution_limit())
                if scheduled is None:
                    self._finish('halted', adaptive_floor_reason(
                        self.prepared.system.resolution_limit(), ADAPTIVE_DT_MIN))
                    break
                self.prepared.system.dt = scheduled
            trial = self.prepared
            reel_schedule = self._reel_schedule
            if reel_schedule is not None:
                start = float(trial.system.time)
                end = reel_schedule.end_of_step(start, scheduled)
                midpoint = start + (end - start) / 2
            try:
                if reel_schedule is not None:
                    trial = reel_schedule.apply_mass(trial, start, midpoint)
                    trial.system.dt = end - start
                outcome = advance_prepared(trial, force_verlet=self._force_verlet)
                if reel_schedule is not None:
                    prepared = outcome.prepared
                    if not outcome.stopped:
                        prepared.system.time = end
                    prepared = reel_schedule.apply_mass(prepared, midpoint, prepared.system.time)
                    prepared, frames = reel_schedule.apply_boundary(prepared)
                    outcome = replace(outcome, prepared=prepared, event_frames=outcome.event_frames + frames)
            except ValueError as exc:
                failed = float(trial.system.dt)
                self.prepared.system.dt = previous_dt
                if self.adaptive and 'unresolved' in str(exc):
                    self._adaptive_cap = min(self._adaptive_cap, failed/ADAPTIVE_GROWTH)
                    if self._adaptive_cap < ADAPTIVE_DT_MIN:
                        self._finish('halted', adaptive_floor_reason(
                            self.prepared.system.resolution_limit(), ADAPTIVE_DT_MIN))
                        break
                    continue
                self._finish('halted', str(exc))
                break
            if self.adaptive:
                self._adaptive_cap = self.dt_max
            candidate = StateFrame.capture(outcome.prepared)
            changed = candidate.events != self._checkpoint.events or candidate.body_ids != self._checkpoint.body_ids
            same_metadata = all(getattr(candidate, name) is getattr(self._checkpoint, name)
                                for name in ('body_ids', 'body_specs', 'reference_ids', 'events'))
            # Fixed membership/metadata means fixed buffer sizes. Avoid walking
            # thousands of shared particle definitions on every physics step.
            candidate_bytes = self._checkpoint_bytes if same_metadata else frame_storage_bytes(candidate) + 256
            # Future event steps retain both sides even between stride samples.
            additions = list(outcome.event_frames)
            if changed and not additions and self._frames[-1] is not self._checkpoint:
                additions = [self._checkpoint]
            sampled = changed or (self.completed_steps+1) % self.request.sample_stride == 0
            addition_sizes = [frame_storage_bytes(frame)+256 for frame in additions]
            required = sum(addition_sizes) + candidate_bytes
            if self._bytes + required > self.request.max_bytes:
                previous = self._checkpoint
                live = self.prepared.system
                self.prepared = replace(self.prepared, system=live.with_state(
                    previous.r.copy(), previous.v.copy(), previous.time, masses=previous.masses.copy(), dt=previous.dt),
                    body_ids=previous.body_ids,
                    body_specs=previous.body_specs, events=previous.events, reference_ids=previous.reference_ids)
                self.prepared.system.detail = detail_before
                self.budget_exhausted = True
                self._finish('halted', f'{RECORDING_BUDGET_REACHED} Last accepted step retained.')
                break
            for frame in additions:
                self._frames.append(frame)
            self._bytes += sum(addition_sizes)
            self.prepared = outcome.prepared
            self._checkpoint = candidate
            self._checkpoint_bytes = candidate_bytes
            self.completed_steps += 1
            advanced += 1
            if sampled:
                self._frames.append(candidate)
                self._bytes += candidate_bytes
            if self._observe_frame is not None:
                for frame in outcome.event_frames:
                    self._observe_frame(frame)
                self._observe_frame(candidate)
            if outcome.stopped:
                self._finish('stopped', candidate.events[-1].message)
                break
            reached = self.completed_steps == self.total_steps
            if reel_schedule is not None:
                reached = self.prepared.system.time >= reel_schedule.duration
            elif self.adaptive:
                target = self.request.duration_years
                reached = self.prepared.system.time >= target-1e-12*max(1., abs(target))
            if reached:
                if self.adaptive:
                    self.resolved_end_time = float(self.prepared.system.time)
                self._finish('complete')
            if deadline is not None and time.perf_counter() >= deadline:
                break
        return advanced
