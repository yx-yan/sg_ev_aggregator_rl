"""Occupancy -> session state estimation for shadow mode.

Same conventions as `scenarios/public_charging.py`: a session is one run of "occupied" on one port,
vehicle-side quantities come from `VehicleAssumptions`. The difference from the simulator is that
SoC, energy need and departure are unknown, so this module gives point estimates (distribution means
and range midpoints) and an expected remaining plug-in time from the calibrated duration samples.
All timestamps are SGT; occupancy grids are naive SGT, the engine works on tz-aware SGT.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sg_ev_rl.scenarios.public_charging import MIN_DURATION_MIN, VehicleAssumptions

# status codes in the processed status-event table
STATUS_OCCUPIED = 0
STATUS_UNKNOWN = -2  # kept out of the grid: the previous state is held, as the design doc says

MIN_TAIL_SAMPLES = 20  # fewer longer-staying samples than this and the tail average is too noisy
STEP_MIN = 30.0


@dataclass(frozen=True)
class PortInfo:
    ev_cp_id: str
    zone: str
    current: str  # "AC" | "DC"
    power_kw: float  # nameplate rating


@dataclass
class EstimatedSession:
    port: PortInfo
    arrival_ts: pd.Timestamp  # first frame seen occupied (SGT)
    max_kw: float  # point estimate: min(nameplate, vehicle acceptance)
    battery_kwh: float
    soc_arrival: float
    soc_target: float
    need_kwh: float  # battery side, fixed at arrival
    confirmed: bool = False  # occupied for at least MIN_DURATION_MIN: the controller acts only on these
    departure_ts: pd.Timestamp | None = None

    @property
    def target_kwh(self) -> float:
        return self.soc_target * self.battery_kwh


@dataclass(frozen=True)
class PointVehicle:
    """Means and midpoints of `VehicleAssumptions`, used as the point estimate of an unseen vehicle."""

    battery_kwh: float
    ac_accept_kw: float
    assumptions: VehicleAssumptions

    @classmethod
    def from_assumptions(cls, v: VehicleAssumptions | None = None) -> "PointVehicle":
        v = v or VehicleAssumptions()
        return cls(float(np.dot(v.battery_kwh, v.battery_p)), float(np.dot(v.ac_accept_kw, v.ac_accept_p)), v)

    @property
    def eta_charge(self) -> float:
        return self.assumptions.eta_charge

    def max_kw(self, current: str, port_kw: float) -> float:
        accept = self.assumptions.dc_accept_kw if current == "DC" else self.ac_accept_kw
        return float(min(port_kw, accept))

    def arrival_soc(self, current: str) -> float:
        a = self.assumptions
        lo, hi = a.arrival_soc_dc if current == "DC" else a.arrival_soc_ac
        return 0.5 * (lo + hi)

    def target_soc(self, current: str) -> float:
        a = self.assumptions
        return a.target_soc_dc if current == "DC" else a.target_soc_ac

    def estimate_need(self, current: str, max_kw: float, expected_duration_min: float) -> float:
        """Battery-side need, same formula as `public_charging.assign_energy` with point estimates."""
        a = self.assumptions
        headroom = max(self.target_soc(current) - self.arrival_soc(current), 0.0) * self.battery_kwh
        taper = a.dc_taper if current == "DC" else 1.0
        deliverable = a.eta_charge * max_kw * taper * max(expected_duration_min, 0.0) / 60.0
        return float(min(headroom, deliverable))


class DurationModel:
    """Plug-in duration samples by (current, day type, arrival hour), from the calibrated profile.

    Takes `PublicChargingProfile.durations`, the same dict the simulator samples from. That profile is
    calibrated on 2026-10-26..11-09, after the real-scenario period, so no replayed day sets a parameter.

    Two departure views of a vehicle that is plugged in now (both from the remaining time given the time
    already elapsed): the planning view the MPC optimises over (`departure_quantile`, None = conditional
    mean) and the conservative view the safety layer protects (`safety_quantile`, a low quantile).
    """

    def __init__(self, durations: dict[tuple, np.ndarray], departure_quantile: float | None = None,
                 safety_quantile: float = 0.05):
        if not durations:
            raise ValueError("no calibrated durations")
        for q in (departure_quantile, safety_quantile):
            if q is not None and not 0.0 < q < 1.0:
                raise ValueError("quantiles must be in (0, 1); departure_quantile None means conditional mean")
        self._d = durations
        self.departure_quantile = departure_quantile
        self.safety_quantile = safety_quantile

    def samples(self, current: str, day_type: str, hour: int) -> np.ndarray:
        return self._d.get((current, day_type, hour), self._d.get((current, day_type), np.empty(0)))

    def expected_total(self, current: str, day_type: str, hour: int) -> float:
        return float(self.samples(current, day_type, hour).mean())

    def expected_remaining(self, current: str, day_type: str, hour: int, elapsed_min: float,
                           safe: bool = False) -> float:
        """Remaining plug-in time in minutes, never below one market step for a vehicle still plugged in.

        The conditional mean E[duration - elapsed | duration > elapsed] (or the `departure_quantile` quantile of
        it); with `safe` the `safety_quantile` quantile. Durations are right-skewed, so the mean is a late
        guess. With fewer than MIN_TAIL_SAMPLES samples above `elapsed`, the MIN_TAIL_SAMPLES longest samples
        stand in for the tail; a car that has stayed longer than all of them is given one step.
        """
        d = self.samples(current, day_type, hour)
        alive = d[d > elapsed_min]
        if len(alive) < MIN_TAIL_SAMPLES:
            alive = np.sort(d)[-MIN_TAIL_SAMPLES:]
        left = alive - elapsed_min
        q = self.safety_quantile if safe else self.departure_quantile
        return float(max(left.mean() if q is None else np.quantile(left, q), STEP_MIN))


def day_type_of(ts: pd.Timestamp) -> str:
    return "weekend" if ts.day_of_week >= 5 else "weekday"


def occupancy_grid(events: pd.DataFrame, port_ids: list[str], grid: pd.DatetimeIndex) -> np.ndarray:
    """Forward-fill status events onto a regular grid. Returns bool (n_ports, n_times), True = occupied.

    `events` columns: ev_cp_id, ts (naive SGT), status. Events from before the grid start must be
    included: a port occupied since earlier is occupied at the first grid point. Unknown-status events
    are ignored (previous state held). A port with no event at or before t counts as not occupied.
    """
    out = np.zeros((len(port_ids), len(grid)), dtype=bool)
    ev = events[events["status"] != STATUS_UNKNOWN].sort_values("ts")
    if ev.empty:
        return out
    grouped = {pid: g for pid, g in ev.groupby("ev_cp_id", sort=False, observed=True)}
    grid_ns = grid.to_numpy(dtype="datetime64[ns]").astype("int64")
    for i, pid in enumerate(port_ids):
        g = grouped.get(pid)
        if g is None:
            continue
        ev_ns = g["ts"].to_numpy(dtype="datetime64[ns]").astype("int64")
        idx = np.searchsorted(ev_ns, grid_ns, side="right") - 1
        occ = g["status"].to_numpy() == STATUS_OCCUPIED
        valid = idx >= 0
        out[i, valid] = occ[idx[valid]]
    return out


class SessionTracker:
    """Streaming occupancy -> estimated sessions, one 5-minute frame at a time via `update`.

    A session becomes `confirmed` once it has been occupied for MIN_DURATION_MIN; the controller and the
    settlement only see confirmed sessions, shorter runs are polling flicker and are counted in `n_flicker`.
    """

    def __init__(self, ports: dict[str, PortInfo], durations: DurationModel, vehicle: PointVehicle | None = None):
        self.ports = ports
        self.durations = durations
        self.vehicle = vehicle or PointVehicle.from_assumptions()
        self.active: dict[str, EstimatedSession] = {}
        self.n_flicker = 0

    def _new_session(self, port: PortInfo, ts: pd.Timestamp) -> EstimatedSession:
        exp_dur = self.durations.expected_total(port.current, day_type_of(ts), ts.hour)
        max_kw = self.vehicle.max_kw(port.current, port.power_kw)
        return EstimatedSession(
            port=port, arrival_ts=ts, max_kw=max_kw, battery_kwh=self.vehicle.battery_kwh,
            soc_arrival=self.vehicle.arrival_soc(port.current), soc_target=self.vehicle.target_soc(port.current),
            need_kwh=self.vehicle.estimate_need(port.current, max_kw, exp_dur))

    def update(self, ts: pd.Timestamp, occupied: dict[str, bool]) -> list[EstimatedSession]:
        """Feed one frame. Returns the confirmed sessions that ended at this frame."""
        ended: list[EstimatedSession] = []
        for pid, port in self.ports.items():
            is_occ = bool(occupied.get(pid, False))
            sess = self.active.get(pid)
            if is_occ and sess is None:
                sess = self.active[pid] = self._new_session(port, ts)
            elif not is_occ and sess is not None:
                sess.departure_ts = ts
                if sess.confirmed:
                    ended.append(sess)
                else:
                    self.n_flicker += 1
                del self.active[pid]
                continue
            if sess is not None and (ts - sess.arrival_ts).total_seconds() / 60.0 >= MIN_DURATION_MIN:
                sess.confirmed = True
        return ended

    def expected_departure(self, sess: EstimatedSession, now: pd.Timestamp, safe: bool = False) -> pd.Timestamp:
        """Estimated departure: the planning view, or with `safe` the conservative one the safety layer uses."""
        elapsed = (now - sess.arrival_ts).total_seconds() / 60.0
        remaining = self.durations.expected_remaining(
            sess.port.current, day_type_of(sess.arrival_ts), sess.arrival_ts.hour, elapsed, safe)
        return now + pd.Timedelta(minutes=remaining)

    def confirmed_active(self) -> dict[str, EstimatedSession]:
        return {pid: s for pid, s in self.active.items() if s.confirmed}
