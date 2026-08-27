"""Immutable physical and scenario records shared by the simulator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VehicleState:
    """One-dimensional centre position and longitudinal speed."""

    position: float
    speed: float


@dataclass(frozen=True, slots=True)
class JointState:
    """The shared AV-HV physical state at one integration instant."""

    time: float
    av: VehicleState
    hv: VehicleState


@dataclass(frozen=True, slots=True)
class LatentState:
    """One fixed HV behavioural-profile and response-delay state."""

    state_id: str
    hv_profile: str
    nominal_delay: float


@dataclass(frozen=True, slots=True)
class Scenario:
    """One LHS contextual scenario and its internally derived initial state."""

    scenario_id: str
    scenario_bank_id: str
    design_variant: str
    master_seed: int
    lhs_row_index: int
    lhs_unit: tuple[float, float, float]
    v_a0: float
    closing_speed0: float
    margin0: float
    v_h0: float
    required_gap0: float
    gap0: float
    x_h0: float
    x_a0: float
    vehicle_length: float

    @property
    def initial_state(self) -> JointState:
        return JointState(
            time=0.0,
            av=VehicleState(position=self.x_a0, speed=self.v_a0),
            hv=VehicleState(position=self.x_h0, speed=self.v_h0),
        )
