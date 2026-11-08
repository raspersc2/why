"""Behavior for cloaked Banshee harass."""
from dataclasses import dataclass, field
from math import atan2, cos, sin
from typing import TYPE_CHECKING, Optional, Union

import numpy as np
from ares.behaviors.combat import CombatManeuver
from ares.behaviors.combat.individual import (
    KeepUnitSafe,
    PathUnitToTarget,
    ShootTargetInRange,
    UseAbility,
)
from ares.consts import (
    ALL_STRUCTURES,
    LOSS_MARGINAL_OR_WORSE,
    VICTORY_CLOSE_OR_BETTER,
    WORKER_TYPES,
    EngagementResult,
    UnitRole,
    UnitTreeQueryType,
)
from ares.managers.manager_mediator import ManagerMediator
from ares.managers.squad_manager import UnitSquad
from cython_extensions import (
    cy_closest_to,
    cy_distance_to_squared,
    cy_in_attack_range,
    cy_pick_enemy_target,
)
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId as UnitID
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.base_combat import BaseCombat
from bot.consts import COMMON_UNIT_IGNORE_TYPES

if TYPE_CHECKING:
    from ares import AresBot

# bunker can shoot air with marines inside, but `can_attack_air` is False for it
ANTI_AIR_STRUCTURES: set[UnitID] = {
    UnitID.MISSILETURRET,
    UnitID.SPORECRAWLER,
    UnitID.PHOTONCANNON,
    UnitID.BUNKER,
}

CLOAK_ENERGY: float = 30.0
LOW_ENERGY: float = 5.0
RETREAT_HEALTH: float = 0.35
REPAIRED_HEALTH: float = 0.99
# while reloading, aim this far ahead round a circle inside weapon range
ORBIT_STEP: float = 3.0
ORBIT_RANGE_MARGIN: float = 1.5
# circle the harass target at this radius, an idle banshee auto targets structures
IDLE_ORBIT_RADIUS: float = 4.0

# banshees closer than this fight together, each squad decides to engage on its own
SQUAD_RADIUS: float = 9.0
ENGAGE_THRESHOLD: set[EngagementResult] = VICTORY_CLOSE_OR_BETTER
DISENGAGE_THRESHOLD: set[EngagementResult] = LOSS_MARGINAL_OR_WORSE


@dataclass
class BansheeHarass(BaseCombat):
    """Execute behavior for Banshee harass.

    Parameters
    ----------
    ai : AresBot
        Bot object that will be running the game
    config : Dict[Any, Any]
        Dictionary with the data from the configuration file
    mediator : ManagerMediator
        Used for getting information from managers in Ares.
    """

    ai: "AresBot"
    config: dict
    mediator: ManagerMediator
    _repairing: set[int] = field(default_factory=set)
    _squad_engaging: dict[str, bool] = field(default_factory=dict)
    # +1 / -1 per banshee tag, so circling doesn't flip direction every shot
    _orbit_direction: dict[int, float] = field(default_factory=dict)

    def execute(self, units: Union[list[Unit], Units], **kwargs) -> None:
        """Execute the Banshee harass.

        Keyword Arguments
        -----------------
        target : Point2
            Where to harass.
        repair_spot : Point2
            Where to wait for SCV repair when low on health.
        """
        if not units:
            self._repairing.clear()
            self._squad_engaging.clear()
            self._orbit_direction.clear()
            return

        target: Point2 = (
            kwargs["target"] if "target" in kwargs else self.ai.enemy_start_locations[0]
        )
        repair_spot: Point2 = (
            kwargs["repair_spot"] if "repair_spot" in kwargs else self.ai.start_location
        )

        self._update_repairing(units)
        alive_tags: set[int] = {u.tag for u in units}
        self._orbit_direction = {
            tag: d for tag, d in self._orbit_direction.items() if tag in alive_tags
        }
        engaging_tags: set[int] = self._update_engagement()

        near_enemy: dict[int, Units] = self.mediator.get_units_in_range(
            start_points=units,
            distances=12,
            query_tree=UnitTreeQueryType.AllEnemy,
            return_as_dict=True,
        )
        air_grid: np.ndarray = self.mediator.get_air_grid
        avoid_grid: np.ndarray = self.mediator.get_air_avoidance_grid
        cloak_done: bool = UpgradeId.BANSHEECLOAK in self.ai.state.upgrades

        for unit in units:
            close_enemy: list[Unit] = [
                u
                for u in near_enemy[unit.tag]
                if (not u.is_cloaked or u.is_cloaked and u.is_revealed)
                and (not u.is_burrowed or u.is_burrowed and u.is_visible)
                and not u.is_memory
                and not u.is_snapshot
                and u.type_id not in COMMON_UNIT_IGNORE_TYPES
            ]
            detected: bool = self.mediator.get_is_detected(unit=unit)
            safe: bool = self.mediator.is_position_safe(
                grid=air_grid, position=unit.position
            )
            cloaked: bool = unit.is_cloaked

            maneuver: CombatManeuver = CombatManeuver()
            # dodge storms, biles etc
            maneuver.add(KeepUnitSafe(unit=unit, grid=avoid_grid))

            cloaking_now: bool = False
            if (
                cloak_done
                and not cloaked
                and not safe
                and not detected
                and unit.energy >= CLOAK_ENERGY
                and AbilityId.BEHAVIOR_CLOAKON_BANSHEE in unit.abilities
            ):
                maneuver.add(UseAbility(AbilityId.BEHAVIOR_CLOAKON_BANSHEE, unit))
                cloaking_now = True
            # never uncloak manually, cloak stays on until energy runs out

            hidden: bool = (
                (cloaked or cloaking_now)
                and not detected
                and not (cloaked and unit.energy < LOW_ENERGY)
            )

            if unit.tag in self._repairing:
                grid: np.ndarray = avoid_grid if hidden else air_grid
                maneuver.add(
                    PathUnitToTarget(
                        unit=unit,
                        grid=grid,
                        target=repair_spot,
                        success_at_distance=3.0,
                    )
                )
                self.ai.register_behavior(maneuver)
                continue

            engaging: bool = unit.tag in engaging_tags
            exposed: bool = not safe and not hidden
            if exposed and not engaging:
                maneuver.add(KeepUnitSafe(unit=unit, grid=air_grid))
                self.ai.register_behavior(maneuver)
                continue

            ground: list[Unit] = [u for u in close_enemy if not u.is_flying]
            dangerous: list[Unit] = [
                u
                for u in ground
                if u.can_attack_air or u.type_id in ANTI_AIR_STRUCTURES
            ]
            workers: list[Unit] = [u for u in ground if u.type_id in WORKER_TYPES]
            others: list[Unit] = [
                u
                for u in ground
                if u.type_id not in ALL_STRUCTURES
                and u.type_id not in WORKER_TYPES
                and not u.can_attack_air
            ]

            # ignore plain structures while enemy units are around, anti air
            # structures stay targetable through `dangerous`
            units_near: bool = any(
                u.type_id not in ALL_STRUCTURES
                and (not u.is_flying or u.can_attack_air)
                for u in close_enemy
            )
            structures: list[Unit] = (
                []
                if units_near
                else [
                    u
                    for u in ground
                    if u.type_id in ALL_STRUCTURES
                    and u.type_id not in ANTI_AIR_STRUCTURES
                ]
            )

            # once the squad commits, stay on targets even before entering their range
            fighting_threats: bool = engaging and not hidden
            priorities: list[list[Unit]] = (
                [dangerous, workers, others]
                if fighting_threats
                else [workers, dangerous, others]
            )
            for group in [*priorities, structures]:
                if group:
                    maneuver.add(ShootTargetInRange(unit=unit, targets=group))

            # moves only, attack moving would auto target structures
            move_grid: np.ndarray = avoid_grid if hidden or engaging else air_grid
            # weapon reloading with a unit in range, circle it so the next shot
            # doesn't start from a standstill
            for group in priorities:
                if group and (in_range := cy_in_attack_range(unit, group)):
                    orbit_target: Unit = cy_pick_enemy_target(in_range)
                    radius: float = (
                        unit.ground_range
                        + unit.radius
                        + orbit_target.radius
                        - ORBIT_RANGE_MARGIN
                    )
                    if orbit := self._orbit_point(
                        unit, orbit_target.position, radius, move_grid
                    ):
                        maneuver.add(
                            PathUnitToTarget(unit=unit, grid=move_grid, target=orbit)
                        )
                    break

            army: list[Unit] = dangerous or others
            chase: list[Unit] = (
                army or workers
                if fighting_threats
                else workers or (army if engaging else [])
            )
            if chase:
                maneuver.add(
                    PathUnitToTarget(
                        unit=unit,
                        grid=move_grid,
                        target=cy_closest_to(unit.position, chase).position,
                    )
                )
            if cy_distance_to_squared(unit.position, target) < (
                (IDLE_ORBIT_RADIUS + ORBIT_STEP) ** 2
            ) and (
                orbit := self._orbit_point(unit, target, IDLE_ORBIT_RADIUS, move_grid)
            ):
                maneuver.add(PathUnitToTarget(unit=unit, grid=move_grid, target=orbit))
            maneuver.add(PathUnitToTarget(unit=unit, grid=move_grid, target=target))

            self.ai.register_behavior(maneuver)

    def _orbit_point(
        self, unit: Unit, centre: Point2, radius: float, grid: np.ndarray
    ) -> Optional[Point2]:
        """Point a little further round a circle about `centre`."""
        radius = max(1.0, radius)
        angle: float = atan2(unit.position.y - centre.y, unit.position.x - centre.x)
        step: float = ORBIT_STEP / radius
        direction: float = self._orbit_direction.get(unit.tag, 1.0)
        for d in (direction, -direction):
            point: Point2 = Point2(
                (
                    centre.x + radius * cos(angle + d * step),
                    centre.y + radius * sin(angle + d * step),
                )
            )
            if self.ai.in_map_bounds(point) and self.mediator.is_position_safe(
                grid=grid, position=point
            ):
                self._orbit_direction[unit.tag] = d
                return point
        return None

    def _update_repairing(self, units: Union[list[Unit], Units]) -> None:
        alive_tags: set[int] = {u.tag for u in units}
        self._repairing &= alive_tags
        for unit in units:
            if unit.health_percentage < RETREAT_HEALTH:
                self._repairing.add(unit.tag)
            elif (
                unit.tag in self._repairing
                and unit.health_percentage >= REPAIRED_HEALTH
            ):
                self._repairing.remove(unit.tag)

    def _update_engagement(self) -> set[int]:
        """Run the combat sim per squad, returns tags of banshees that should fight."""
        squads: list[UnitSquad] = self.mediator.get_squads(
            role=UnitRole.HARASSING_BANSHEE, squad_radius=SQUAD_RADIUS
        )
        self._squad_engaging = {
            squad.squad_id: self._squad_engaging.get(squad.squad_id, False)
            for squad in squads
        }
        engaging_tags: set[int] = set()
        for squad in squads:
            if self._squad_should_engage(squad):
                engaging_tags.update(squad.tags)
        return engaging_tags

    def _squad_should_engage(self, squad: UnitSquad) -> bool:
        squad_id: str = squad.squad_id
        harassers: list[Unit] = [
            u for u in squad.squad_units if u.tag not in self._repairing
        ]
        close_enemy: Units = self.mediator.get_units_in_range(
            start_points=[squad.squad_position],
            distances=15.0,
            query_tree=UnitTreeQueryType.AllEnemy,
        )[0]
        only_threats: list[Unit] = [
            u
            for u in close_enemy
            if (u.type_id not in ALL_STRUCTURES or u.type_id in ANTI_AIR_STRUCTURES)
            and u.type_id not in COMMON_UNIT_IGNORE_TYPES
        ]
        # nothing to fight, or nothing to fight with
        if not harassers or not only_threats:
            self._squad_engaging[squad_id] = False
            return False

        fight_result: EngagementResult = self.mediator.can_win_fight(
            own_units=harassers,
            enemy_units=only_threats,
            workers_do_no_damage=True,
        )

        # currently engaging, see if we should disengage
        if self._squad_engaging[squad_id]:
            if fight_result in DISENGAGE_THRESHOLD:
                self._squad_engaging[squad_id] = False
        # not engaging, check if we can
        elif fight_result in ENGAGE_THRESHOLD:
            self._squad_engaging[squad_id] = True
        return self._squad_engaging[squad_id]
