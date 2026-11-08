from ares import AresBot
from ares.consts import TOWNHALL_TYPES, WORKER_TYPES, UnitRole, UnitTreeQueryType
from cython_extensions import (
    cy_center,
    cy_closest_to,
    cy_distance_to_squared,
    cy_towards,
    cy_unit_pending,
)
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.banshee_harass import BansheeHarass
from bot.combat.base_combat import BaseCombat
from bot.openings.bio import Bio
from bot.openings.opening_base import OpeningBase

CLOAK_PROGRESS_TO_HARASS: float = 0.3
MARINE_ATTACK_SUPPLY: int = 30


class CloakBanshee(OpeningBase):
    _bio: OpeningBase
    _banshee_harass: BaseCombat
    _repair_spot: Point2

    def __init__(self):
        super().__init__()
        self._harass_started: bool = False
        self._harass_index: int = 0

    @property
    def army_comp(self) -> dict:
        return {
            UnitTypeId.BANSHEE: {"proportion": 0.7, "priority": 0},
            UnitTypeId.MARINE: {"proportion": 0.3, "priority": 1},
        }

    @property
    def upgrade_list(self) -> list[UpgradeId]:
        return [UpgradeId.BANSHEECLOAK, UpgradeId.BANSHEESPEED]

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._bio = Bio()
        await self._bio.on_start(ai)
        self._banshee_harass = BansheeHarass(ai, ai.config, ai.mediator)
        self._repair_spot = Point2(
            cy_towards(ai.start_location, ai.game_info.map_center, 4.0)
        )

    async def on_step(self) -> None:
        if self.ai.build_order_runner.build_completed:
            self._macro()

        # general repair hands healed units back as attackers
        for banshee in self.ai.mediator.get_units_from_role(
            role=UnitRole.ATTACKING, unit_type=UnitTypeId.BANSHEE
        ):
            self.ai.mediator.assign_role(
                tag=banshee.tag, role=UnitRole.HARASSING_BANSHEE
            )

        if (
            not self._harass_started
            and self.ai.already_pending_upgrade(UpgradeId.BANSHEECLOAK)
            > CLOAK_PROGRESS_TO_HARASS
        ):
            self._harass_started = True

        banshees: Units = self.ai.mediator.get_units_from_role(
            role=UnitRole.HARASSING_BANSHEE
        )
        banshee_target: Point2 = (
            self._harass_target(banshees)
            if self._harass_started
            else self.ai.main_base_ramp.top_center
        )
        self._banshee_harass.execute(
            banshees, target=banshee_target, repair_spot=self._repair_spot
        )

        marine_target: Point2 = (
            self.attack_target
            if self.ai.supply_army >= MARINE_ATTACK_SUPPLY
            else self.ai.main_base_ramp.top_center
        )
        await self._bio.on_step(target=marine_target)

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id == UnitTypeId.BANSHEE:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.HARASSING_BANSHEE)
        elif unit.type_id == UnitTypeId.MARINE:
            self.ai.mediator.assign_role(tag=unit.tag, role=UnitRole.ATTACKING)

    def _macro(self) -> None:
        self._add_starport_techlabs()
        banshees_present: bool = bool(
            cy_unit_pending(self.ai, UnitTypeId.BANSHEE)
            or self.ai.mediator.get_own_army_dict[UnitTypeId.BANSHEE]
        )
        self._generic_macro_plan(
            self.army_comp,
            self.ai.start_location,
            self.upgrade_list,
            add_hellions=False,
            can_expand=banshees_present,
            upgrade_to_pfs=False,
        )

    def _add_starport_techlabs(self) -> None:
        # banshees need a techlab, and the build order's addon swap only covers the
        # first starport
        if not self.ai.can_afford(UnitTypeId.STARPORTTECHLAB):
            return
        for starport in self.ai.mediator.get_own_structures_dict[UnitTypeId.STARPORT]:
            if starport.is_ready and starport.is_idle and not starport.has_add_on:
                starport.build(UnitTypeId.STARPORTTECHLAB)
                return

    def _harass_target(self, banshees: Units) -> Point2:
        candidates: list[Point2] = self._mineral_line_candidates()
        undetected: list[Point2] = [
            c for c in candidates if not self.ai.mediator.get_is_detected(unit=c)
        ]
        if not undetected:
            return self.attack_target

        self._harass_index %= len(undetected)
        target: Point2 = undetected[self._harass_index]

        # arrived and nothing left to shoot here, try the next base
        if banshees and len(undetected) > 1:
            closest: Unit = cy_closest_to(target, banshees)
            if cy_distance_to_squared(closest.position, target) < 36.0:
                near_workers: list[Unit] = [
                    u
                    for u in self.ai.mediator.get_units_in_range(
                        start_points=[target],
                        distances=10.0,
                        query_tree=UnitTreeQueryType.EnemyGround,
                    )[0]
                    if u.type_id in WORKER_TYPES
                ]
                if not near_workers:
                    self._harass_index = (self._harass_index + 1) % len(undetected)
                    target = undetected[self._harass_index]

        return target

    def _mineral_line_candidates(self) -> list[Point2]:
        enemy_main: Point2 = self.ai.enemy_start_locations[0]
        bases: list[Point2] = [
            th.position
            for th in self.ai.enemy_structures
            if th.type_id in TOWNHALL_TYPES
        ]
        if not bases:
            bases = [enemy_main, self.ai.mediator.get_enemy_nat]
        bases.sort(key=lambda b: cy_distance_to_squared(b, enemy_main))

        candidates: list[Point2] = []
        for base in bases:
            minerals: list[Unit] = [
                mf
                for mf in self.ai.mineral_field
                if cy_distance_to_squared(mf.position, base) < 100.0
            ]
            candidates.append(Point2(cy_center(minerals)) if minerals else base)
        return candidates
