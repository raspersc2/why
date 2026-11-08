from ares import AresBot
from ares.behaviors.macro import BuildWorkers, ExpansionController
from ares.consts import (
    ALL_STRUCTURES,
    ID,
    LOSS_MARGINAL_OR_WORSE,
    TARGET,
    TOWNHALL_TYPES,
    VICTORY_DECISIVE_OR_BETTER,
    WORKER_TYPES,
    EngagementResult,
    UnitRole,
    UnitTreeQueryType,
)
from cython_extensions import (
    cy_center,
    cy_closest_to,
    cy_distance_to_squared,
    cy_towards,
)
from s2clientprotocol import raw_pb2
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units

from bot.combat.base_combat import BaseCombat
from bot.combat.ground_range_combat import GroundRangeCombat
from bot.consts import COMMON_UNIT_IGNORE_TYPES
from bot.openings.bio import STATIC_DEFENCE, Bio
from bot.openings.opening_base import OpeningBase

NUM_PROXY_RAX: int = 3
NUM_PROXY_SCVS: int = 2
MAX_BUNKERS: int = 2
BUNKER_CARGO: int = 4
CREW_SIZE: int = 3
# don't pull crew below this many miners, and keep training SCVs up to it
MIN_MINING_SCVS: int = 12
# after the transition one SCV stays to repair the bunkers
CONTAIN_CREW_SIZE: int = 1
# first bunker sits back, the follow up one is more aggressive
NAT_BUNKER_DISTANCES: tuple[float, float] = (9.0, 7.0)
RAMP_BUNKER_DISTANCES: tuple[float, float] = (5.0, 3.0)
# if a spot is unsafe, look this much further back, a few times
SPOT_SEARCH_STEP: float = 1.5
SPOT_SEARCH_STEPS: int = 4
SPOT_SEARCH_INTERVAL: float = 1.0
BUNKER_RADIUS: float = 1.5
# keep this far outside enemy weapon range
SPOT_SAFETY_MARGIN: float = 2.0
# marines inside an enemy bunker
ENEMY_BUNKER_RANGE: float = 6.0
PUSH_RANGE: float = 15.0
MIN_PUSH_MARINES: int = 6
PUSH_COOLDOWN: float = 20.0
# leaving the bunkers gives up their protection, so only go on a clear win
PUSH_THRESHOLD: set[EngagementResult] = VICTORY_DECISIVE_OR_BETTER
RETREAT_THRESHOLD: set[EngagementResult] = LOSS_MARGINAL_OR_WORSE
# bunkers up this long and we aren't pushing, we're only containing: macro up
CONTAIN_TIME: float = 90.0
# transition by then even if pushes keep going
RUSH_TIMEOUT: float = 360.0
ATTACK_SUPPLY: int = 60
CREW_ROLE: UnitRole = UnitRole.OFFENSIVE_REPAIR
# WorkerRush uses CONTROL_GROUP_ONE / EIGHT, and we may switch to it mid-game
BUNKER_MARINE_ROLE: UnitRole = UnitRole.CONTROL_GROUP_TWO


class BunkerRush(OpeningBase):
    _bio: OpeningBase
    _marine_combat: BaseCombat
    _proxy_location: Point2

    def __init__(self):
        super().__init__()
        self._proxy_complete: bool = False
        self._rush_over: bool = False
        self._bunker_started: bool = False
        self._bunker_spot: Point2 | None = None
        self._autocast_tags: set[int] = set()
        self._pushing: bool = False
        self._last_retreat_time: float = -PUSH_COOLDOWN
        self._transitioned: bool = False
        self._first_bunker_ready_time: float | None = None
        self._next_spot_search_time: float = 0.0

    @property
    def army_comp(self) -> dict:
        return {
            UnitTypeId.MARINE: {"proportion": 1.0, "priority": 0},
        }

    @property
    def upgrade_list(self) -> list[UpgradeId]:
        if len(self.ai.townhalls) < 2:
            return []
        upgrades = [
            UpgradeId.SHIELDWALL,
            UpgradeId.TERRANINFANTRYWEAPONSLEVEL1,
            UpgradeId.TERRANINFANTRYARMORSLEVEL1,
        ]
        if self.ai.supply_workers >= 48:
            upgrades.extend(
                [
                    UpgradeId.TERRANINFANTRYWEAPONSLEVEL2,
                    UpgradeId.TERRANINFANTRYARMORSLEVEL2,
                    UpgradeId.TERRANINFANTRYWEAPONSLEVEL3,
                    UpgradeId.TERRANINFANTRYARMORSLEVEL3,
                ]
            )
        return upgrades

    @property
    def _bunkers(self) -> list[Unit]:
        return self.ai.mediator.get_own_structures_dict[UnitTypeId.BUNKER]

    @property
    def _rush_position(self) -> Point2:
        if bunkers := self._bunkers:
            return cy_closest_to(self.ai.mediator.get_enemy_nat, bunkers).position
        if self._bunker_spot:
            return self._bunker_spot
        return Point2(
            cy_towards(
                self.ai.mediator.get_enemy_nat,
                self.ai.game_info.map_center,
                NAT_BUNKER_DISTANCES[0],
            )
        )

    async def on_start(self, ai: AresBot) -> None:
        await super().on_start(ai)
        self._bio = Bio()
        await self._bio.on_start(ai)
        self._marine_combat = GroundRangeCombat(ai, ai.config, ai.mediator)
        self._proxy_location = self._calculate_proxy_location()

    async def on_step(self) -> None:
        # save up for the bunker, otherwise macro spends everything on marines
        saving_for_bunker: bool = (
            not self._rush_over
            and not self._transitioned
            and self._bunker_spot is not None
            and not self._structure_at(self._bunker_spot)
        )
        if self.ai.build_order_runner.build_completed:
            if not saving_for_bunker:
                self._macro()
            elif self._num_mining_scvs < MIN_MINING_SCVS:
                # the bunker can wait for the economy
                self.ai.register_behavior(BuildWorkers(to_count=self._worker_target))

        await self._handle_proxy()

        if not self._rush_over:
            await self._handle_crew()
            self._update_push()
            self._garrison_marines()
            self._check_transition()
            if self._rush_finished():
                self._end_rush()
        else:
            self.ai.mediator.switch_roles(
                from_role=BUNKER_MARINE_ROLE, to_role=UnitRole.ATTACKING
            )

        marine_target: Point2 = (
            self.attack_target
            if self._rush_over or self._pushing
            else self._rush_position
        )
        await self._bio.on_step(target=marine_target)

    def on_unit_created(self, unit: Unit) -> None:
        if unit.type_id != UnitTypeId.MARINE:
            return
        role: UnitRole = (
            BUNKER_MARINE_ROLE
            if not self._rush_over and self._free_bunker_slots() > 0
            else UnitRole.ATTACKING
        )
        self.ai.mediator.assign_role(tag=unit.tag, role=role)

    async def _handle_proxy(self) -> None:
        all_rax_placed: bool = (
            len(self.ai.structures(UnitTypeId.BARRACKS)) >= NUM_PROXY_RAX
        )
        if all_rax_placed and not self._rush_over:
            # builders with nothing left to build join the bunker crew
            for scv in self.ai.mediator.get_units_from_role(role=UnitRole.PROXY_WORKER):
                if not scv.is_constructing_scv:
                    self.ai.mediator.assign_role(tag=scv.tag, role=CREW_ROLE)

        proxy_scvs_amount: int = NUM_PROXY_SCVS
        if self._proxy_complete:
            proxy_scvs_amount = 0
        elif all_rax_placed:
            # don't replace builders that moved to the crew
            proxy_scvs_amount = len(
                self.ai.mediator.get_units_from_role(role=UnitRole.PROXY_WORKER)
            )
        proxy_scvs: Units = self._handle_proxy_scv_assignment(
            proxy_scvs_amount, self._proxy_location
        )
        if proxy_scvs:
            await self.proxy_construction_manager.handle_construction(
                proxy_scvs, self._proxy_location, UnitTypeId.BARRACKS, NUM_PROXY_RAX
            )

        if (
            len(
                [
                    b
                    for b in self.ai.mediator.get_own_structures_dict[
                        UnitTypeId.BARRACKS
                    ]
                    if b.is_ready
                ]
            )
            >= NUM_PROXY_RAX
        ):
            self._proxy_complete = True

    async def _handle_crew(self) -> None:
        if not [
            b
            for b in self.ai.mediator.get_own_structures_dict[UnitTypeId.BARRACKS]
            if b.is_ready
        ]:
            return

        crew: Units = self.ai.mediator.get_units_from_role(role=CREW_ROLE)
        crew_size: int = CONTAIN_CREW_SIZE if self._transitioned else CREW_SIZE
        # proxy builders join once their barracks are done, leave room for them
        joining: int = len(
            self.ai.mediator.get_units_from_role(role=UnitRole.PROXY_WORKER)
        )
        if len(crew) + joining < crew_size:
            self._top_up_crew(crew_size - len(crew) - joining)
            crew = self.ai.mediator.get_units_from_role(role=CREW_ROLE)

        if new_tags := [c for c in crew if c.tag not in self._autocast_tags]:
            await self.ai.client.toggle_autocast(new_tags, AbilityId.EFFECT_REPAIR_SCV)
            self._autocast_tags.update(c.tag for c in new_tags)

        await self._update_bunker_spot(crew)

        self._sync_building_tracker(crew)
        # Ares controls crew members while they are in the building tracker
        tracker: dict = self.ai.mediator.get_building_tracker_dict
        busy: set[int] = {
            c.tag for c in crew if c.is_constructing_scv or c.tag in tracker
        }
        self._build_bunker(crew, busy)
        self._repair_defend_or_wait(crew, busy)

    @property
    def _num_mining_scvs(self) -> int:
        return len(
            self.ai.mediator.get_units_from_role(
                role=UnitRole.GATHERING, unit_type=UnitTypeId.SCV
            )
        )

    @property
    def _worker_target(self) -> int:
        # crew, proxy builders and SCVs out building don't mine
        return int(self.ai.supply_workers) - self._num_mining_scvs + MIN_MINING_SCVS

    def _top_up_crew(self, needed: int) -> None:
        needed = min(needed, self._num_mining_scvs - MIN_MINING_SCVS)
        if needed <= 0:
            return
        # mining SCVs near the proxy (sent by Ares to finish a barracks) are closest
        nearby: list[Unit] = sorted(
            [
                w
                for w in self.ai.mediator.get_units_from_role(
                    role=UnitRole.GATHERING, unit_type=UnitTypeId.SCV
                )
                if cy_distance_to_squared(w.position, self._proxy_location) < 900.0
            ],
            key=lambda w: cy_distance_to_squared(w.position, self._proxy_location),
        )
        for worker in nearby[:needed]:
            self.ai.mediator.assign_role(tag=worker.tag, role=CREW_ROLE)
            needed -= 1

        for _ in range(needed):
            if worker := self.ai.mediator.select_worker(
                target_position=self._proxy_location
            ):
                self.ai.mediator.assign_role(tag=worker.tag, role=CREW_ROLE)

    async def _update_bunker_spot(self, crew: Units) -> None:
        if self._bunker_spot:
            if self._structure_at(self._bunker_spot):
                # bunker started, pick the next spot on a later step
                self._bunker_started = True
                self._bunker_spot = None
                return
            if self._spot_is_safe(self._bunker_spot):
                return
            # the enemy got there first, find somewhere else
            self._abandon_bunker_spot()

        if (
            len(self._bunkers) >= MAX_BUNKERS
            or not crew
            or self.ai.time < self._next_spot_search_time
        ):
            return

        enemy_nat: Point2 = self.ai.mediator.get_enemy_nat
        # wait until we can see the natural
        if (
            cy_distance_to_squared(cy_closest_to(enemy_nat, crew).position, enemy_nat)
            > 225.0
        ):
            return

        nat_taken: bool = any(
            s.type_id in TOWNHALL_TYPES
            and cy_distance_to_squared(s.position, enemy_nat) < 36.0
            for s in self.ai.enemy_structures
        )
        index: int = min(len(self._bunkers), MAX_BUNKERS - 1)
        if nat_taken:
            anchor: Point2 = enemy_nat
            distance: float = NAT_BUNKER_DISTANCES[index]
        else:
            # contain a one base opponent at the bottom of their ramp
            anchor: Point2 = self.ai.mediator.get_enemy_ramp.bottom_center
            distance: float = RAMP_BUNKER_DISTANCES[index]

        self._next_spot_search_time = self.ai.time + SPOT_SEARCH_INTERVAL
        for step in range(SPOT_SEARCH_STEPS):
            near: Point2 = Point2(
                cy_towards(
                    anchor,
                    self.ai.game_info.map_center,
                    distance + step * SPOT_SEARCH_STEP,
                )
            )
            spot: Point2 | None = await self.ai.find_placement(
                UnitTypeId.BUNKER,
                near,
                max_distance=3,
                random_alternative=False,
                placement_step=1,
            )
            if spot and self._spot_is_safe(spot):
                self._bunker_spot = spot
                return

    def _spot_is_safe(self, spot: Point2) -> bool:
        """Nothing but workers can shoot at a bunker here."""
        for enemy in self.ai.mediator.get_units_in_range(
            start_points=[spot],
            distances=15.0,
            query_tree=UnitTreeQueryType.AllEnemy,
        )[0]:
            if (
                enemy.type_id in WORKER_TYPES
                or enemy.type_id in COMMON_UNIT_IGNORE_TYPES
            ):
                continue
            weapon_range: float = (
                ENEMY_BUNKER_RANGE
                if enemy.type_id == UnitTypeId.BUNKER
                else enemy.ground_range
            )
            if weapon_range <= 0.0:
                continue
            reach: float = (
                weapon_range + enemy.radius + BUNKER_RADIUS + SPOT_SAFETY_MARGIN
            )
            if cy_distance_to_squared(enemy.position, spot) < reach**2:
                return False
        return True

    def _abandon_bunker_spot(self) -> None:
        spot: Point2 = self._bunker_spot
        self._bunker_spot = None
        for tag, info in list(self.ai.mediator.get_building_tracker_dict.items()):
            if (
                info[ID] == UnitTypeId.BUNKER
                and cy_distance_to_squared(info[TARGET].position, spot) < 2.25
            ):
                self._remove_from_building_tracker(tag)
                if builder := self.ai.unit_tag_dict.get(tag):
                    builder.stop()

    def _sync_building_tracker(self, crew: Units) -> None:
        """Stop Ares pulling mining SCVs over to our bunkers."""
        tracker: dict = self.ai.mediator.get_building_tracker_dict
        crew_tags: set[int] = {c.tag for c in crew}
        free_crew: list[Unit] = [c for c in crew if c.tag not in tracker]
        for tag, info in list(tracker.items()):
            if info[ID] != UnitTypeId.BUNKER:
                continue
            target: Point2 = info[TARGET].position
            if cy_distance_to_squared(target, self.ai.start_location) < 900.0:
                # spot was blocked so Ares moved the bunker to our main, pick another
                self._remove_from_building_tracker(tag)
                self._bunker_spot = None
                if tag not in crew_tags:
                    self.ai.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)
            elif tag not in crew_tags and free_crew:
                # Ares replaced a dead builder with a mining SCV, use the crew instead
                scv: Unit = cy_closest_to(target, free_crew)
                free_crew.remove(scv)
                tracker[scv.tag] = tracker.pop(tag)
                self.ai.mediator.assign_role(tag=tag, role=UnitRole.GATHERING)

    def _remove_from_building_tracker(self, tag: int) -> None:
        tracker: dict = self.ai.mediator.get_building_tracker_dict
        if info := tracker.pop(tag, None):
            self.ai.mediator.get_building_counter[info[ID]] -= 1

    def _build_bunker(self, crew: Units, busy: set[int]) -> None:
        if not self._bunker_spot or self._structure_at(self._bunker_spot):
            return
        spot: Point2 = self._bunker_spot
        tracker: dict = self.ai.mediator.get_building_tracker_dict
        if any(
            info[ID] == UnitTypeId.BUNKER
            and cy_distance_to_squared(info[TARGET].position, spot) < 2.25
            for info in tracker.values()
        ):
            return
        free: list[Unit] = [c for c in crew if c.tag not in busy]
        if not free:
            return

        # going through Ares' building tracker stops it sending a mining SCV
        # to "recover" an unfinished structure it doesn't know about
        builder: Unit = cy_closest_to(spot, free)
        if self.ai.mediator.build_with_specific_worker(
            worker=builder,
            structure_type=UnitTypeId.BUNKER,
            pos=spot,
            assign_role=False,
        ):
            busy.add(builder.tag)

    def _repair_defend_or_wait(self, crew: Units, busy: set[int]) -> None:
        free: list[Unit] = [c for c in crew if c.tag not in busy]
        if not free:
            return

        damaged: list[Unit] = [
            b for b in self._bunkers if b.is_ready and b.health_percentage < 1.0
        ]
        near_enemy: dict[int, Units] = self.ai.mediator.get_units_in_range(
            start_points=free,
            distances=5.0,
            query_tree=UnitTreeQueryType.EnemyGround,
            return_as_dict=True,
        )
        rush_position: Point2 = self._rush_position
        wait_position: Point2 = Point2(
            cy_towards(rush_position, self.ai.game_info.map_center, 2.5)
        )

        for scv in free:
            if damaged:
                if not scv.is_repairing:
                    scv(
                        AbilityId.EFFECT_REPAIR_SCV,
                        cy_closest_to(scv.position, damaged),
                    )
                continue

            if enemy_workers := [
                u for u in near_enemy[scv.tag] if u.type_id in WORKER_TYPES
            ]:
                scv.attack(cy_closest_to(scv.position, enemy_workers))
                continue

            if cy_distance_to_squared(scv.position, wait_position) > 4.0:
                scv.move(wait_position)

    def _update_push(self) -> None:
        """Leave the bunkers while the fight looks favourable."""
        ready_bunkers: list[Unit] = [b for b in self._bunkers if b.is_ready]
        outside: Units = self.ai.mediator.get_units_from_role(role=BUNKER_MARINE_ROLE)
        anchors: list[Unit] = [*outside, *ready_bunkers]
        loaded: list[Unit] = [
            p for b in ready_bunkers for p in self._passengers_as_units(b)
        ]
        helpers: list[Unit] = [
            m
            for m in self.ai.mediator.get_units_from_role(
                role=UnitRole.ATTACKING, unit_type=UnitTypeId.MARINE
            )
            if any(
                cy_distance_to_squared(m.position, a.position) < PUSH_RANGE**2
                for a in anchors
            )
        ]
        own: list[Unit] = [*outside, *loaded, *helpers]
        if not own:
            self._pushing = False
            return
        if not self._pushing and (
            len(own) < MIN_PUSH_MARINES
            or self.ai.time - self._last_retreat_time < PUSH_COOLDOWN
        ):
            return

        # also look where the push is headed, so we don't walk into an army we saw
        start_points: list[Point2] = [a.position for a in anchors]
        start_points.append(self.attack_target)
        enemies: dict[int, Unit] = {
            u.tag: u
            for units in self.ai.mediator.get_units_in_range(
                start_points=start_points,
                distances=PUSH_RANGE,
                query_tree=UnitTreeQueryType.AllEnemy,
            )
            for u in units
            if (u.type_id not in ALL_STRUCTURES or u.type_id in STATIC_DEFENCE)
            and u.type_id not in COMMON_UNIT_IGNORE_TYPES
        }
        result: EngagementResult = self.ai.mediator.can_win_fight(
            own_units=Units(own, self.ai),
            enemy_units=Units(list(enemies.values()), self.ai),
            workers_do_no_damage=True,
        )
        if self._pushing:
            if result in RETREAT_THRESHOLD:
                self._pushing = False
                self._last_retreat_time = self.ai.time
        elif result in PUSH_THRESHOLD:
            self._pushing = True

    def _passengers_as_units(self, bunker: Unit) -> list[Unit]:
        """Loaded marines aren't units, stand them in at the bunker for the sim."""
        units: list[Unit] = []
        for passenger in bunker._proto.passengers:
            proto = raw_pb2.Unit()
            proto.CopyFrom(bunker._proto)
            proto.ClearField("passengers")
            proto.tag = passenger.tag
            proto.unit_type = passenger.unit_type
            proto.health = passenger.health
            proto.health_max = passenger.health_max
            proto.shield = passenger.shield
            proto.shield_max = passenger.shield_max
            proto.energy = passenger.energy
            proto.energy_max = passenger.energy_max
            units.append(Unit(proto, self.ai))
        return units

    def _garrison_marines(self) -> None:
        ready_bunkers: list[Unit] = [b for b in self._bunkers if b.is_ready]
        marines: Units = self.ai.mediator.get_units_from_role(role=BUNKER_MARINE_ROLE)
        outside: list[Unit] = []

        if self._pushing:
            for bunker in ready_bunkers:
                if bunker.cargo_used > 0:
                    bunker(AbilityId.UNLOADALL_BUNKER)
            outside = list(marines)
        else:
            space: dict[int, int] = {
                b.tag: b.cargo_max - b.cargo_used for b in ready_bunkers
            }
            for marine in marines:
                if open_bunkers := [b for b in ready_bunkers if space[b.tag] > 0]:
                    bunker: Unit = cy_closest_to(marine.position, open_bunkers)
                    marine(AbilityId.SMART, bunker)
                    space[bunker.tag] -= 1
                else:
                    outside.append(marine)

        if not outside:
            return
        # pushing, or no bunker to hide in: fight like bio does (kites melee units)
        near_enemy: dict[int, Unit] = {
            u.tag: u
            for units in self.ai.mediator.get_units_in_range(
                start_points=outside,
                distances=12.0,
                query_tree=UnitTreeQueryType.AllEnemy,
            )
            for u in units
        }
        self._marine_combat.execute(
            outside,
            everything_near_squad=list(near_enemy.values()),
            target=self.attack_target if self._pushing else self._rush_position,
            can_engage=True,
            squad_position=Point2(cy_center(outside)),
        )

    def _free_bunker_slots(self) -> int:
        return (
            BUNKER_CARGO * MAX_BUNKERS
            - len(self.ai.mediator.get_units_from_role(role=BUNKER_MARINE_ROLE))
            - sum(b.cargo_used for b in self._bunkers)
        )

    def _check_transition(self) -> None:
        if self._transitioned:
            return
        if self._first_bunker_ready_time is None:
            if any(b.is_ready for b in self._bunkers):
                self._first_bunker_ready_time = self.ai.time
            elif self.ai.time <= RUSH_TIMEOUT:
                return
        if self.ai.time > RUSH_TIMEOUT or (
            not self._pushing
            and self.ai.time - self._first_bunker_ready_time > CONTAIN_TIME
        ):
            self._transition()

    def _transition(self) -> None:
        """Keep the bunkers as a contain and macro up behind them."""
        self._transitioned = True
        tracker: dict = self.ai.mediator.get_building_tracker_dict
        crew: Units = self.ai.mediator.get_units_from_role(role=CREW_ROLE)
        building: set[int] = {
            c.tag for c in crew if c.is_constructing_scv or c.tag in tracker
        }
        keep: int = CONTAIN_CREW_SIZE - len(building)
        for scv in crew:
            if scv.tag in building:
                continue
            if keep > 0:
                keep -= 1
                continue
            scv.stop()
            self.ai.mediator.assign_role(tag=scv.tag, role=UnitRole.GATHERING)

    def _rush_finished(self) -> bool:
        if self._transitioned and self.ai.supply_army >= ATTACK_SUPPLY:
            return True
        return (
            self._bunker_started
            and not self._bunkers
            and not self.ai.mediator.get_units_from_role(role=CREW_ROLE)
        )

    def _end_rush(self) -> None:
        self._rush_over = True
        self._bunker_spot = None
        for bunker in self._bunkers:
            if not bunker.is_ready:
                # also frees the worker Ares has building it
                self.ai.mediator.cancel_structure(structure=bunker)
            elif bunker.cargo_used > 0:
                bunker(AbilityId.UNLOADALL_BUNKER)
        for tag, info in list(self.ai.mediator.get_building_tracker_dict.items()):
            if info[ID] == UnitTypeId.BUNKER:
                self._remove_from_building_tracker(tag)
        # otherwise a queued bunker build order still goes through
        for scv in self.ai.mediator.get_units_from_role(role=CREW_ROLE):
            scv.stop()
        self.ai.mediator.switch_roles(from_role=CREW_ROLE, to_role=UnitRole.GATHERING)
        self.ai.mediator.switch_roles(
            from_role=BUNKER_MARINE_ROLE, to_role=UnitRole.ATTACKING
        )

    def _structure_at(self, position: Point2) -> bool:
        return any(
            cy_distance_to_squared(s.position, position) < 2.25 for s in self._bunkers
        )

    def _macro(self) -> None:
        if self._transitioned or self._rush_over:
            if len(self.ai.townhalls) < 2 and self.ai.mediator.is_position_safe(
                grid=self.ai.mediator.get_ground_grid,
                position=self.ai.mediator.get_own_nat,
            ):
                # save up until the CC is placed, otherwise marines take every mineral
                self.ai.register_behavior(ExpansionController(to_count=2))
                return
            self._generic_macro_plan(
                self.army_comp,
                self.ai.start_location,
                self.upgrade_list,
                add_hellions=False,
                upgrade_to_pfs=False,
                num_gas_buildings=1 if len(self.ai.townhalls) < 2 else 2,
            )
            return

        own_rax = self.ai.mediator.get_own_structures_dict[UnitTypeId.BARRACKS]
        self._generic_macro_plan(
            self.army_comp,
            self.ai.start_location,
            self.upgrade_list,
            add_hellions=False,
            add_upgrades=True,
            can_expand=self.ai.minerals > 400,
            freeflow_mode=True,
            upgrade_to_pfs=False,
            num_gas_buildings=0 if len(self.ai.townhalls) < 2 else 1,
            num_one_base_workers=self._worker_target,
            production_controller_enabled=len(self.ai.townhalls) > 1,
            can_add_orbital=self.ai.minerals >= 200
            or len([r for r in own_rax if r.is_ready and not r.is_active]) == 0,
            add_production_at_bank=(550, 0),
        )
