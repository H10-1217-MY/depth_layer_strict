"""Safe greedy baseline for the SIGNATE ULD packing simulator.

The agent uses only NumPy and the exact container / packed-item metadata supplied
in the observation.  It searches axis-aligned grid positions, computes a stable
support height, checks the LD3 half-space constraints, and conservatively
approximates the simulator's two-stage transport path.
"""

from __future__ import annotations

import math
import time
from typing import Any, Iterable

import numpy as np


_ORIENTED_DIMS = (
    (0, 1, 2),  # [L, W, H]
    (0, 2, 1),  # [L, H, W]
    (2, 1, 0),  # [H, W, L]
    (1, 0, 2),  # [W, L, H]
    (1, 2, 0),  # [W, H, L]
    (2, 0, 1),  # [H, L, W]
)


class Agent:
    """Vertical-VM with a conservative upper selection layer.

    V18 freezes V14's lower placement strategy. In staged multi-item mode only,
    it examines a few near-tied current actions and performs a one-step virtual
    rollout with the same Vertical-VM engine. The upper layer prefers actions
    that leave more of the next visible baggage placeable. Route mode, strict
    geometry, dense recovery and fallback remain identical to V14.
    """

    def __init__(self, module_path: str):
        self.module_path = module_path
        self.num_containers = 0
        self.lookahead_k = 1
        self.optimize_enabled = False

        # Match the public evaluator conservatively.
        self.inclusion_margin = -0.008
        self.transport_margin = 0.018
        self.wall_gap = 0.010
        self.floor_gap = 0.008
        self.stack_gap = 0.003
        self.shelf_drop_gap = 0.055
        self.grid_step = 0.045

        # Keep a margin below the official 8-second online limit.
        self.policy_budget = 7.0

        # Route-preservation weights used only when the visible pool has one
        # item. With a larger pool, V1's original selection was substantially
        # stronger on the public scene, so V6 preserves it exactly.
        self.route_shadow_weight = 11.0
        self.route_projection_weight = 2.5

        # V8 role/stage weights are deliberately modest.  They guide V6 rather
        # than replacing its proven placement score.
        self.foundation_role_weight = 0.24
        self.rectifier_role_weight = 0.15
        self.filler_reserve_penalty = 0.24
        self.filler_cavity_reward = 0.18
        self.edge_alignment_weight = 0.08
        self.level_alignment_weight = 0.10

        # Lane-Height V1.
        self.lane_count = 5
        self.height_map_step = 0.050
        self.height_route_margin = 0.010
        self.entry_depth_fraction = 0.36
        self.lane_touch_scale = 0.090

        # Candidate score additions. Lower remains better.
        self.lane_depth_weight = 0.42
        self.lane_touch_weight = 0.38
        self.lane_gap_weight = 0.58
        self.front_high_weight = 0.92
        self.cross_flat_gain_weight = 0.72
        self.cross_flat_loss_weight = 0.88
        self.entry_block_weight = 0.92
        self.route_narrow_weight = 0.72

        # Vertical-VM V1.
        self.vm_grid_rescue_fraction = 0.52
        self.vm_pair_height_tolerance = 0.025
        self.vm_pair_gap_tolerance = 0.045
        self.vertical_zone_count = 4
        self.vertical_back_start = 0.52
        self.vertical_active_height = 0.78
        self.vertical_top_support_min = 0.82

        # Height cost is reduced only for a broad, stable stack in the back.
        self.vertical_height_weight_floor = 7.50
        self.vertical_height_weight_stack_back = 3.85
        self.vertical_height_weight_stack_other = 6.35

        # Lower is better. Rewards are subtracted, risks are added.
        self.vertical_connect_weight = 1.05
        self.vertical_bridge_weight = 0.30
        self.vertical_platform_weight = 0.24
        self.vertical_active_zone_weight = 0.30
        self.vertical_vm_anchor_weight = 0.14
        self.vertical_front_wall_weight = 1.30
        self.vertical_tower_weight = 0.90
        self.vertical_zone_spread_weight = 0.36
        self.vertical_new_zone_weight = 0.30
        self.vertical_adjustment_limit = 1.70

        # V18 upper-layer U. It may rerank only near-tied V14 actions.
        self.rollout_top_actions = 3
        self.rollout_next_items = 3
        self.rollout_current_window = 0.34
        self.rollout_grid_points = 240
        self.rollout_budget = 2.15
        self.rollout_deadend_weight = 0.66
        self.rollout_volume_reward = 0.28
        self.rollout_quality_weight = 0.16
        self.rollout_adjustment_limit = 0.40
        self.rollout_switch_margin = 0.035

    def get_init_states(self, init_states: dict):
        self.optimize_enabled = bool(init_states.get("optimize", False))
        self.lookahead_k = int(init_states.get("lookahead_k", 1))
        self.num_containers = len(init_states.get("container_list", []))
        return True

    def optimize(self, item_list: list):
        """Build a rigid rectangular base before consuming filler baggage.

        The public item geometry is cuboidal, so "rectangularisation" means
        placing hard baggage with a large possible footprint and low possible
        height first.  Soft and small baggage is retained for later gaps.
        """

        volumes = [self._volume(item) for item in item_list] or [1.0]
        masses = [float(item.get("mass", 0.0)) for item in item_list] or [1.0]
        median_volume = float(np.median(volumes))
        median_mass = float(np.median(masses))

        def key(item: dict) -> tuple:
            soft = bool(item.get("is_soft", False))
            priority = bool(item.get("is_prioritized", False))
            volume = self._volume(item)
            mass = float(item.get("mass", 0.0))
            dims = sorted(
                (
                    float(item["length"]),
                    float(item["width"]),
                    float(item["height"]),
                )
            )
            min_height = dims[0]
            max_footprint = dims[1] * dims[2]
            role = self._item_role(
                item,
                median_volume=median_volume,
                median_mass=median_mass,
            )
            role_rank = {"foundation": 0, "rectifier": 1, "filler": 2}[role]

            # Preserve V6's safety ordering:
            # ordinary hard -> priority hard -> ordinary soft -> priority soft.
            safety_group = (2 if soft else 0) + (1 if priority else 0)
            return (
                safety_group,
                role_rank,
                -max_footprint,
                min_height,
                -mass,
                -volume,
                int(item["index"]),
            )

        return [int(item["index"]) for item in sorted(item_list, key=key)]

    def policy(self, observation: dict):
        pool = observation.get("pool_list", [])
        containers = observation.get("container_list", [])
        depth_maps = observation.get("depth_map")
        if not pool or not containers:
            return self._fallback_action()

        started = time.perf_counter()
        deadline = started + self.policy_budget
        route_mode = self.lookahead_k <= 1
        mode_name = (
            "route-vertical" if route_mode else "staged-vertical"
        )

        volumes = [self._volume(item) for item in pool]
        masses = [float(item.get("mass", 0.0)) for item in pool]
        median_volume = float(np.median(volumes)) if volumes else 1.0
        median_mass = float(np.median(masses)) if masses else 1.0

        item_order = sorted(
            range(len(pool)),
            key=lambda i: (
                bool(pool[i].get("is_soft", False)),
                bool(pool[i].get("is_prioritized", False)),
                -self._volume(pool[i]),
                -float(pool[i].get("mass", 0.0)),
            ),
        )

        candidate_cache: dict[tuple, tuple | None] = {}
        records: list[tuple] = []

        for item_idx in item_order:
            if time.perf_counter() >= deadline:
                break
            item = pool[item_idx]

            for container_idx, container in enumerate(containers):
                if time.perf_counter() >= deadline:
                    break

                route_depth = (
                    self._container_depth(depth_maps, container_idx)
                    if route_mode
                    else None
                )
                sig = (
                    self._item_signature(item),
                    int(container_idx),
                    "vertical-strict",
                    bool(route_mode),
                )
                if sig not in candidate_cache:
                    candidate_cache[sig] = self._best_for_item_container(
                        item,
                        container,
                        min_support=0.80,
                        max_grid_points=1250,
                        deadline=deadline,
                        route_depth=route_depth,
                        use_lane_height=True,
                    )
                candidate = candidate_cache[sig]
                if candidate is None:
                    continue

                (
                    place_score,
                    pos,
                    orientation,
                    depth_score,
                    lane_touch,
                    lane_gap,
                    front_high,
                    x_flat_gain,
                    entry_penalty,
                    route_margin,
                    lane_adjustment,
                    vm_kind,
                    vertical_connect,
                    vertical_bridge,
                    vertical_platform,
                    vertical_tower,
                    vertical_wall,
                    vertical_active,
                    vertical_zones,
                    vertical_adjustment,
                ) = candidate

                volume = self._volume(item)
                mass = float(item.get("mass", 0.0))
                soft = bool(item.get("is_soft", False))
                priority = bool(item.get("is_prioritized", False))
                priority_container = bool(
                    container.get("is_prioritized", False)
                )

                total_score = place_score - 1.8 * volume - 0.006 * mass
                if soft:
                    total_score += 0.20
                if priority:
                    total_score += -0.60 if priority_container else 0.55
                elif priority_container:
                    total_score += 0.25

                role = self._item_role(
                    item,
                    median_volume=median_volume,
                    median_mass=median_mass,
                )
                stage_info = self._container_stage(container)
                phase = str(stage_info["phase"])
                adjustment = 0.0
                alignment = 0.0
                cavity = 0.0

                if not route_mode:
                    adjustment, alignment, cavity = (
                        self._structural_selection_adjustment(
                            item=item,
                            container=container,
                            pos=pos,
                            orientation=orientation,
                            role=role,
                            stage_info=stage_info,
                            median_volume=median_volume,
                            median_mass=median_mass,
                        )
                    )
                    total_score += adjustment

                action = {
                    "item_idx": int(item_idx),
                    "container_idx": int(container_idx),
                    "place_pos": np.asarray(pos, dtype=np.float32),
                    "orientation": int(orientation),
                }
                records.append(
                    (
                        float(total_score),
                        action,
                        role,
                        phase,
                        float(adjustment),
                        float(alignment),
                        float(cavity),
                        float(depth_score),
                        float(lane_touch),
                        float(lane_gap),
                        float(front_high),
                        float(x_flat_gain),
                        float(entry_penalty),
                        float(route_margin),
                        float(lane_adjustment),
                        str(vm_kind),
                        float(vertical_connect),
                        float(vertical_bridge),
                        float(vertical_platform),
                        float(vertical_tower),
                        float(vertical_wall),
                        float(vertical_active),
                        float(vertical_zones),
                        float(vertical_adjustment),
                    )
                )

        if records:
            records.sort(key=lambda row: row[0])
            selected_record = records[0]
            rollout_info = {
                "used": False,
                "rank": 0,
                "adjustment": 0.0,
                "feasible": 0,
                "sampled": 0,
                "volume_fraction": 0.0,
                "future_best": float("inf"),
            }

            if not route_mode and len(records) > 1:
                selected_record, rollout_info = (
                    self._select_with_one_step_rollout(
                        records=records,
                        pool=pool,
                        containers=containers,
                        item_order=item_order,
                        deadline=deadline,
                    )
                )

            (
                _, action, role, phase, adjustment, alignment, cavity,
                depth_score, lane_touch, lane_gap, front_high, x_flat_gain,
                entry_penalty, route_margin, lane_adjustment,
                vm_kind, vertical_connect, vertical_bridge,
                vertical_platform, vertical_tower, vertical_wall,
                vertical_active, vertical_zones, vertical_adjustment,
            ) = selected_record
            chosen = pool[action["item_idx"]]
            print(
                f"[greedy_v18_rollout_vm] {mode_name} strict "
                f"item={chosen.get('index')} pool={action['item_idx']} "
                f"c={action['container_idx']} orn={action['orientation']} "
                f"role={role} phase={phase} shape={adjustment:+.3f} "
                f"align={alignment:.2f} cavity={cavity:.2f} "
                f"depth={depth_score:.2f} touch={lane_touch:.2f} "
                f"gap={lane_gap:.2f} front_high={front_high:.2f} "
                f"xflat={x_flat_gain:+.3f} entry={entry_penalty:.2f} "
                f"route_margin={route_margin:.3f} "
                f"lane={lane_adjustment:+.3f} vm={vm_kind} "
                f"vconnect={vertical_connect:.2f} "
                f"bridge={vertical_bridge:.2f} "
                f"platform={vertical_platform:.2f} "
                f"tower={vertical_tower:.2f} wall={vertical_wall:.2f} "
                f"active={vertical_active:.2f} zones={vertical_zones:.0f} "
                f"vertical={vertical_adjustment:+.3f} "
                f"U={int(rollout_info['used'])} "
                f"Urank={int(rollout_info['rank'])} "
                f"Uadj={rollout_info['adjustment']:+.3f} "
                f"Ufeas={int(rollout_info['feasible'])}/"
                f"{int(rollout_info['sampled'])} "
                f"Uvol={rollout_info['volume_fraction']:.2f} "
                f"elapsed={time.perf_counter()-started:.3f}s",
                flush=True,
            )
            return action

        # Dense recovery keeps V12's 68% support threshold, while the vertical
        # risk filters still reject clear needle towers.
        old_step = self.grid_step
        try:
            self.grid_step = 0.030
            dense_cache: dict[tuple, tuple | None] = {}
            dense_records: list[tuple] = []

            for item_idx in item_order:
                if time.perf_counter() >= deadline:
                    break
                item = pool[item_idx]

                for container_idx, container in enumerate(containers):
                    if time.perf_counter() >= deadline:
                        break

                    route_depth = (
                        self._container_depth(depth_maps, container_idx)
                        if route_mode
                        else None
                    )
                    sig = (
                        self._item_signature(item),
                        int(container_idx),
                        "vertical-dense",
                        bool(route_mode),
                    )
                    if sig not in dense_cache:
                        dense_cache[sig] = self._best_for_item_container(
                            item,
                            container,
                            min_support=0.68,
                            max_grid_points=2050,
                            deadline=deadline,
                            route_depth=route_depth,
                            use_lane_height=True,
                        )
                    candidate = dense_cache[sig]
                    if candidate is None:
                        continue

                    (
                        place_score,
                        pos,
                        orientation,
                        depth_score,
                        lane_touch,
                        lane_gap,
                        front_high,
                        x_flat_gain,
                        entry_penalty,
                        route_margin,
                        lane_adjustment,
                        vm_kind,
                        vertical_connect,
                        vertical_bridge,
                        vertical_platform,
                        vertical_tower,
                        vertical_wall,
                        vertical_active,
                        vertical_zones,
                        vertical_adjustment,
                    ) = candidate

                    role = self._item_role(
                        item,
                        median_volume=median_volume,
                        median_mass=median_mass,
                    )
                    stage_info = self._container_stage(container)
                    phase = str(stage_info["phase"])
                    adjustment = 0.0
                    alignment = 0.0
                    cavity = 0.0

                    if not route_mode:
                        adjustment, alignment, cavity = (
                            self._structural_selection_adjustment(
                                item=item,
                                container=container,
                                pos=pos,
                                orientation=orientation,
                                role=role,
                                stage_info=stage_info,
                                median_volume=median_volume,
                                median_mass=median_mass,
                            )
                        )

                    dense_score = (
                        place_score
                        - 1.2 * self._volume(item)
                        - 0.004 * float(item.get("mass", 0.0))
                        + adjustment
                    )
                    action = {
                        "item_idx": int(item_idx),
                        "container_idx": int(container_idx),
                        "place_pos": np.asarray(pos, dtype=np.float32),
                        "orientation": int(orientation),
                    }
                    dense_records.append(
                        (
                            float(dense_score),
                            action,
                            role,
                            phase,
                            float(adjustment),
                            float(alignment),
                            float(cavity),
                            float(depth_score),
                            float(lane_touch),
                            float(lane_gap),
                            float(front_high),
                            float(x_flat_gain),
                            float(entry_penalty),
                            float(route_margin),
                            float(lane_adjustment),
                            str(vm_kind),
                            float(vertical_connect),
                            float(vertical_bridge),
                            float(vertical_platform),
                            float(vertical_tower),
                            float(vertical_wall),
                            float(vertical_active),
                            float(vertical_zones),
                            float(vertical_adjustment),
                        )
                    )

            if dense_records:
                dense_records.sort(key=lambda row: row[0])
                (
                    _, action, role, phase, adjustment, alignment, cavity,
                    depth_score, lane_touch, lane_gap, front_high, x_flat_gain,
                    entry_penalty, route_margin, lane_adjustment,
                    vm_kind, vertical_connect, vertical_bridge,
                    vertical_platform, vertical_tower, vertical_wall,
                    vertical_active, vertical_zones, vertical_adjustment,
                ) = dense_records[0]
                chosen = pool[action["item_idx"]]
                print(
                    f"[greedy_v18_rollout_vm] {mode_name} dense "
                    f"item={chosen.get('index')} pool={action['item_idx']} "
                    f"c={action['container_idx']} orn={action['orientation']} "
                    f"role={role} phase={phase} shape={adjustment:+.3f} "
                    f"depth={depth_score:.2f} touch={lane_touch:.2f} "
                    f"gap={lane_gap:.2f} front_high={front_high:.2f} "
                    f"xflat={x_flat_gain:+.3f} entry={entry_penalty:.2f} "
                    f"route_margin={route_margin:.3f} "
                    f"lane={lane_adjustment:+.3f} vm={vm_kind} "
                    f"vconnect={vertical_connect:.2f} "
                    f"bridge={vertical_bridge:.2f} "
                    f"platform={vertical_platform:.2f} "
                    f"tower={vertical_tower:.2f} wall={vertical_wall:.2f} "
                    f"active={vertical_active:.2f} zones={vertical_zones:.0f} "
                    f"vertical={vertical_adjustment:+.3f} "
                    f"elapsed={time.perf_counter()-started:.3f}s",
                    flush=True,
                )
                return action
        finally:
            self.grid_step = old_step

        action = self._fallback_from_geometry(pool, containers)
        chosen = pool[action["item_idx"]]
        print(
            f"[greedy_v18_rollout_vm] {mode_name} fallback "
            f"item={chosen.get('index')} pool={action['item_idx']} "
            f"c={action['container_idx']} orn={action['orientation']} "
            f"elapsed={time.perf_counter()-started:.3f}s",
            flush=True,
        )
        return action

    def _select_with_one_step_rollout(
        self,
        records: list[tuple],
        pool: list[dict],
        containers: list[dict],
        item_order: list[int],
        deadline: float,
    ) -> tuple[tuple, dict[str, float | int | bool]]:
        """Rerank only near-tied V14 actions with a one-step virtual rollout."""

        baseline = records[0]
        baseline_score = float(baseline[0])
        shortlist = [
            record
            for record in records[: self.rollout_top_actions]
            if float(record[0])
            <= baseline_score + self.rollout_current_window
        ]
        if len(shortlist) <= 1:
            return baseline, {
                "used": False,
                "rank": 0,
                "adjustment": 0.0,
                "feasible": 0,
                "sampled": 0,
                "volume_fraction": 0.0,
                "future_best": float("inf"),
            }

        rollout_deadline = min(
            deadline - 0.18,
            time.perf_counter() + self.rollout_budget,
        )
        if rollout_deadline <= time.perf_counter() + 0.20:
            return baseline, {
                "used": False,
                "rank": 0,
                "adjustment": 0.0,
                "feasible": 0,
                "sampled": 0,
                "volume_fraction": 0.0,
                "future_best": float("inf"),
            }

        probes: list[dict[str, object]] = []
        for rank, record in enumerate(shortlist):
            if time.perf_counter() >= rollout_deadline:
                break

            action = record[1]
            chosen_idx = int(action["item_idx"])
            simulated_containers = self._simulate_containers_after_action(
                containers=containers,
                item=pool[chosen_idx],
                action=action,
            )
            probe = self._one_step_future_probe(
                pool=pool,
                chosen_idx=chosen_idx,
                containers=simulated_containers,
                item_order=item_order,
                deadline=rollout_deadline,
            )
            probe["record"] = record
            probe["rank"] = rank
            probes.append(probe)

        # Fair comparison requires every shortlisted action to be evaluated.
        if len(probes) != len(shortlist):
            return baseline, {
                "used": False,
                "rank": 0,
                "adjustment": 0.0,
                "feasible": 0,
                "sampled": 0,
                "volume_fraction": 0.0,
                "future_best": float("inf"),
            }

        sampled_counts = {int(probe["sampled"]) for probe in probes}
        if len(sampled_counts) != 1 or min(sampled_counts) <= 0:
            return baseline, {
                "used": False,
                "rank": 0,
                "adjustment": 0.0,
                "feasible": 0,
                "sampled": 0,
                "volume_fraction": 0.0,
                "future_best": float("inf"),
            }

        finite_best = [
            float(probe["future_best"])
            for probe in probes
            if np.isfinite(float(probe["future_best"]))
        ]
        if finite_best:
            future_min = min(finite_best)
            future_max = max(finite_best)
        else:
            future_min = 0.0
            future_max = 0.0

        for probe in probes:
            sampled = max(int(probe["sampled"]), 1)
            feasible = int(probe["feasible"])
            feasible_fraction = feasible / sampled
            volume_fraction = float(probe["volume_fraction"])
            future_best = float(probe["future_best"])

            if not np.isfinite(future_best):
                quality = 1.0
            elif future_max - future_min <= 1e-9:
                quality = 0.0
            else:
                quality = (
                    future_best - future_min
                ) / (future_max - future_min)

            rollout_adjustment = (
                self.rollout_deadend_weight
                * (1.0 - feasible_fraction)
                - self.rollout_volume_reward
                * volume_fraction
                + self.rollout_quality_weight
                * quality
            )
            rollout_adjustment = float(
                np.clip(
                    rollout_adjustment,
                    -self.rollout_adjustment_limit,
                    self.rollout_adjustment_limit,
                )
            )
            probe["adjustment"] = rollout_adjustment
            probe["combined"] = (
                float(probe["record"][0])
                + rollout_adjustment
            )

        probes.sort(
            key=lambda probe: (
                float(probe["combined"]),
                int(probe["rank"]),
            )
        )
        winner = probes[0]
        baseline_probe = next(
            probe for probe in probes
            if int(probe["rank"]) == 0
        )

        # Preserve V14 when the rollout preference is too small to trust.
        gain = (
            float(baseline_probe["combined"])
            - float(winner["combined"])
        )
        if int(winner["rank"]) != 0 and gain < self.rollout_switch_margin:
            winner = baseline_probe

        info = {
            "used": True,
            "rank": int(winner["rank"]),
            "adjustment": float(winner["adjustment"]),
            "feasible": int(winner["feasible"]),
            "sampled": int(winner["sampled"]),
            "volume_fraction": float(
                winner["volume_fraction"]
            ),
            "future_best": float(winner["future_best"]),
        }
        return winner["record"], info

    def _simulate_containers_after_action(
        self,
        containers: list[dict],
        item: dict,
        action: dict,
    ) -> list[dict]:
        """Append an axis-aligned virtual placed item to a shallow observation copy."""

        simulated = []
        selected_container = int(action["container_idx"])
        orientation = int(action["orientation"])
        dx, dy, dz = self._oriented_dims(
            item,
            orientation,
        )
        local_pos = np.asarray(
            action["place_pos"],
            dtype=float,
        )

        for container_idx, container in enumerate(containers):
            copied = dict(container)
            copied["packed_items"] = [
                dict(packed)
                for packed in container.get("packed_items", [])
            ]

            if container_idx == selected_container:
                center_x = float(
                    container.get(
                        "center",
                        (0.0, 0.0, 0.0),
                    )[0]
                )
                copied["packed_items"].append(
                    {
                        "length": float(dx),
                        "width": float(dy),
                        "height": float(dz),
                        "pos": (
                            float(local_pos[0]) + center_x,
                            float(local_pos[1]),
                            float(local_pos[2]),
                        ),
                        "is_soft": bool(
                            item.get("is_soft", False)
                        ),
                        "is_prioritized": bool(
                            item.get("is_prioritized", False)
                        ),
                    }
                )
            simulated.append(copied)

        return simulated

    def _one_step_future_probe(
        self,
        pool: list[dict],
        chosen_idx: int,
        containers: list[dict],
        item_order: list[int],
        deadline: float,
    ) -> dict[str, float | int]:
        """Try a few remaining visible items using a reduced V14 search."""

        next_indices = [
            index
            for index in item_order
            if index != chosen_idx
        ][: self.rollout_next_items]

        total_volume = sum(
            self._volume(pool[index])
            for index in next_indices
        )
        feasible_volume = 0.0
        feasible = 0
        sampled = 0
        future_best = float("inf")

        for item_idx in next_indices:
            if time.perf_counter() >= deadline:
                break

            sampled += 1
            item = pool[item_idx]
            best_for_item = None

            for container in containers:
                if time.perf_counter() >= deadline:
                    break

                candidate = self._best_for_item_container(
                    item=item,
                    container=container,
                    min_support=0.78,
                    max_grid_points=self.rollout_grid_points,
                    deadline=deadline,
                    route_depth=None,
                    use_lane_height=True,
                )
                if candidate is None:
                    continue

                probe_score = (
                    float(candidate[0])
                    - 1.2 * self._volume(item)
                    - 0.004 * float(item.get("mass", 0.0))
                )
                if bool(item.get("is_soft", False)):
                    probe_score += 0.15

                if (
                    best_for_item is None
                    or probe_score < best_for_item
                ):
                    best_for_item = probe_score

            if best_for_item is not None:
                feasible += 1
                feasible_volume += self._volume(item)
                future_best = min(
                    future_best,
                    float(best_for_item),
                )

        volume_fraction = (
            feasible_volume / max(total_volume, 1e-9)
            if sampled > 0
            else 0.0
        )
        return {
            "feasible": int(feasible),
            "sampled": int(sampled),
            "volume_fraction": float(volume_fraction),
            "future_best": float(future_best),
        }

    def _item_role(
        self,
        item: dict,
        median_volume: float,
        median_mass: float,
    ) -> str:
        """Classify baggage by its structural role in the current pool."""

        volume = self._volume(item)
        mass = float(item.get("mass", 0.0))
        soft = bool(item.get("is_soft", False))

        if soft:
            return "filler"

        # Very small and light hard baggage is also flexible enough to reserve
        # for late gaps, though it remains safer than a soft support.
        if (
            volume < 0.72 * max(median_volume, 1e-9)
            and mass < 0.82 * max(median_mass, 1e-9)
        ):
            return "filler"

        dims = sorted(
            (
                float(item["length"]),
                float(item["width"]),
                float(item["height"]),
            )
        )
        max_footprint = dims[1] * dims[2]
        flatness = max_footprint / max(dims[0], 1e-6)

        if (
            volume >= median_volume
            or mass >= median_mass
            or flatness >= 1.45
        ):
            return "foundation"

        return "rectifier"

    def _container_stage(self, container: dict) -> dict[str, float | str]:
        """Estimate foundation / shape / fill stage from the packed geometry."""

        packed = self._packed_boxes(container)
        length = float(container["length"])
        width = float(container["width"])
        height = max(float(container["height"]), 1e-9)
        thickness = float(container["thickness"])
        floor_z = thickness + self.floor_gap

        nx, ny = 18, 14
        x_lo = -length / 2 + thickness
        x_hi = length / 2 - thickness
        y_lo = -width / 2 + thickness
        y_hi = width / 2 - thickness
        xs = np.linspace(x_lo, x_hi, nx)
        ys = np.linspace(y_lo, y_hi, ny)

        floor_mask = np.zeros((ny, nx), dtype=bool)
        top_map = np.zeros((ny, nx), dtype=np.float32)

        for box in packed:
            x_mask = (xs >= box["xmin"]) & (xs <= box["xmax"])
            y_mask = (ys >= box["ymin"]) & (ys <= box["ymax"])
            if not np.any(x_mask) or not np.any(y_mask):
                continue
            region = np.ix_(y_mask, x_mask)
            top_map[region] = np.maximum(
                top_map[region],
                float(box["zmax"]),
            )
            if float(box["zmin"]) <= floor_z + 0.045:
                floor_mask[region] = True

        floor_coverage = float(floor_mask.mean())
        occupied = top_map[top_map > 0]
        roughness = (
            float(np.std(occupied) / height)
            if occupied.size >= 2
            else 0.0
        )
        max_top = float(occupied.max()) if occupied.size else floor_z
        packed_count = len(packed)

        if packed_count < 4 or floor_coverage < 0.43:
            phase = "foundation"
        elif floor_coverage < 0.76 or roughness > 0.115:
            phase = "shape"
        else:
            phase = "fill"

        return {
            "phase": phase,
            "floor_coverage": floor_coverage,
            "roughness": roughness,
            "max_top": max_top,
            "packed_count": float(packed_count),
        }

    def _structural_selection_adjustment(
        self,
        item: dict,
        container: dict,
        pos: tuple[float, float, float],
        orientation: int,
        role: str,
        stage_info: dict,
        median_volume: float,
        median_mass: float,
    ) -> tuple[float, float, float]:
        """Return score adjustment, edge alignment and cavity depth ratios."""

        dims = self._oriented_dims(item, orientation)
        hx, hy, hz = dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0
        x, y, z = map(float, pos)
        box = (
            x - hx,
            x + hx,
            y - hy,
            y + hy,
            z - hz,
            z + hz,
        )
        packed = self._packed_boxes(container)
        alignment = self._edge_alignment_score(box, packed, container)
        level_alignment = self._level_alignment_score(box, packed)

        floor_z = float(container["thickness"]) + self.floor_gap
        on_floor = abs(box[4] - floor_z) <= 0.018
        max_top = float(stage_info["max_top"])
        candidate_top = float(box[5])
        cavity = max(
            0.0,
            min(1.0, (max_top - candidate_top) / 0.35),
        )

        volume = self._volume(item)
        mass = float(item.get("mass", 0.0))
        volume_strength = min(
            1.5,
            volume / max(median_volume, 1e-9),
        )
        mass_strength = min(
            1.5,
            mass / max(median_mass, 1e-9),
        )
        structural_strength = 0.60 * volume_strength + 0.40 * mass_strength

        phase = str(stage_info["phase"])
        adjustment = 0.0

        if phase == "foundation":
            if role == "foundation":
                adjustment -= self.foundation_role_weight * structural_strength
                if on_floor:
                    adjustment -= 0.10
                adjustment -= self.edge_alignment_weight * alignment
            elif role == "rectifier":
                adjustment -= 0.04 * alignment
            else:
                # Reserve flexible baggage while a rigid base can still grow.
                adjustment += self.filler_reserve_penalty

        elif phase == "shape":
            if role == "foundation":
                adjustment -= 0.07 * structural_strength
            elif role == "rectifier":
                adjustment -= self.rectifier_role_weight * (
                    0.55 * alignment + 0.45 * level_alignment
                )
            else:
                # A filler is acceptable only when it actually occupies a low
                # cavity rather than becoming a new uneven support.
                adjustment += 0.12 * (1.0 - cavity)
                adjustment -= 0.08 * cavity

            adjustment -= (
                self.edge_alignment_weight * 0.5 * alignment
                + self.level_alignment_weight * 0.5 * level_alignment
            )

        else:  # fill
            if role == "filler":
                adjustment -= self.filler_cavity_reward * cavity
                adjustment -= 0.05 * alignment
            elif role == "foundation":
                # Do not force a large structural bag into a fragmented late
                # space unless the ordinary geometry score already prefers it.
                adjustment += 0.04 * (1.0 - alignment)
            else:
                adjustment -= 0.05 * (
                    0.5 * alignment + 0.5 * level_alignment
                )

        return float(adjustment), float(alignment), float(cavity)

    def _edge_alignment_score(
        self,
        candidate: tuple[float, float, float, float, float, float],
        packed: list[dict],
        container: dict,
    ) -> float:
        """Measure how many candidate sides continue an existing wall/edge."""

        xmin, xmax, ymin, ymax, _, _ = candidate
        length = float(container["length"])
        width = float(container["width"])
        thickness = float(container["thickness"])
        tolerance = 0.026

        x_targets = [
            -length / 2 + thickness,
            length / 2 - thickness,
        ]
        y_targets = [
            -width / 2 + thickness,
            width / 2 - thickness,
        ]
        for box in packed:
            x_targets.extend((box["xmin"], box["xmax"]))
            y_targets.extend((box["ymin"], box["ymax"]))

        matches = 0
        matches += int(any(abs(xmin - t) <= tolerance for t in x_targets))
        matches += int(any(abs(xmax - t) <= tolerance for t in x_targets))
        matches += int(any(abs(ymin - t) <= tolerance for t in y_targets))
        matches += int(any(abs(ymax - t) <= tolerance for t in y_targets))
        return matches / 4.0

    def _level_alignment_score(
        self,
        candidate: tuple[float, float, float, float, float, float],
        packed: list[dict],
    ) -> float:
        """Reward a top surface that extends a neighbouring horizontal level."""

        xmin, xmax, ymin, ymax, _, top_z = candidate
        near_gap = 0.035
        level_tol = 0.030
        best = 0.0

        for box in packed:
            overlap_x = min(xmax, box["xmax"]) - max(xmin, box["xmin"])
            overlap_y = min(ymax, box["ymax"]) - max(ymin, box["ymin"])
            gap_x = max(box["xmin"] - xmax, xmin - box["xmax"], 0.0)
            gap_y = max(box["ymin"] - ymax, ymin - box["ymax"], 0.0)

            adjacent = (
                (overlap_x > 0.04 and gap_y <= near_gap)
                or (overlap_y > 0.04 and gap_x <= near_gap)
            )
            if not adjacent:
                continue

            height_match = max(
                0.0,
                1.0 - abs(float(box["zmax"]) - top_z) / level_tol,
            )
            best = max(best, height_match)

        return min(1.0, best)

    @staticmethod
    def _item_signature(item: dict) -> tuple:
        return (
            round(float(item["length"]), 6),
            round(float(item["width"]), 6),
            round(float(item["height"]), 6),
            bool(item.get("is_soft", False)),
            bool(item.get("is_prioritized", False)),
        )

    def _best_for_item_container(
        self,
        item: dict,
        container: dict,
        min_support: float = 0.80,
        max_grid_points: int = 1250,
        deadline: float | None = None,
        route_depth: np.ndarray | None = None,
        use_lane_height: bool = True,
    ) -> tuple[
        float,
        tuple[float, float, float],
        int,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        str,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    ] | None:
        packed = self._packed_boxes(container)
        static_shelves = self._shelf_boxes(container)
        all_obstacles = packed + static_shelves
        lane_context = self._build_lane_context(container, packed)
        vertical_context = self._build_vertical_context(
            container, packed
        )

        best: tuple | None = None
        seen_dims: set[tuple[float, float, float]] = set()

        for orientation in range(6):
            if deadline is not None and time.perf_counter() >= deadline:
                break

            dims = self._oriented_dims(item, orientation)
            rounded_dims = tuple(round(value, 6) for value in dims)
            if rounded_dims in seen_dims:
                continue
            seen_dims.add(rounded_dims)

            dx, dy, dz = dims
            hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
            centres = self._vm_candidate_centres(
                container=container,
                hx=hx,
                hy=hy,
                packed=packed,
                max_points=max_grid_points,
            )

            for x, y, vm_kind in centres:
                if deadline is not None and time.perf_counter() >= deadline:
                    break

                support_levels = self._support_levels(
                    x, y, hx, hy, container, packed
                )
                for base_z, support_kind in support_levels:
                    z = base_z + hz
                    pos = (x, y, z)

                    if not self._included(
                        container, pos, (hx, hy, hz)
                    ):
                        continue

                    candidate_box = (
                        x - hx, x + hx,
                        y - hy, y + hy,
                        z - hz, z + hz,
                    )
                    if self._intersects(
                        candidate_box, all_obstacles
                    ):
                        continue

                    (
                        support_ratio,
                        centre_supported,
                        bad_support,
                    ) = self._support_quality(
                        candidate_box,
                        base_z,
                        support_kind,
                        item,
                        packed,
                        container,
                    )
                    if (
                        support_ratio < min_support
                        or not centre_supported
                        or bad_support
                    ):
                        continue

                    height_clear, route_margin = (
                        self._height_map_route_clear(
                            container=container,
                            candidate=candidate_box,
                            half=(hx, hy, hz),
                            support_kind=support_kind,
                            context=lane_context,
                        )
                    )
                    if not height_clear:
                        continue

                    if not self._transport_clear(
                        container,
                        candidate_box,
                        (hx, hy, hz),
                        all_obstacles,
                        support_kind,
                    ):
                        continue

                    route_penalty = 0.0
                    if route_depth is not None:
                        route_penalty = self._route_shadow_penalty(
                            route_depth,
                            container,
                            candidate_box,
                        )

                    lane_metrics = self._lane_height_metrics(
                        container=container,
                        candidate=candidate_box,
                        support_kind=support_kind,
                        context=lane_context,
                        route_margin=route_margin,
                    )
                    lane_adjustment = (
                        self._lane_height_adjustment(lane_metrics)
                        if use_lane_height
                        else 0.0
                    )

                    vertical_metrics = self._vertical_vm_metrics(
                        container=container,
                        candidate=candidate_box,
                        support_kind=support_kind,
                        support_ratio=support_ratio,
                        packed=packed,
                        context=vertical_context,
                        vm_kind=vm_kind,
                    )

                    # Reject only clear needle towers.
                    if (
                        support_kind == "item"
                        and vertical_metrics["tower"] > 0.92
                        and vertical_metrics["bridge"] < 0.25
                    ):
                        continue
                    if (
                        support_kind == "item"
                        and vertical_metrics["height_rel"] > 0.70
                        and support_ratio < self.vertical_top_support_min
                    ):
                        continue

                    if support_kind == "item":
                        if (
                            vertical_metrics["depth"]
                            >= self.vertical_back_start
                            and vertical_metrics["connect"] >= 0.80
                            and vertical_metrics["tower"] < 0.72
                        ):
                            height_weight = (
                                self.vertical_height_weight_stack_back
                            )
                        else:
                            height_weight = (
                                self.vertical_height_weight_stack_other
                            )
                    else:
                        height_weight = self.vertical_height_weight_floor

                    top_z = z + hz
                    score = (
                        height_weight * top_z
                        - 0.85 * y
                        + 0.10 * abs(x)
                        - 0.85 * support_ratio
                        + 0.22 * dz
                        + route_penalty
                        + lane_adjustment
                        + vertical_metrics["adjustment"]
                    )
                    if support_kind == "floor":
                        score -= 0.22
                    elif support_kind == "shelf":
                        score += 0.10

                    row = (
                        float(score),
                        pos,
                        int(orientation),
                        float(lane_metrics["depth"]),
                        float(lane_metrics["touch"]),
                        float(lane_metrics["gap"]),
                        float(lane_metrics["front_high"]),
                        float(lane_metrics["x_flat_gain"]),
                        float(lane_metrics["entry_penalty"]),
                        float(route_margin),
                        float(lane_adjustment),
                        str(vm_kind),
                        float(vertical_metrics["connect"]),
                        float(vertical_metrics["bridge"]),
                        float(vertical_metrics["platform"]),
                        float(vertical_metrics["tower"]),
                        float(vertical_metrics["front_wall"]),
                        float(vertical_metrics["active_match"]),
                        float(vertical_metrics["zone_span"]),
                        float(vertical_metrics["adjustment"]),
                    )
                    if best is None or row[0] < best[0]:
                        best = row

        return best

    def _vm_candidate_centres(
        self,
        container: dict,
        hx: float,
        hy: float,
        packed: list[dict],
        max_points: int,
    ) -> list[tuple[float, float, str]]:
        """Generate VM anchors, then fill the remainder with rescue grid points."""

        length = float(container["length"])
        width = float(container["width"])
        thickness = float(container["thickness"])
        x_lo = -length / 2 + thickness + hx + self.wall_gap
        x_hi = length / 2 - thickness - hx - self.wall_gap
        y_lo = -width / 2 + thickness + hy + self.wall_gap
        y_hi = width / 2 - thickness - hy - self.wall_gap
        if x_lo > x_hi or y_lo > y_hi:
            return []

        priority = {
            "bridge": 0,
            "top": 1,
            "back": 2,
            "front": 3,
            "side": 4,
            "grid": 5,
        }
        points: dict[
            tuple[int, int],
            tuple[float, float, str],
        ] = {}

        def add(x: float, y: float, kind: str):
            if not (x_lo - 1e-9 <= x <= x_hi + 1e-9):
                return
            if not (y_lo - 1e-9 <= y <= y_hi + 1e-9):
                return
            key = (int(round(x * 1000)), int(round(y * 1000)))
            row = (float(x), float(y), kind)
            old = points.get(key)
            if old is None or priority[kind] < priority[old[2]]:
                points[key] = row

        # Initial VM list: back wall and back corners.
        add(x_lo, y_hi, "back")
        add(x_hi, y_hi, "back")
        add(0.0, y_hi, "back")
        for x in np.linspace(x_lo, x_hi, self.vertical_zone_count):
            add(float(x), y_hi, "back")

        gap = self.transport_margin + 0.002
        for box in packed:
            bx0 = float(box["xmin"])
            bx1 = float(box["xmax"])
            by0 = float(box["ymin"])
            by1 = float(box["ymax"])
            bcx = (bx0 + bx1) / 2.0
            bcy = (by0 + by1) / 2.0

            x_align = [bcx, bx0 + hx, bx1 - hx]
            y_align = [bcy, by0 + hy, by1 - hy]

            if bx1 - bx0 >= 2.0 * hx - 1e-9:
                if by1 - by0 >= 2.0 * hy - 1e-9:
                    for x in x_align:
                        for y in y_align:
                            add(x, y, "top")

            for x in x_align:
                add(x, by0 - hy - gap, "front")
                add(x, by1 + hy + gap, "back")
            for y in y_align:
                add(bx0 - hx - gap, y, "side")
                add(bx1 + hx + gap, y, "side")

        # Common horizontal support generated by two nearby boxes.
        pair_limit = min(len(packed), 30)
        for i in range(pair_limit):
            a = packed[i]
            for j in range(i + 1, pair_limit):
                b = packed[j]
                if (
                    abs(float(a["zmax"]) - float(b["zmax"]))
                    > self.vm_pair_height_tolerance
                ):
                    continue

                x_gap = max(
                    0.0,
                    max(float(a["xmin"]), float(b["xmin"]))
                    - min(float(a["xmax"]), float(b["xmax"])),
                )
                y_gap = max(
                    0.0,
                    max(float(a["ymin"]), float(b["ymin"]))
                    - min(float(a["ymax"]), float(b["ymax"])),
                )
                if (
                    x_gap > self.vm_pair_gap_tolerance
                    or y_gap > self.vm_pair_gap_tolerance
                ):
                    continue

                ux0 = min(float(a["xmin"]), float(b["xmin"]))
                ux1 = max(float(a["xmax"]), float(b["xmax"]))
                uy0 = min(float(a["ymin"]), float(b["ymin"]))
                uy1 = max(float(a["ymax"]), float(b["ymax"]))
                if ux1 - ux0 < 2.0 * hx - 1e-9:
                    continue
                if uy1 - uy0 < 2.0 * hy - 1e-9:
                    continue

                for x in (
                    (ux0 + ux1) / 2.0,
                    ux0 + hx,
                    ux1 - hx,
                ):
                    for y in (
                        (uy0 + uy1) / 2.0,
                        uy0 + hy,
                        uy1 - hy,
                    ):
                        add(x, y, "bridge")

        # Coarse grid is only a safety net.
        rescue_budget = max(
            0,
            int(max_points * self.vm_grid_rescue_fraction),
        )
        grid_xs, grid_ys = self._grid_centres(
            container, hx, hy, packed
        )
        grid_pairs = [
            (x, y)
            for y in grid_ys
            for x in grid_xs
        ]
        if len(grid_pairs) > rescue_budget > 0:
            stride = max(
                1,
                int(np.ceil(len(grid_pairs) / rescue_budget)),
            )
            grid_pairs = grid_pairs[::stride][:rescue_budget]

        for x, y in grid_pairs:
            add(float(x), float(y), "grid")

        rows = sorted(
            points.values(),
            key=lambda row: (
                priority[row[2]],
                -row[1],
                abs(row[0]),
            ),
        )
        return rows[:max_points]

    def _build_vertical_context(
        self,
        container: dict,
        packed: list[dict],
    ) -> dict[str, object]:
        length = float(container["length"])
        width = float(container["width"])
        height = float(container["height"])
        thickness = float(container["thickness"])
        x_lo = -length / 2 + thickness
        x_hi = length / 2 - thickness
        y_lo = -width / 2 + thickness
        y_hi = width / 2 - thickness

        zone_edges = np.linspace(
            x_lo,
            x_hi,
            self.vertical_zone_count + 1,
        )
        zone_heights = np.full(
            self.vertical_zone_count,
            thickness + self.floor_gap,
            dtype=float,
        )
        back_threshold = (
            y_lo + self.vertical_back_start * (y_hi - y_lo)
        )

        for box in packed:
            if (float(box["ymin"]) + float(box["ymax"])) / 2.0 < back_threshold:
                continue
            for zone_idx in range(self.vertical_zone_count):
                overlap = (
                    min(float(box["xmax"]), float(zone_edges[zone_idx + 1]))
                    - max(float(box["xmin"]), float(zone_edges[zone_idx]))
                )
                if overlap <= 0.012:
                    continue
                zone_heights[zone_idx] = max(
                    zone_heights[zone_idx],
                    float(box["zmax"]),
                )

        started = np.flatnonzero(
            zone_heights > thickness + self.floor_gap + 0.05
        )
        incomplete = [
            int(index)
            for index in started
            if zone_heights[index] < self.vertical_active_height * height
        ]

        active_zones: list[int] = []
        if incomplete:
            max_incomplete = max(zone_heights[index] for index in incomplete)
            active_zones = [
                index
                for index in incomplete
                if max_incomplete - zone_heights[index] <= 0.08
            ]
        elif len(started):
            minimum_height = float(np.min(zone_heights))
            active_zones = [
                int(index)
                for index in range(self.vertical_zone_count)
                if zone_heights[index] <= minimum_height + 0.05
            ]

        return {
            "zone_edges": zone_edges,
            "zone_heights": zone_heights,
            "active_zones": active_zones,
            "y_lo": y_lo,
            "y_hi": y_hi,
        }

    @staticmethod
    def _covered_vertical_zones(
        candidate: tuple[
            float, float, float,
            float, float, float,
        ],
        zone_edges: np.ndarray,
    ) -> list[int]:
        xmin, xmax = float(candidate[0]), float(candidate[1])
        covered: list[int] = []
        for zone_idx in range(len(zone_edges) - 1):
            overlap = (
                min(xmax, float(zone_edges[zone_idx + 1]))
                - max(xmin, float(zone_edges[zone_idx]))
            )
            if overlap > 0.012:
                covered.append(zone_idx)
        return covered

    def _vertical_vm_metrics(
        self,
        container: dict,
        candidate: tuple[
            float, float, float,
            float, float, float,
        ],
        support_kind: str,
        support_ratio: float,
        packed: list[dict],
        context: dict[str, object],
        vm_kind: str,
    ) -> dict[str, float]:
        xmin, xmax, ymin, ymax, base_z, top_z = map(
            float, candidate
        )
        dx = xmax - xmin
        dy = ymax - ymin
        area = max(dx * dy, 1e-9)
        min_side = min(dx, dy)
        max_side = max(dx, dy)

        y_lo = float(context["y_lo"])
        y_hi = float(context["y_hi"])
        depth = float(
            np.clip(
                (((ymin + ymax) / 2.0) - y_lo)
                / max(y_hi - y_lo, 1e-9),
                0.0,
                1.0,
            )
        )
        container_height = max(float(container["height"]), 1e-9)
        container_area = max(
            float(container["length"]) * float(container["width"]),
            1e-9,
        )
        height_rel = top_z / container_height

        direct_supports: list[tuple[dict, float]] = []
        support_overlap = 0.0
        if support_kind == "item":
            for box in packed:
                if (
                    abs((float(box["zmax"]) + self.stack_gap) - base_z)
                    > 0.012
                ):
                    continue
                overlap = self._rect_overlap_area(
                    (xmin, xmax, ymin, ymax),
                    (
                        float(box["xmin"]),
                        float(box["xmax"]),
                        float(box["ymin"]),
                        float(box["ymax"]),
                    ),
                )
                if overlap <= 0.0:
                    continue
                direct_supports.append((box, overlap))
                support_overlap += overlap

        support_count = len(direct_supports)
        connect = (
            min(1.0, support_overlap / area)
            if support_kind == "item"
            else 0.0
        )
        bridge = (
            min(1.0, (support_count - 1) / 2.0) * connect
            if support_count >= 2
            else 0.0
        )

        balanced = min_side / max(max_side, 1e-9)
        platform = (
            min(1.0, area / (0.16 * container_area))
            * min(1.0, min_side / 0.34)
            * (0.65 + 0.35 * balanced)
        )

        narrowness = float(
            np.clip((0.32 - min_side) / 0.22, 0.0, 1.0)
        )
        tower = (
            float(np.clip((height_rel - 0.42) / 0.48, 0.0, 1.0))
            * narrowness
            * (1.0 if support_count <= 1 else 0.60)
        )
        front_wall = (
            float(
                np.clip(
                    (self.vertical_back_start - depth)
                    / max(self.vertical_back_start, 1e-9),
                    0.0,
                    1.0,
                )
            )
            * float(np.clip((height_rel - 0.32) / 0.48, 0.0, 1.0))
        )

        zone_edges = context["zone_edges"]
        zone_heights = context["zone_heights"]
        active_zones = context["active_zones"]
        covered_zones = self._covered_vertical_zones(
            candidate, zone_edges
        )
        active_match = 0.0
        if active_zones and covered_zones:
            active_match = (
                len(set(active_zones).intersection(covered_zones))
                / len(covered_zones)
            )
        new_zone = (
            1.0 - active_match
            if active_zones and covered_zones
            else 0.0
        )
        zone_spread = (
            float(
                np.std(zone_heights[covered_zones])
                / container_height
            )
            if len(covered_zones) > 1
            else 0.0
        )

        vm_anchor = {
            "bridge": 1.0,
            "top": 1.0,
            "back": 0.78,
            "front": 0.55,
            "side": 0.38,
            "grid": 0.0,
        }.get(vm_kind, 0.0)

        back_factor = float(
            np.clip(
                (depth - self.vertical_back_start)
                / max(1.0 - self.vertical_back_start, 1e-9),
                0.0,
                1.0,
            )
        )
        back_connect = connect * back_factor

        adjustment = (
            -self.vertical_connect_weight * back_connect
            -self.vertical_bridge_weight * bridge
            -self.vertical_platform_weight * platform
            -self.vertical_active_zone_weight * active_match
            -self.vertical_vm_anchor_weight * vm_anchor
            +self.vertical_front_wall_weight * front_wall
            +self.vertical_tower_weight * tower
            +self.vertical_zone_spread_weight * zone_spread
            +self.vertical_new_zone_weight * new_zone
        )
        adjustment = float(
            np.clip(
                adjustment,
                -self.vertical_adjustment_limit,
                self.vertical_adjustment_limit,
            )
        )

        return {
            "depth": depth,
            "height_rel": float(height_rel),
            "connect": float(connect),
            "bridge": float(bridge),
            "platform": float(platform),
            "tower": float(tower),
            "front_wall": float(front_wall),
            "active_match": float(active_match),
            "zone_span": float(len(covered_zones)),
            "adjustment": adjustment,
        }

    def _build_lane_context(
        self,
        container: dict,
        packed: list[dict],
    ) -> dict[str, object]:
        """Build a 5 cm top map and floor-layer frontiers for soft X lanes."""

        length = float(container["length"])
        width = float(container["width"])
        thickness = float(container["thickness"])
        x_lo = -length / 2.0 + thickness
        x_hi = length / 2.0 - thickness
        y_lo = -width / 2.0 + thickness
        y_hi = width / 2.0 - thickness

        xs = np.arange(
            x_lo + self.height_map_step / 2.0,
            x_hi,
            self.height_map_step,
            dtype=float,
        )
        ys = np.arange(
            y_lo + self.height_map_step / 2.0,
            y_hi,
            self.height_map_step,
            dtype=float,
        )
        if xs.size == 0:
            xs = np.asarray([(x_lo + x_hi) / 2.0], dtype=float)
        if ys.size == 0:
            ys = np.asarray([(y_lo + y_hi) / 2.0], dtype=float)

        heights = np.zeros((len(ys), len(xs)), dtype=np.float32)
        for box in packed:
            x_mask = (
                (xs >= float(box["xmin"]))
                & (xs <= float(box["xmax"]))
            )
            y_mask = (
                (ys >= float(box["ymin"]))
                & (ys <= float(box["ymax"]))
            )
            if not np.any(x_mask) or not np.any(y_mask):
                continue
            region = np.ix_(y_mask, x_mask)
            heights[region] = np.maximum(
                heights[region],
                float(box["zmax"]),
            )

        lane_edges = np.linspace(x_lo, x_hi, self.lane_count + 1)
        floor_z = thickness + self.floor_gap
        lane_frontiers = np.full(self.lane_count, y_hi, dtype=float)

        for lane_idx in range(self.lane_count):
            lane_x_lo = lane_edges[lane_idx]
            lane_x_hi = lane_edges[lane_idx + 1]
            front_edges: list[float] = []
            for box in packed:
                overlap_x = (
                    min(lane_x_hi, float(box["xmax"]))
                    - max(lane_x_lo, float(box["xmin"]))
                )
                if overlap_x <= 0.015:
                    continue
                if float(box["zmin"]) > floor_z + 0.070:
                    continue
                front_edges.append(float(box["ymin"]))
            if front_edges:
                lane_frontiers[lane_idx] = min(front_edges)

        return {
            "xs": xs,
            "ys": ys,
            "heights": heights,
            "lane_edges": lane_edges,
            "lane_frontiers": lane_frontiers,
            "x_lo": x_lo,
            "x_hi": x_hi,
            "y_lo": y_lo,
            "y_hi": y_hi,
            "occupancy": float(np.mean(heights > 1e-6)),
        }

    def _covered_lanes(
        self,
        candidate: tuple[float, float, float, float, float, float],
        lane_edges: np.ndarray,
    ) -> list[int]:
        xmin, xmax = float(candidate[0]), float(candidate[1])
        covered: list[int] = []
        for lane_idx in range(len(lane_edges) - 1):
            overlap = (
                min(xmax, float(lane_edges[lane_idx + 1]))
                - max(xmin, float(lane_edges[lane_idx]))
            )
            if overlap > 0.010:
                covered.append(lane_idx)
        return covered

    def _height_map_route_clear(
        self,
        container: dict,
        candidate: tuple[float, float, float, float, float, float],
        half: tuple[float, float, float],
        support_kind: str,
        context: dict[str, object],
    ) -> tuple[bool, float]:
        """Fast height-map rejection before the exact swept-AABB test."""

        xmin, xmax, ymin, ymax, zmin, zmax = candidate
        hx, hy, hz = half
        x = (xmin + xmax) / 2.0
        y = (ymin + ymax) / 2.0
        z = (zmin + zmax) / 2.0

        length = float(container["length"])
        width = float(container["width"])
        height = float(container["height"])
        thickness = float(container["thickness"])
        cut_x = float(container.get("cut_x", 0.0))
        buffer = float(container.get("buffer", 0.0))

        x_start_min = (
            -length / 2.0 + thickness + cut_x + hx + 0.01
        )
        x_start_max = (
            length / 2.0 - thickness - hx - 0.01
        )
        start_x = min(max(x, x_start_min), x_start_max)

        floor_surface = thickness
        shelf_surface = height / 2.0 + thickness + buffer
        effective_lift = 0.08
        if (
            0.0 <= zmin - floor_surface <= 0.05
            or 0.0 <= zmin - shelf_surface <= 0.05
        ):
            effective_lift = 0.0

        path_z = min(
            height + buffer - thickness - hz - 0.01,
            z + effective_lift,
        )
        path_bottom = path_z - hz

        xs = context["xs"]
        ys = context["ys"]
        heights = context["heights"]

        stage1_x = (
            (xs >= start_x - hx - 0.005)
            & (xs <= start_x + hx + 0.005)
        )
        stage1_y = ys <= y + hy + 0.005

        x_path_lo = min(start_x, x) - hx - 0.005
        x_path_hi = max(start_x, x) + hx + 0.005
        stage2_x = (xs >= x_path_lo) & (xs <= x_path_hi)
        stage2_y = (
            (ys >= y - hy - 0.005)
            & (ys <= y + hy + 0.005)
        )

        route_max = 0.0
        if np.any(stage1_x) and np.any(stage1_y):
            route_max = max(
                route_max,
                float(
                    np.max(
                        heights[np.ix_(stage1_y, stage1_x)],
                        initial=0.0,
                    )
                ),
            )
        if np.any(stage2_x) and np.any(stage2_y):
            route_max = max(
                route_max,
                float(
                    np.max(
                        heights[np.ix_(stage2_y, stage2_x)],
                        initial=0.0,
                    )
                ),
            )

        margin = float(path_bottom - route_max)

        # Exact geometry is still authoritative. This map rejects only clearly
        # blocked routes and leaves a little slack for its 5 cm resolution.
        required = self.height_route_margin
        if support_kind == "item":
            required *= 0.70
        return margin >= required, margin

    def _lane_height_metrics(
        self,
        container: dict,
        candidate: tuple[float, float, float, float, float, float],
        support_kind: str,
        context: dict[str, object],
        route_margin: float,
    ) -> dict[str, float]:
        xmin, xmax, ymin, ymax, _, zmax = map(float, candidate)
        y_lo = float(context["y_lo"])
        y_hi = float(context["y_hi"])
        depth = (
            ((ymin + ymax) / 2.0 - y_lo)
            / max(y_hi - y_lo, 1e-9)
        )
        depth = float(np.clip(depth, 0.0, 1.0))

        lane_edges = context["lane_edges"]
        frontiers = context["lane_frontiers"]
        covered_lanes = self._covered_lanes(candidate, lane_edges)

        touch_values: list[float] = []
        gap_values: list[float] = []
        if support_kind == "floor" and covered_lanes:
            for lane_idx in covered_lanes:
                frontier = float(frontiers[lane_idx])
                gap = max(0.0, frontier - ymax)
                gap_values.append(
                    min(1.0, gap / max((y_hi - y_lo) * 0.25, 1e-9))
                )
                touch_values.append(
                    math.exp(-gap / self.lane_touch_scale)
                )

        lane_touch = (
            float(np.mean(touch_values)) if touch_values else 0.0
        )
        lane_gap = (
            float(np.mean(gap_values)) if gap_values else 0.0
        )

        xs = context["xs"]
        ys = context["ys"]
        heights = context["heights"]
        container_height = max(float(container["height"]), 1e-9)

        x_mask = (xs >= xmin) & (xs <= xmax)
        behind_mask = ys >= ymax + self.height_map_step * 0.25
        behind_values = (
            heights[np.ix_(behind_mask, x_mask)]
            if np.any(x_mask) and np.any(behind_mask)
            else np.asarray([], dtype=np.float32)
        )
        occupied_behind = behind_values[behind_values > 1e-6]

        if occupied_behind.size:
            behind_height = float(np.max(occupied_behind))
            front_high = max(
                0.0,
                (zmax - behind_height) / container_height,
            )
        else:
            front_high = (
                max(0.0, (0.72 - depth) / 0.72)
                * min(1.0, zmax / container_height)
            )

        y_mask = (ys >= ymin) & (ys <= ymax)
        local_x_mask = (
            (xs >= xmin - (float(context["x_hi"]) - float(context["x_lo"]))
             / self.lane_count)
            & (xs <= xmax + (float(context["x_hi"]) - float(context["x_lo"]))
               / self.lane_count)
        )
        x_flat_gain = 0.0
        if np.any(y_mask) and np.any(local_x_mask):
            before = heights[np.ix_(y_mask, local_x_mask)].astype(float)
            after = before.copy()

            candidate_x_local = (
                xs[local_x_mask] >= xmin
            ) & (
                xs[local_x_mask] <= xmax
            )
            if np.any(candidate_x_local):
                after[:, candidate_x_local] = zmax
                before_std = float(np.mean(np.std(before, axis=1)))
                after_std = float(np.mean(np.std(after, axis=1)))
                x_flat_gain = (
                    before_std - after_std
                ) / container_height

        occupancy = float(context["occupancy"])
        early_factor = max(
            0.0,
            1.0 - occupancy / 0.58,
        )
        frontness = max(
            0.0,
            (self.entry_depth_fraction - depth)
            / self.entry_depth_fraction,
        )
        tallness = min(1.0, zmax / container_height)
        entry_penalty = (
            early_factor * frontness * (0.55 + 0.45 * tallness)
        )

        route_narrow = max(
            0.0,
            min(1.0, (0.055 - route_margin) / 0.055),
        )

        return {
            "depth": depth,
            "touch": lane_touch,
            "gap": lane_gap,
            "front_high": float(front_high),
            "x_flat_gain": float(x_flat_gain),
            "entry_penalty": float(entry_penalty),
            "route_narrow": float(route_narrow),
        }

    def _lane_height_adjustment(
        self,
        metrics: dict[str, float],
    ) -> float:
        x_gain = float(metrics["x_flat_gain"])
        return float(
            -self.lane_depth_weight * metrics["depth"]
            -self.lane_touch_weight * metrics["touch"]
            +self.lane_gap_weight * metrics["gap"]
            +self.front_high_weight * metrics["front_high"]
            -self.cross_flat_gain_weight * max(x_gain, 0.0)
            +self.cross_flat_loss_weight * max(-x_gain, 0.0)
            +self.entry_block_weight * metrics["entry_penalty"]
            +self.route_narrow_weight * metrics["route_narrow"]
        )

    def _grid_centres(
        self,
        container: dict,
        hx: float,
        hy: float,
        packed: list[dict],
    ) -> tuple[list[float], list[float]]:
        length = float(container["length"])
        width = float(container["width"])
        thickness = float(container["thickness"])

        x_lo = -length / 2 + thickness + hx + self.wall_gap
        x_hi = length / 2 - thickness - hx - self.wall_gap
        y_lo = -width / 2 + thickness + hy + self.wall_gap
        y_hi = width / 2 - thickness - hy - self.wall_gap
        if x_lo > x_hi or y_lo > y_hi:
            return [], []

        xs = list(np.arange(x_lo, x_hi + 1e-9, self.grid_step, dtype=float))
        ys = list(np.arange(y_hi, y_lo - 1e-9, -self.grid_step, dtype=float))
        xs.extend([x_lo, x_hi, 0.0])
        ys.extend([y_hi, y_lo])

        # Soft lane guides. They add useful candidate centres without forcing
        # baggage to remain inside rigid lane walls.
        xs.extend(
            np.linspace(x_lo, x_hi, self.lane_count, dtype=float).tolist()
        )

        # Extreme points around already packed boxes make the grid much less
        # likely to miss a snug but valid placement.
        gap = self.transport_margin + 0.002
        for b in packed:
            xs.extend([
                b["xmin"] - hx - gap,
                b["xmax"] + hx + gap,
                b["xmin"] + hx,
                b["xmax"] - hx,
            ])
            ys.extend([
                b["ymin"] - hy - gap,
                b["ymax"] + hy + gap,
                b["ymin"] + hy,
                b["ymax"] - hy,
            ])

        xs = self._unique_in_range(xs, x_lo, x_hi)
        ys = self._unique_in_range(ys, y_lo, y_hi, reverse=True)
        return xs, ys

    def _support_levels(
        self,
        x: float,
        y: float,
        hx: float,
        hy: float,
        container: dict,
        packed: list[dict],
    ) -> list[tuple[float, str]]:
        floor = float(container["thickness"]) + self.floor_gap
        levels: list[tuple[float, str]] = [(floor, "floor")]

        footprint = (x - hx, x + hx, y - hy, y + hy)
        for b in packed:
            if self._rect_overlap_area(footprint, (b["xmin"], b["xmax"], b["ymin"], b["ymax"])) > 1e-7:
                levels.append((b["zmax"] + self.stack_gap, "item"))

        # Shelves can act as supports, but target the item a little above them
        # so the simulator transports it with vertical clearance and then lets
        # it settle onto the shelf.
        for shelf in self._shelf_boxes(container):
            overlap = self._rect_overlap_area(
                footprint, (shelf["xmin"], shelf["xmax"], shelf["ymin"], shelf["ymax"])
            )
            area = max(4.0 * hx * hy, 1e-9)
            if overlap / area >= 0.95:
                levels.append((shelf["zmax"] + self.shelf_drop_gap, "shelf"))

        # Lower levels first. Deduplicate close heights while preserving the
        # safer support kind preference floor > item > shelf.
        priority = {"floor": 0, "item": 1, "shelf": 2}
        levels.sort(key=lambda t: (t[0], priority[t[1]]))
        unique: list[tuple[float, str]] = []
        for z, kind in levels:
            if not any(abs(z - old_z) < 0.004 and kind == old_kind for old_z, old_kind in unique):
                unique.append((z, kind))
        return unique

    def _support_quality(
        self,
        candidate: tuple[float, float, float, float, float, float],
        base_z: float,
        support_kind: str,
        item: dict,
        packed: list[dict],
        container: dict,
    ) -> tuple[float, bool, bool]:
        xmin, xmax, ymin, ymax, _, _ = candidate
        area = max((xmax - xmin) * (ymax - ymin), 1e-9)
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2

        if support_kind == "floor":
            return 1.0, True, False
        if support_kind == "shelf":
            return 1.0, True, False

        support_area = 0.0
        centre_supported = False
        bad_support = False
        item_soft = bool(item.get("is_soft", False))
        item_priority = bool(item.get("is_prioritized", False))

        for b in packed:
            if abs((b["zmax"] + self.stack_gap) - base_z) > 0.012:
                continue
            overlap = self._rect_overlap_area(
                (xmin, xmax, ymin, ymax),
                (b["xmin"], b["xmax"], b["ymin"], b["ymax"]),
            )
            if overlap <= 0:
                continue
            support_area += overlap
            if b["xmin"] - 0.005 <= cx <= b["xmax"] + 0.005 and b["ymin"] - 0.005 <= cy <= b["ymax"] + 0.005:
                centre_supported = True

            # Avoid the scoring penalty and physical fragility of putting an
            # ordinary hard bag on a soft or priority bag.
            if b.get("is_soft", False) and not item_soft:
                bad_support = True
            if b.get("is_prioritized", False) and not item_priority:
                bad_support = True

        return min(1.0, support_area / area), centre_supported, bad_support

    def _included(
        self,
        container: dict,
        local_pos: tuple[float, float, float],
        half: tuple[float, float, float],
    ) -> bool:
        n_vecs = np.asarray(container.get("n_vecs", []), dtype=float)
        points = np.asarray(container.get("points", []), dtype=float)
        if n_vecs.size == 0 or points.size == 0:
            return False
        offset_x = float(container.get("center", (0.0, 0.0, 0.0))[0])
        global_pos = np.asarray((local_pos[0] + offset_x, local_pos[1], local_pos[2]), dtype=float)
        dots = (n_vecs * (global_pos - points)).sum(axis=1) + np.abs(n_vecs).dot(np.asarray(half))
        return bool(np.all(dots <= self.inclusion_margin))

    def _transport_clear(
        self,
        container: dict,
        candidate: tuple[float, float, float, float, float, float],
        half: tuple[float, float, float],
        obstacles: list[dict],
        support_kind: str,
    ) -> bool:
        xmin, xmax, ymin, ymax, zmin, zmax = candidate
        hx, hy, hz = half
        x = (xmin + xmax) / 2
        y = (ymin + ymax) / 2
        z = (zmin + zmax) / 2
        length = float(container["length"])
        width = float(container["width"])
        thickness = float(container["thickness"])
        cut_x = float(container.get("cut_x", 0.0))
        height = float(container["height"])
        buffer = float(container.get("buffer", 0.0))

        x_start_min = -length / 2 + thickness + cut_x + hx + 0.01
        x_start_max = length / 2 - thickness - hx - 0.01
        start_x = min(max(x, x_start_min), x_start_max)

        floor_surface = thickness
        shelf_surface = height / 2 + thickness + buffer
        bottom = zmin
        effective_lift = 0.08
        if 0 <= bottom - floor_surface <= 0.05 or 0 <= bottom - shelf_surface <= 0.05:
            effective_lift = 0.0

        path_z = min(height + buffer - thickness - hz - 0.01, z + effective_lift)
        # Stage 1: straight from the opening along +Y.
        stage1 = {
            "xmin": start_x - hx,
            "xmax": start_x + hx,
            "ymin": -width / 2 - hy,
            "ymax": y + hy,
            "zmin": path_z - hz,
            "zmax": path_z + hz,
        }
        # Stage 2: lateral X correction at the target depth.
        stage2 = {
            "xmin": min(start_x, x) - hx,
            "xmax": max(start_x, x) + hx,
            "ymin": y - hy,
            "ymax": y + hy,
            "zmin": path_z - hz,
            "zmax": path_z + hz,
        }

        for obstacle in obstacles:
            # Ignore an item directly supporting the candidate when the lifted
            # path is safely above it; the distance test below naturally does
            # this in almost every case.
            if self._aabb_distance(stage1, obstacle) < self.transport_margin:
                return False
            if self._aabb_distance(stage2, obstacle) < self.transport_margin:
                return False
        return True

    @staticmethod
    def _container_depth(depth_maps: Any, container_idx: int) -> np.ndarray | None:
        if depth_maps is None:
            return None
        try:
            depth = np.asarray(depth_maps[container_idx], dtype=np.float32)
        except (IndexError, TypeError, ValueError):
            return None
        if depth.ndim != 2 or depth.size == 0:
            return None
        return depth

    @staticmethod
    def _depth_frame(
        depth: np.ndarray,
        container: dict,
    ) -> tuple[float, float, float]:
        h, w = depth.shape
        target_aspect = float(w) / max(float(h), 1.0)
        length = float(container["length"])
        height = float(container["height"])
        container_aspect = length / max(height, 1e-9)

        if container_aspect > target_aspect:
            phys_w = length
            phys_h = length / target_aspect
        else:
            phys_h = height
            phys_w = height * target_aspect

        center_z = height / 2.0 + float(container.get("buffer", 0.0))
        return phys_w, phys_h, center_z

    def _candidate_depth_region(
        self,
        depth: np.ndarray,
        container: dict,
        candidate: tuple[float, float, float, float, float, float],
    ) -> tuple[slice, slice, float] | None:
        xmin, xmax, ymin, _, zmin, zmax = candidate
        h, w = depth.shape
        phys_w, phys_h, center_z = self._depth_frame(depth, container)

        left = -phys_w / 2.0
        top = center_z + phys_h / 2.0

        c0 = int(math.floor((xmin - left) / phys_w * w))
        c1 = int(math.ceil((xmax - left) / phys_w * w))
        r0 = int(math.floor((top - zmax) / phys_h * h))
        r1 = int(math.ceil((top - zmin) / phys_h * h))

        c0, c1 = max(0, c0), min(w, c1)
        r0, r1 = max(0, r0), min(h, r1)
        if c0 >= c1 or r0 >= r1:
            return None

        front_depth = ymin + float(container["width"]) / 2.0
        front_depth = max(0.001, front_depth - self.transport_margin)
        return slice(r0, r1), slice(c0, c1), front_depth

    def _route_shadow_penalty(
        self,
        depth: np.ndarray,
        container: dict,
        candidate: tuple[float, float, float, float, float, float],
    ) -> float:
        region_info = self._candidate_depth_region(depth, container, candidate)
        if region_info is None:
            return 0.0

        rows, cols, front_depth = region_info
        valid_all = depth > 1e-6
        total_reach = float(depth[valid_all].sum())
        total_valid = int(valid_all.sum())
        if total_reach <= 1e-9 or total_valid <= 0:
            return 0.0

        region_depth = depth[rows, cols]
        valid = region_depth > 1e-6
        if not np.any(valid):
            return 0.0

        lost = np.maximum(region_depth[valid] - front_depth, 0.0)
        shadow_fraction = float(lost.sum()) / total_reach
        projection_fraction = float(valid.sum()) / total_valid

        width = max(float(container["width"]), 1e-9)
        frontness = max(0.0, min(1.0, 1.0 - front_depth / width))

        return (
            self.route_shadow_weight * shadow_fraction
            + self.route_projection_weight * projection_fraction * frontness
        )

    def _packed_boxes(self, container: dict) -> list[dict]:
        offset_x = float(container.get("center", (0.0, 0.0, 0.0))[0])
        boxes: list[dict] = []
        for item in container.get("packed_items", []):
            pos = item.get("pos")
            if pos is None:
                continue
            half = self._world_aabb_half(item)
            x = float(pos[0]) - offset_x
            y = float(pos[1])
            z = float(pos[2])
            boxes.append({
                "xmin": x - half[0], "xmax": x + half[0],
                "ymin": y - half[1], "ymax": y + half[1],
                "zmin": z - half[2], "zmax": z + half[2],
                "is_soft": bool(item.get("is_soft", False)),
                "is_prioritized": bool(item.get("is_prioritized", False)),
                "static": False,
            })
        return boxes

    def _shelf_boxes(self, container: dict) -> list[dict]:
        length = float(container["length"])
        width = float(container["width"])
        height = float(container["height"])
        thickness = float(container["thickness"])
        cut_x = float(container.get("cut_x", 0.0))
        buffer = float(container.get("buffer", 0.0))
        zmin = height / 2 + buffer
        zmax = zmin + thickness

        shelves = [{
            "xmin": -length / 2 + thickness,
            "xmax": -length / 2 + thickness + cut_x,
            "ymin": -width / 2 + thickness,
            "ymax": width / 2 - thickness,
            "zmin": zmin,
            "zmax": zmax,
            "static": True,
            "is_soft": False,
            "is_prioritized": False,
        }]
        if bool(container.get("shelf", False)):
            shelves.append({
                "xmin": -length / 2 + thickness / 2,
                "xmax": length / 2 - thickness / 2,
                "ymin": thickness,
                "ymax": width / 2 - thickness,
                "zmin": zmin,
                "zmax": zmax,
                "static": True,
                "is_soft": False,
                "is_prioritized": False,
            })
        return shelves

    def _intersects(self, candidate: tuple, obstacles: list[dict]) -> bool:
        xmin, xmax, ymin, ymax, zmin, zmax = candidate
        for b in obstacles:
            overlap_x = min(xmax, b["xmax"]) - max(xmin, b["xmin"])
            overlap_y = min(ymax, b["ymax"]) - max(ymin, b["ymin"])
            overlap_z = min(zmax, b["zmax"]) - max(zmin, b["zmin"])
            if overlap_x > 0.002 and overlap_y > 0.002 and overlap_z > 0.002:
                return True
        return False

    @staticmethod
    def _aabb_distance(a: dict, b: dict) -> float:
        dx = max(b["xmin"] - a["xmax"], a["xmin"] - b["xmax"], 0.0)
        dy = max(b["ymin"] - a["ymax"], a["ymin"] - b["ymax"], 0.0)
        dz = max(b["zmin"] - a["zmax"], a["zmin"] - b["zmax"], 0.0)
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    @staticmethod
    def _rect_overlap_area(a: tuple, b: tuple) -> float:
        return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) * max(
            0.0, min(a[3], b[3]) - max(a[2], b[2])
        )

    @staticmethod
    def _unique_in_range(values: Iterable[float], low: float, high: float, reverse: bool = False) -> list[float]:
        rounded = {round(float(v), 5) for v in values if low - 1e-8 <= float(v) <= high + 1e-8}
        return sorted(rounded, reverse=reverse)

    @staticmethod
    def _volume(item: dict) -> float:
        return float(item["length"]) * float(item["width"]) * float(item["height"])

    @staticmethod
    def _oriented_dims(item: dict, orientation: int) -> tuple[float, float, float]:
        original = (float(item["length"]), float(item["width"]), float(item["height"]))
        order = _ORIENTED_DIMS[orientation]
        return original[order[0]], original[order[1]], original[order[2]]

    @staticmethod
    def _world_aabb_half(item: dict) -> tuple[float, float, float]:
        half = np.asarray(
            [float(item["length"]) / 2, float(item["width"]) / 2, float(item["height"]) / 2],
            dtype=float,
        )
        orn = item.get("orn")
        if orn is None:
            return float(half[0]), float(half[1]), float(half[2])
        x, y, z, w = map(float, orn)
        rotation = np.asarray([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        world_half = np.abs(rotation).dot(half)
        return float(world_half[0]), float(world_half[1]), float(world_half[2])

    def _fallback_from_geometry(self, pool: list, containers: list) -> dict:
        item = pool[0]
        container = containers[0]
        # This is only reached when the conservative search found no valid
        # candidate. Choose a legal-looking floor position rather than a random
        # action so logs remain interpretable.
        orientation = min(range(6), key=lambda o: self._oriented_dims(item, o)[2])
        dx, dy, dz = self._oriented_dims(item, orientation)
        x = float(container["length"]) / 2 - float(container["thickness"]) - dx / 2 - 0.02
        y = -float(container["width"]) / 2 + float(container["thickness"]) + dy / 2 + 0.02
        z = float(container["thickness"]) + dz / 2 + self.floor_gap
        return {
            "item_idx": 0,
            "container_idx": 0,
            "place_pos": np.asarray([x, y, z], dtype=np.float32),
            "orientation": int(orientation),
        }

    @staticmethod
    def _fallback_action() -> dict:
        return {
            "item_idx": 0,
            "container_idx": 0,
            "place_pos": np.asarray([0.0, 0.0, 0.5], dtype=np.float32),
            "orientation": 0,
        }
