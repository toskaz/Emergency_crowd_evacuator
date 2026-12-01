from collections import deque
import logging

from controls.action import Action
from controls.drone_assignment import calculate_drone_assignments
from graph_approach.navigation_graphx import NavigationGraphx
from grids.cluster import ClusterType, StairCluster
from grids.cluster_grid import ClusterGrid
from grids.floor import Floor
from grids.grid import Grid
from grids.map_grid import Map_Grid
from map.cell import CellType, EVACUEE_CELLS
from grids.sparse_grid import SparseGrid


logger = logging.getLogger(__name__)


ACTION_DIRECTIONS = {
    Action.STAY: (0, 0),
    Action.UP: (0, -1),
    Action.DOWN: (0, 1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
}


class Grid_World:

    def __init__(self):
        self.floors = {}
        self.active_floor_id = 0
        self.same_height_for_all = True
        self.pending_stair_endpoint = None
        self.stair_link_error = None
        self.stair_link_notice = None
        self.stair_link_notice_time = 0.0
        self.changed_floor_ids = set()
        self.navigation_graph = None
        self.drone_ids = {}
        self.door_flow = None
        self.flow_forecast = None
        self.is_compiled_for_simulation = True
        if self.floors:
            self.rebuild_map_data()

    def add_floor_from_map(self, map_grid, floor_height_m=3.0):
        floor_id = len(self.floors)
        is_sparse = getattr(map_grid, "is_sparse", False)
        if floor_id == 0 and is_sparse:
            self.is_compiled_for_simulation = False
        self.floors[floor_id] = Floor(floor_id, map_grid, floor_height_m=floor_height_m)
        self.active_floor_id = floor_id if floor_id == 0 else self.active_floor_id
        if self.is_compiled_for_simulation:
            self.rebuild_map_data()
        else:
            self.rebuild_editor_clusters([floor_id])

    def delete_floor(self, deleted_floor_id):
        if len(self.floors) <= 1 or deleted_floor_id not in self.floors:
            return False

        old_links = self._snapshot_stair_links()
        ordered_ids = sorted(self.floors.keys())
        idx_map = {}
        new_floors = {}
        new_idx = 0
        for old_id in ordered_ids:
            if old_id == deleted_floor_id:
                continue
            fl = self.floors[old_id]
            fl.id = new_idx
            new_floors[new_idx] = fl
            idx_map[old_id] = new_idx
            new_idx += 1

        for fl in new_floors.values():
            for cluster in fl.cluster_grid.clusters:
                if isinstance(cluster, StairCluster):
                    cluster.linked_to = None

        for (fa, ca), (fb, cb) in old_links:
            if fa == deleted_floor_id or fb == deleted_floor_id:
                continue
            if fa not in idx_map or fb not in idx_map:
                continue
            nfa = idx_map[fa]
            nfb = idx_map[fb]
            c_a = new_floors[nfa].cluster_grid.clusters[ca] if 0 <= ca < len(new_floors[nfa].cluster_grid.clusters) else None
            c_b = new_floors[nfb].cluster_grid.clusters[cb] if 0 <= cb < len(new_floors[nfb].cluster_grid.clusters) else None
            if isinstance(c_a, StairCluster) and isinstance(c_b, StairCluster):
                c_a.linked_to = (nfb, cb)
                c_b.linked_to = (nfa, ca)

        if self.pending_stair_endpoint is not None:
            pf, pc = self.pending_stair_endpoint
            if pf == deleted_floor_id or pf not in idx_map:
                self.pending_stair_endpoint = None
            else:
                self.pending_stair_endpoint = (idx_map[pf], pc)

        self.floors = new_floors
        self.changed_floor_ids.clear()
        self.active_floor_id = min(deleted_floor_id, len(self.floors) - 1)
        self.stair_link_notice = None
        self.stair_link_error = None
        self.rebuild_navigation()
        return True

    def to_dict(self):
        floors = []
        compiled_floors = {}
        for floor_id, floor in self.floors.items():
            compiled_grid, origin = floor.editor_grid.compile_to_map_grid(
                padding=2, fallback_size=(10, 10)
            )
            compiled_floors[floor_id] = (compiled_grid, origin)
            cells = [
                [int(compiled_grid.get(x, y)) for x in range(compiled_grid.width)]
                for y in range(compiled_grid.height)
            ]
            floor_entry = {
                "floor_id": floor_id,
                "width": compiled_grid.width,
                "height": compiled_grid.height,
                "origin": [origin[0], origin[1]],
                "cell_size_m": floor.cell_size_m,
                "floor_height_m": floor.floor_height_m,
                "cells": cells,
                "sparse_cells": floor.editor_grid.to_sparse_dict(),
            }
            if floor.plan_reference:
                plan_ref = dict(floor.plan_reference)
                if getattr(floor, "plan_origin", None) is not None:
                    plan_ref["plan_origin"] = list(floor.plan_origin)
                if getattr(floor, "plan_grid_size", None) is not None:
                    plan_ref["plan_grid_size"] = list(floor.plan_grid_size)
                floor_entry["plan_reference"] = plan_ref
            floors.append(floor_entry)

        editor_links = self._snapshot_stair_links_by_cells(
            use_crop_origin=self.is_compiled_for_simulation
        )
        # Numeric stair links use the legacy cluster numbering.
        temp_cluster_grids = {
            fid: ClusterGrid(compiled_grid, legacy_door_detection=True)
            for fid, (compiled_grid, _) in compiled_floors.items()
        }

        stair_links = []
        stair_link_cells = []
        for (fa, ed_cells_a), (fb, ed_cells_b) in editor_links:
            stair_link_cells.append([
                [fa, sorted([list(c) for c in ed_cells_a])],
                [fb, sorted([list(c) for c in ed_cells_b])],
            ])
            ox_a, oy_a = compiled_floors[fa][1]
            ox_b, oy_b = compiled_floors[fb][1]
            shifted_a = {(x - ox_a, y - oy_a) for x, y in ed_cells_a}
            shifted_b = {(x - ox_b, y - oy_b) for x, y in ed_cells_b}
            cid_a = next(
                (
                    cid
                    for cid, c in enumerate(temp_cluster_grids[fa].clusters)
                    if isinstance(c, StairCluster) and shifted_a.intersection(c.cells)
                ),
                None,
            )
            cid_b = next(
                (
                    cid
                    for cid, c in enumerate(temp_cluster_grids[fb].clusters)
                    if isinstance(c, StairCluster) and shifted_b.intersection(c.cells)
                ),
                None,
            )
            if cid_a is not None and cid_b is not None:
                stair_links.append([[fa, cid_a], [fb, cid_b]])

        return {
            "same_height_for_all": self.same_height_for_all,
            "floors": floors,
            "stair_links": stair_links,
            "stair_link_cells": stair_link_cells,
        }

    def from_dict(self, data):
        self.floors = {}
        self.same_height_for_all = data["same_height_for_all"]
        self.pending_stair_endpoint = None
        self.stair_link_error = None
        self.stair_link_notice = None
        self.stair_link_notice_time = 0.0
        self.changed_floor_ids = set()
        self.navigation_graph = None
        self.drone_ids = {}
        self.is_compiled_for_simulation = False

        loaded_origins = {}
        for floor_data in data["floors"]:
            floor_id = floor_data["floor_id"]
            width = floor_data["width"]
            height = floor_data["height"]
            plan_ref = floor_data.get("plan_reference")

            if "sparse_cells" in floor_data:
                sparse_grid = SparseGrid.from_sparse_dict(floor_data["sparse_cells"])
                raw_origin = floor_data.get("origin", [0, 0])
                ox, oy = int(raw_origin[0]), int(raw_origin[1])
            else:
                if "origin" in floor_data:
                    ox, oy = int(floor_data["origin"][0]), int(floor_data["origin"][1])
                else:
                    ox, oy = -(width // 2), -(height // 2)
                sparse_grid = SparseGrid(CellType.EMPTY)
                for y, row in enumerate(floor_data["cells"]):
                    for x, cell_value in enumerate(row):
                        val = CellType(cell_value)
                        if val != CellType.EMPTY:
                            sparse_grid.set(x + ox, y + oy, val)

            loaded_origins[floor_id] = (ox, oy)
            sparse_grid.cell_size_m = floor_data["cell_size_m"]
            sparse_grid.plan_reference = plan_ref
            if isinstance(plan_ref, dict) and "plan_origin" in plan_ref:
                po = plan_ref["plan_origin"]
                sparse_grid.plan_origin = (int(po[0]), int(po[1]))
            else:
                sparse_grid.plan_origin = (ox, oy)
            if isinstance(plan_ref, dict) and "plan_grid_size" in plan_ref:
                ps = plan_ref["plan_grid_size"]
                sparse_grid.plan_grid_size = (int(ps[0]), int(ps[1]))
            else:
                sparse_grid.plan_grid_size = (width, height)

            floor = Floor(floor_id, sparse_grid, floor_height_m=floor_data["floor_height_m"])
            self.floors[floor_id] = floor

        if self.floors:
            self.active_floor_id = 0

        self.rebuild_editor_clusters()

        if "stair_link_cells" in data:
            editor_links = [
                (
                    (int(fa), frozenset((int(c[0]), int(c[1])) for c in cells_a)),
                    (int(fb), frozenset((int(c[0]), int(c[1])) for c in cells_b)),
                )
                for (fa, cells_a), (fb, cells_b) in data["stair_link_cells"]
            ]
            self._restore_stair_links_from_editor_cells(editor_links, use_crop_origin=False)
        elif data.get("stair_links"):
            temp_cluster_grids = {}
            for floor_data in data["floors"]:
                fid = floor_data["floor_id"]
                w, h = floor_data["width"], floor_data["height"]
                mg = Map_Grid(w, h, CellType.EMPTY)
                for y, row in enumerate(floor_data["cells"]):
                    for x, cell_value in enumerate(row):
                        mg.set(x, y, CellType(cell_value))
                temp_cluster_grids[fid] = ClusterGrid(mg, legacy_door_detection=True)

            editor_links = []
            for source_list, target_list in data["stair_links"]:
                fa, ca = int(source_list[0]), int(source_list[1])
                fb, cb = int(target_list[0]), int(target_list[1])
                cg_a = temp_cluster_grids.get(fa)
                cg_b = temp_cluster_grids.get(fb)
                if cg_a is None or cg_b is None:
                    continue
                if not (0 <= ca < len(cg_a.clusters)) or not (0 <= cb < len(cg_b.clusters)):
                    continue
                ox_a, oy_a = loaded_origins.get(fa, (0, 0))
                ox_b, oy_b = loaded_origins.get(fb, (0, 0))
                cells_a = frozenset((x + ox_a, y + oy_a) for x, y in cg_a.clusters[ca].cells)
                cells_b = frozenset((x + ox_b, y + oy_b) for x, y in cg_b.clusters[cb].cells)
                editor_links.append(((fa, cells_a), (fb, cells_b)))
            self._restore_stair_links_from_editor_cells(editor_links, use_crop_origin=False)

    @property
    def active_floor(self):
        return self.floors[self.active_floor_id]

    @property
    def active_editor_grid(self):
        return self.active_floor.editor_grid

    @property
    def map_grid(self):
        return self.active_floor.map_grid

    @property
    def wall_and_exit_grid(self):
        return self.active_floor.wall_and_exit_grid

    @property
    def evacuee_occupancy_grid(self):
        return self.active_floor.evacuee_occupancy_grid

    @property
    def drone_occupancy_grid(self):
        return self.active_floor.drone_occupancy_grid

    @property
    def simulation_grid(self):
        return self.active_floor.simulation_grid

    @property
    def temporary_wall_grid(self):
        return self.active_floor.temporary_wall_grid

    @property
    def cluster_grid(self):
        return self.active_floor.cluster_grid

    @property
    def distance_map(self):
        return self.active_floor.distance_map

    @property
    def exits(self):
        return self.map_grid.exits

    def set_active_floor(self, floor_id):
        if floor_id not in self.floors:
            return False
        previous_floor_id = self.active_floor_id
        self.active_floor_id = floor_id
        if floor_id != previous_floor_id:
            logger.debug(
                "Active floor switched: %d -> %d",
                previous_floor_id + 1,
                floor_id + 1,
            )
        return True

    def rebuild_editor_clusters(self, floor_ids=None):
        floors_to_rebuild = set(self.floors if floor_ids is None else floor_ids)
        stair_links = self._snapshot_stair_links()
        old_stair_clusters = self._snapshot_stair_clusters(floors_to_rebuild)
        pending_stair_endpoint = self.pending_stair_endpoint

        for floor_id in floors_to_rebuild:
            self.floors[floor_id].rebuild_editor_clusters()

        stair_successors = self._restore_stair_links(
            stair_links, old_stair_clusters, floors_to_rebuild
        )
        if pending_stair_endpoint is not None:
            if pending_stair_endpoint[0] in floors_to_rebuild:
                self.pending_stair_endpoint = stair_successors.get(
                    pending_stair_endpoint
                )
            else:
                self.pending_stair_endpoint = pending_stair_endpoint
        self.changed_floor_ids.difference_update(floors_to_rebuild)

    def _snapshot_stair_links_by_cells(self, use_crop_origin=False):
        links = []
        for (fa, ca), (fb, cb) in self._snapshot_stair_links():
            fl_a = self.floors[fa]
            fl_b = self.floors[fb]
            ox_a, oy_a = fl_a.crop_origin if use_crop_origin else (0, 0)
            ox_b, oy_b = fl_b.crop_origin if use_crop_origin else (0, 0)
            cells_a = frozenset(
                (x + ox_a, y + oy_a)
                for x, y in fl_a.cluster_grid.clusters[ca].cells
            )
            cells_b = frozenset(
                (x + ox_b, y + oy_b)
                for x, y in fl_b.cluster_grid.clusters[cb].cells
            )
            links.append(((fa, cells_a), (fb, cells_b)))
        return links

    def _restore_stair_links_from_editor_cells(self, editor_links, use_crop_origin=False):
        for (fa, ed_cells_a), (fb, ed_cells_b) in editor_links:
            fl_a = self.floors.get(fa)
            fl_b = self.floors.get(fb)
            if fl_a is None or fl_b is None:
                continue
            ox_a, oy_a = fl_a.crop_origin if use_crop_origin else (0, 0)
            ox_b, oy_b = fl_b.crop_origin if use_crop_origin else (0, 0)
            target_a = {(x - ox_a, y - oy_a) for x, y in ed_cells_a}
            target_b = {(x - ox_b, y - oy_b) for x, y in ed_cells_b}

            cid_a = next(
                (
                    cid
                    for cid, c in enumerate(fl_a.cluster_grid.clusters)
                    if isinstance(c, StairCluster) and target_a.intersection(c.cells)
                ),
                None,
            )
            cid_b = next(
                (
                    cid
                    for cid, c in enumerate(fl_b.cluster_grid.clusters)
                    if isinstance(c, StairCluster) and target_b.intersection(c.cells)
                ),
                None,
            )
            if cid_a is None or cid_b is None or fa == fb:
                continue
            fl_a.cluster_grid.clusters[cid_a].linked_to = (fb, cid_b)
            fl_b.cluster_grid.clusters[cid_b].linked_to = (fa, cid_a)

    def _snapshot_pending_stair_cells(self, use_crop_origin=False):
        if self.pending_stair_endpoint is None:
            return None
        pf, pc = self.pending_stair_endpoint
        fl = self.floors.get(pf)
        if fl is None or not (0 <= pc < len(fl.cluster_grid.clusters)):
            return None
        ox, oy = fl.crop_origin if use_crop_origin else (0, 0)
        return pf, frozenset(
            (x + ox, y + oy) for x, y in fl.cluster_grid.clusters[pc].cells
        )

    def _restore_pending_stair_from_cells(self, pending_cells, use_crop_origin=False):
        if pending_cells is None:
            self.pending_stair_endpoint = None
            return
        pf, ed_cells = pending_cells
        fl = self.floors.get(pf)
        if fl is None:
            self.pending_stair_endpoint = None
            return
        ox, oy = fl.crop_origin if use_crop_origin else (0, 0)
        target = {(x - ox, y - oy) for x, y in ed_cells}
        cid = next(
            (
                idx
                for idx, c in enumerate(fl.cluster_grid.clusters)
                if isinstance(c, StairCluster) and target.intersection(c.cells)
            ),
            None,
        )
        self.pending_stair_endpoint = (pf, cid) if cid is not None else None

    def compile_for_simulation(self, padding=2, fallback_size=(10, 10)):
        """Compile each floor's sparse editor grid into a 2-cell-padded simulation Map_Grid."""
        if self.is_compiled_for_simulation:
            return {fid: fl.crop_origin for fid, fl in self.floors.items()}

        editor_links = self._snapshot_stair_links_by_cells(use_crop_origin=False)
        pending_cells = self._snapshot_pending_stair_cells(use_crop_origin=False)

        origins = {}
        for floor_id, floor in self.floors.items():
            ox, oy = floor.compile_from_editor(
                padding=padding, fallback_size=fallback_size
            )
            origins[floor_id] = (ox, oy)
            if floor.view_camera_offset_x is not None:
                d_size = floor.view_drawing_size or 8
                floor.view_camera_offset_x += ox * d_size
                floor.view_camera_offset_y += oy * d_size

        self._restore_stair_links_from_editor_cells(editor_links, use_crop_origin=True)
        self._restore_pending_stair_from_cells(pending_cells, use_crop_origin=True)

        self.navigation_graph = NavigationGraphx(self.floors)
        self.build_distance_maps()
        self.build_drone_assignments()
        self.changed_floor_ids.clear()
        self.is_compiled_for_simulation = True
        return origins

    def restore_editor_state(self):
        """Restore uncropped infinite editor grids and original coordinates from simulation."""
        if not self.is_compiled_for_simulation:
            return

        editor_links = self._snapshot_stair_links_by_cells(use_crop_origin=True)
        pending_cells = self._snapshot_pending_stair_cells(use_crop_origin=True)

        for floor in self.floors.values():
            ox, oy = floor.crop_origin
            if floor.view_camera_offset_x is not None:
                d_size = floor.view_drawing_size or 8
                floor.view_camera_offset_x -= ox * d_size
                floor.view_camera_offset_y -= oy * d_size
            floor.restore_to_editor()

        self._restore_stair_links_from_editor_cells(editor_links, use_crop_origin=False)
        self._restore_pending_stair_from_cells(pending_cells, use_crop_origin=False)
        self.changed_floor_ids.clear()
        self.is_compiled_for_simulation = False

    def rebuild_map_data(self, floor_ids=None):
        floors_to_rebuild = set(self.floors if floor_ids is None else floor_ids)
        stair_links = self._snapshot_stair_links()
        old_stair_clusters = self._snapshot_stair_clusters(floors_to_rebuild)
        pending_stair_endpoint = self.pending_stair_endpoint

        for floor_id in floors_to_rebuild:
            self.floors[floor_id].rebuild_map_data()

        stair_successors = self._restore_stair_links(
            stair_links, old_stair_clusters, floors_to_rebuild
        )
        if pending_stair_endpoint is not None:
            if pending_stair_endpoint[0] in floors_to_rebuild:
                self.pending_stair_endpoint = stair_successors.get(
                    pending_stair_endpoint
                )
            else:
                self.pending_stair_endpoint = pending_stair_endpoint
        self.navigation_graph = NavigationGraphx(self.floors)
        self.build_distance_maps()
        self.build_drone_assignments()
        self.changed_floor_ids.difference_update(floors_to_rebuild)

    def _snapshot_stair_clusters(self, floor_ids):
        return {
            floor_id: [
                (cluster_id, set(cluster.cells))
                for cluster_id, cluster in enumerate(
                    self.floors[floor_id].cluster_grid.clusters
                )
                if isinstance(cluster, StairCluster)
            ]
            for floor_id in floor_ids
        }

    def _snapshot_stair_links(self):
        links = []
        for floor_id, floor in self.floors.items():
            for cluster_id, cluster in enumerate(floor.cluster_grid.clusters):
                if not isinstance(cluster, StairCluster) or cluster.linked_to is None:
                    continue

                source_node = (floor_id, cluster_id)
                if source_node >= cluster.linked_to:
                    continue

                target_floor_id, target_cluster_id = cluster.linked_to
                target_floor = self.floors.get(target_floor_id)
                if target_floor is None or not (
                    0 <= target_cluster_id < len(target_floor.cluster_grid.clusters)
                ):
                    continue

                target_cluster = target_floor.cluster_grid.clusters[target_cluster_id]
                if not isinstance(target_cluster, StairCluster):
                    continue

                links.append((source_node, cluster.linked_to))
        return links

    def _restore_stair_links(self, old_links, old_stair_clusters, floors_to_rebuild):
        stair_successors = {}
        for floor_id, old_clusters in old_stair_clusters.items():
            candidate_lists = {}
            new_clusters = self.floors[floor_id].cluster_grid.clusters
            for old_cluster_id, old_cells in old_clusters:
                candidate_lists[old_cluster_id] = [
                    new_cluster_id
                    for new_cluster_id, new_cluster in enumerate(new_clusters)
                    if isinstance(new_cluster, StairCluster)
                    and old_cells.intersection(new_cluster.cells)
                ]

            assignments = self._assign_stair_successors(candidate_lists)
            stair_successors.update(
                {
                    (floor_id, old_cluster_id): (floor_id, new_cluster_id)
                    for old_cluster_id, new_cluster_id in assignments.items()
                }
            )

        for old_first_node, old_second_node in old_links:
            first_node = self._restored_stair_node(
                old_first_node, stair_successors, floors_to_rebuild
            )
            second_node = self._restored_stair_node(
                old_second_node, stair_successors, floors_to_rebuild
            )
            first_cluster = (
                self._get_stair_cluster(first_node) if first_node is not None else None
            )
            second_cluster = (
                self._get_stair_cluster(second_node) if second_node is not None else None
            )

            if first_cluster is None or second_cluster is None:
                if (
                    first_cluster is not None
                    and first_cluster.linked_to == old_second_node
                ):
                    first_cluster.linked_to = None
                if (
                    second_cluster is not None
                    and second_cluster.linked_to == old_first_node
                ):
                    second_cluster.linked_to = None
                continue
            if first_node[0] == second_node[0]:
                continue
            link_changed = (
                first_cluster.linked_to != second_node
                or second_cluster.linked_to != first_node
            )
            first_cluster.linked_to = second_node
            second_cluster.linked_to = first_node
            if link_changed:
                self._log_stair_link(first_node, second_node)
        return stair_successors

    def _restored_stair_node(self, old_node, stair_successors, floors_to_rebuild):
        if old_node[0] in floors_to_rebuild:
            return stair_successors.get(old_node)
        return old_node

    def _assign_stair_successors(self, candidate_lists):
        assignments = {}
        claimants = {}

        for old_cluster_id, candidates in candidate_lists.items():
            if len(candidates) != 1:
                continue
            self._claim_stair_successor(
                old_cluster_id,
                candidate_lists,
                assignments,
                claimants,
                set(),
                set(),
            )

        for old_cluster_id, candidates in candidate_lists.items():
            if len(candidates) <= 1 or old_cluster_id in assignments:
                continue
            self._claim_stair_successor(
                old_cluster_id,
                candidate_lists,
                assignments,
                claimants,
                set(),
                set(),
            )

        return assignments

    def _claim_stair_successor(
        self,
        old_cluster_id,
        candidate_lists,
        assignments,
        claimants,
        visited_clusters,
        visited_candidates,
    ):
        if old_cluster_id in visited_clusters:
            return False
        visited_clusters.add(old_cluster_id)
        candidates = candidate_lists[old_cluster_id]
        current_candidate = assignments.get(old_cluster_id)

        for candidate_id in candidates:
            if candidate_id == current_candidate or candidate_id in visited_candidates:
                continue
            if candidate_id not in claimants:
                self._set_stair_successor(
                    old_cluster_id, candidate_id, assignments, claimants
                )
                return True

        candidate_index = 0
        while candidate_index < len(candidates):
            candidate_id = candidates[candidate_index]
            if candidate_id == current_candidate or candidate_id in visited_candidates:
                candidate_index += 1
                continue

            visited_candidates.add(candidate_id)
            claimant_id = claimants[candidate_id]
            if self._claim_stair_successor(
                claimant_id,
                candidate_lists,
                assignments,
                claimants,
                visited_clusters,
                visited_candidates,
            ):
                self._set_stair_successor(
                    old_cluster_id, candidate_id, assignments, claimants
                )
                return True
            candidates.pop(candidate_index)
        return False

    @staticmethod
    def _set_stair_successor(old_cluster_id, candidate_id, assignments, claimants):
        previous_candidate_id = assignments.get(old_cluster_id)
        if previous_candidate_id is not None:
            del claimants[previous_candidate_id]
        assignments[old_cluster_id] = candidate_id
        claimants[candidate_id] = old_cluster_id

    def _get_stair_cluster(self, node):
        floor_id, cluster_id = node
        floor = self.floors.get(floor_id)
        if floor is None or not (0 <= cluster_id < len(floor.cluster_grid.clusters)):
            return None
        cluster = floor.cluster_grid.clusters[cluster_id]
        return cluster if isinstance(cluster, StairCluster) else None

    @staticmethod
    def _log_stair_link(first_node, second_node):
        logger.info(
            "Stair clusters linked: floor %d cluster %d <-> floor %d cluster %d",
            first_node[0],
            first_node[1],
            second_node[0],
            second_node[1],
        )

    def stair_cluster_at(self, floor_id, x, y):
        floor = self.floors[floor_id]
        if not floor.cluster_grid.in_bounds(x, y):
            return None
        cluster_id = floor.cluster_grid.get(x, y)
        if cluster_id is None or cluster_id < 0:
            return None
        cluster = floor.cluster_grid.clusters[cluster_id]
        if not isinstance(cluster, StairCluster):
            return None
        return floor_id, cluster_id

    def stair_arrival(self, entity, entity_type, reserved=()):
        floor_id = getattr(entity, "floor_id", 0)
        source_node = self.stair_cluster_at(floor_id, entity.grid_x, entity.grid_y)
        if source_node is None:
            return None

        source_cluster = self._get_stair_cluster(source_node)
        if source_cluster.linked_to is None:
            return None

        target_node = source_cluster.linked_to
        target_cluster = self._get_stair_cluster(target_node)
        if target_cluster is None:
            return None

        target_floor_id = target_node[0]
        occupancy = self._occupancy_grid(target_floor_id, entity_type)
        distances = self.floors[target_floor_id].distance_map
        reserved = set(reserved)

        candidates = sorted(
            target_cluster.cells,
            key=lambda cell: (
                occupancy.get(*cell) is not None,
                distances[cell[1]][cell[0]] if distances is not None else float("inf"),
                abs(cell[0] - entity.grid_x) + abs(cell[1] - entity.grid_y),
                cell[1],
                cell[0],
            ),
        )
        for x, y in candidates:
            if (target_floor_id, x, y) in reserved:
                continue
            return target_floor_id, x, y
        return None

    def connect_stair_clusters(self, first_node, second_node):
        if first_node[0] == second_node[0]:
            raise ValueError("Stair clusters must be on different floors")

        first_cluster = self._get_stair_cluster(first_node)
        second_cluster = self._get_stair_cluster(second_node)
        if first_cluster is None or second_cluster is None:
            raise ValueError("Both endpoints must be stair clusters")
        if first_cluster.linked_to not in (None, second_node):
            raise ValueError("The first stair cluster is already linked")
        if second_cluster.linked_to not in (None, first_node):
            raise ValueError("The second stair cluster is already linked")

        link_changed = (
            first_cluster.linked_to != second_node
            or second_cluster.linked_to != first_node
        )
        first_cluster.linked_to = second_node
        second_cluster.linked_to = first_node
        if link_changed:
            self._log_stair_link(first_node, second_node)
        self.rebuild_navigation()
        return True

    def disconnect_stair_cluster(self, node):
        cluster = self._get_stair_cluster(node)
        if cluster is None or cluster.linked_to is None:
            return False
        partner_node = cluster.linked_to
        partner_cluster = self._get_stair_cluster(partner_node)
        cluster.linked_to = None
        if partner_cluster is not None and partner_cluster.linked_to == node:
            partner_cluster.linked_to = None
        self.rebuild_navigation()
        return True

    def get_stair_clusters(self, floor_id):
        floor = self.floors.get(floor_id)
        if not floor or not hasattr(floor, "cluster_grid") or not floor.cluster_grid:
            return []
        return [
            (cid, c) for cid, c in enumerate(floor.cluster_grid.clusters)
            if c.type is ClusterType.STAIRS and c.cells
        ]

    def get_stair_name(self, floor_id, cluster_id):
        clusters = self.get_stair_clusters(floor_id)
        for idx, (cid, _) in enumerate(clusters, start=1):
            if cid == cluster_id:
                return f"Stairs {idx}"
        return f"Stairs C{cluster_id}"

    def get_stair_badge(self, floor_id, cluster_id):
        clusters = self.get_stair_clusters(floor_id)
        for idx, (cid, _) in enumerate(clusters, start=1):
            if cid == cluster_id:
                return f"S{idx}"
        return f"S{cluster_id}"

    def get_exit_clusters(self, floor_id):
        floor = self.floors.get(floor_id)
        if not floor or not hasattr(floor, "cluster_grid") or not floor.cluster_grid:
            return []
        return [
            (cid, c) for cid, c in enumerate(floor.cluster_grid.clusters)
            if c.type is ClusterType.EXIT and c.cells
        ]

    def get_exit_name(self, floor_id, cluster_id):
        clusters = self.get_exit_clusters(floor_id)
        for idx, (cid, _) in enumerate(clusters, start=1):
            if cid == cluster_id:
                return f"Exit {idx} (F{floor_id + 1})"
        return f"Exit (F{floor_id + 1})"

    def get_exit_badge(self, floor_id, cluster_id):
        clusters = self.get_exit_clusters(floor_id)
        for idx, (cid, _) in enumerate(clusters, start=1):
            if cid == cluster_id:
                return f"E{idx}"
        return "E"

    def rebuild_navigation(self):
        if not self.is_compiled_for_simulation:
            return
        self.navigation_graph = NavigationGraphx(self.floors)
        self.build_distance_maps()
        self.build_drone_assignments()

    def route_to_closest_exit(self, start_node):
        exit_nodes = [
            (floor_id, cluster_id)
            for floor_id, floor in self.floors.items()
            for cluster_id, cluster in enumerate(floor.cluster_grid.clusters)
            if cluster.type is ClusterType.EXIT
        ]
        _, route = self.navigation_graph.distance_to_closest_source(
            exit_nodes, start_node
        )
        return route

    def plan_drone_routes(self, drones):
        routes = {}
        for drone_index, drone in enumerate(drones, start=1):
            floor_id = getattr(drone, "floor_id", 0)
            cluster_id = self.floors[floor_id].cluster_grid.get(
                drone.grid_x, drone.grid_y
            )
            route = self.route_to_closest_exit((floor_id, cluster_id))
            routes[drone] = route
            if route:
                logger.info(
                    "Found route for drone %d at floor %d, position (%d, %d): "
                    "%s (%d clusters)",
                    drone_index,
                    floor_id + 1,
                    drone.grid_x,
                    drone.grid_y,
                    route,
                    len(route),
                )
            else:
                logger.warning(
                    "No route found for drone %d at floor %d, position (%d, %d)",
                    drone_index,
                    floor_id + 1,
                    drone.grid_x,
                    drone.grid_y,
                )
        return routes

    def build_drone_assignments(self):
        drone_positions = [
            (floor_id, x, y)
            for floor_id, floor in self.floors.items()
            for y in range(floor.map_grid.height)
            for x in range(floor.map_grid.width)
            if floor.map_grid.get(x, y) == CellType.DRONE
        ]
        self.drone_ids, assignment_grids = calculate_drone_assignments(
            self, drone_positions
        )
        for floor_id, floor in self.floors.items():
            floor.drone_assignment_grid = assignment_grids[floor_id]

    def build_distance_maps(self):
        distances = {}
        pending = deque()

        for floor_id, floor in self.floors.items():
            distances[floor_id] = [
                [float("inf") for _ in range(floor.map_grid.width)]
                for _ in range(floor.map_grid.height)
            ]
            for exit_cells in floor.map_grid.exits:
                for x, y in exit_cells:
                    distances[floor_id][y][x] = 0
                    pending.append((floor_id, x, y))

        while pending:
            floor_id, x, y = pending.popleft()
            current_distance = distances[floor_id][y][x]
            floor = self.floors[floor_id]

            for delta_x, delta_y in ACTION_DIRECTIONS.values():
                if delta_x == 0 and delta_y == 0:
                    continue
                next_x = x + delta_x
                next_y = y + delta_y
                if not self.can_move_to(next_x, next_y, floor_id):
                    continue
                if distances[floor_id][next_y][next_x] <= current_distance + 1:
                    continue
                distances[floor_id][next_y][next_x] = current_distance + 1
                pending.append((floor_id, next_x, next_y))

            cluster_id = floor.cluster_grid.get(x, y)
            if cluster_id is None or cluster_id < 0:
                continue
            cluster = floor.cluster_grid.clusters[cluster_id]
            if not isinstance(cluster, StairCluster) or cluster.linked_to is None:
                continue

            target_floor_id, target_cluster_id = cluster.linked_to
            target_cluster = self._get_stair_cluster((target_floor_id, target_cluster_id))
            if target_cluster is None:
                continue
            for target_x, target_y in target_cluster.cells:
                if distances[target_floor_id][target_y][target_x] <= current_distance + 1:
                    continue
                distances[target_floor_id][target_y][target_x] = current_distance + 1
                pending.append((target_floor_id, target_x, target_y))

        for floor_id, floor in self.floors.items():
            floor.distance_map = distances[floor_id]

    def is_exit(self, x, y, floor_id=None):
        floor = self._get_floor(floor_id)
        return floor.wall_and_exit_grid.get(x, y) == CellType.EXIT

    def can_move_to(self, x, y, floor_id=None):
        return (self.can_walk_on_layout(x, y, floor_id)
                and not self._get_floor(floor_id).temporary_wall_grid.get(x, y))

    def can_walk_on_layout(self, x, y, floor_id=None):
        floor = self._get_floor(floor_id)
        return (
            floor.map_grid.in_bounds(x, y)
            and floor.wall_and_exit_grid.get(x, y) != CellType.WALL
        )

    def set_temporary_wall(self, floor_id, x, y, enabled):
        floor = self.floors[floor_id]
        if not floor.map_grid.in_bounds(x, y):
            return False
        if enabled and (
            floor.map_grid.get(x, y) != CellType.EMPTY
            or floor.evacuee_occupancy_grid.get(x, y) is not None
            or floor.drone_occupancy_grid.get(x, y) is not None
        ):
            return False
        if floor.temporary_wall_grid.get(x, y) == enabled:
            return False

        floor.temporary_wall_grid.set(x, y, enabled)
        self.build_distance_maps()
        return True

    def clear_temporary_walls(self):
        changed = False
        for floor in self.floors.values():
            changed = changed or any(
                any(row) for row in floor.temporary_wall_grid.cells
            )
            floor.temporary_wall_grid = Grid(
                floor.map_grid.width, floor.map_grid.height, False
            )
        if changed:
            self.build_distance_maps()

    def _get_floor(self, floor_id=None):
        return self.floors[self.active_floor_id if floor_id is None else floor_id]

    def set_editor_cell(self, floor_id, x, y, cell_type):
        floor = self.floors[floor_id]
        if floor.editor_grid.get(x, y) == cell_type:
            return False
        floor.editor_grid.set(x, y, cell_type)
        self.changed_floor_ids.add(floor_id)
        return True

    def set_map_cell(self, floor_id, x, y, cell_type):
        if not self.is_compiled_for_simulation:
            return self.set_editor_cell(floor_id, x, y, cell_type)
        floor = self.floors[floor_id]
        if floor.map_grid.get(x, y) == cell_type:
            return False
        floor.map_grid.set(x, y, cell_type)
        self.changed_floor_ids.add(floor_id)
        return True

    def rebuild_changed_map_data(self):
        if not self.changed_floor_ids:
            return False
        if not self.is_compiled_for_simulation:
            self.rebuild_editor_clusters(self.changed_floor_ids)
            return True
        self.rebuild_map_data(self.changed_floor_ids)
        return True

    def set_floor_height(self, floor_id, height_m, same_for_all=None):
        val = max(1.0, min(20.0, float(height_m)))
        if same_for_all is None:
            same_for_all = getattr(self, "same_height_for_all", True)
        self.same_height_for_all = bool(same_for_all)
        if same_for_all:
            for f in self.floors.values():
                f.floor_height_m = val
        elif floor_id in self.floors:
            self.floors[floor_id].floor_height_m = val

    def clear_people_and_drones(self, floor_id, simulation=None):
        if floor_id not in self.floors:
            return
        floor = self.floors[floor_id]
        to_clear = [
            (x, y)
            for x, y, val in floor.editor_grid.iter_cells()
            if val in (CellType.EVACUEE, CellType.DRONE)
        ]
        for x, y in to_clear:
            floor.editor_grid.set(x, y, CellType.EMPTY)
        for y in range(floor.map_grid.height):
            for x in range(floor.map_grid.width):
                if floor.map_grid.get(x, y) in (*EVACUEE_CELLS, CellType.DRONE):
                    floor.map_grid.set(x, y, CellType.EMPTY)
        floor.evacuee_occupancy_grid = Grid(floor.map_grid.width, floor.map_grid.height, None)
        floor.drone_occupancy_grid = Grid(floor.map_grid.width, floor.map_grid.height, None)
        if simulation is not None:
            simulation.evacuees[:] = [e for e in simulation.evacuees if getattr(e, "floor_id", 0) != floor_id]
            simulation.drones[:] = [d for d in simulation.drones if getattr(d, "floor_id", 0) != floor_id]
        self.changed_floor_ids.add(floor_id)
        self.rebuild_changed_map_data()
        if simulation is not None and self.is_compiled_for_simulation:
            self.rebuild_simulation_grid(simulation.evacuees, simulation.drones)

    def rebuild_simulation_grid(self, evacuees=(), drones=()):
        for floor in self.floors.values():
            floor.simulation_grid = floor.wall_and_exit_grid.copy()

        for evacuee in evacuees:
            if getattr(evacuee, "in_stair_transit", False):
                continue
            floor = self.floors[getattr(evacuee, "floor_id", 0)]
            cell_type = CellType.SMART_EVACUEE if evacuee.smart else CellType.EVACUEE
            floor.simulation_grid.set(evacuee.grid_x, evacuee.grid_y, cell_type)

        for drone in drones:
            if getattr(drone, "in_stair_transit", False):
                continue
            floor = self.floors[getattr(drone, "floor_id", 0)]
            floor.simulation_grid.set(drone.grid_x, drone.grid_y, CellType.DRONE)

    def add_evacuee(self, evacuee):
        floor = self.floors[getattr(evacuee, "floor_id", 0)]
        floor.evacuee_occupancy_grid.set(evacuee.grid_x, evacuee.grid_y, evacuee)

    def remove_evacuee(self, evacuee):
        floor = self.floors[getattr(evacuee, "floor_id", 0)]
        floor.evacuee_occupancy_grid.set(evacuee.grid_x, evacuee.grid_y, None)

    def add_drone(self, drone):
        floor = self.floors[getattr(drone, "floor_id", 0)]
        floor.drone_occupancy_grid.set(drone.grid_x, drone.grid_y, drone)

    def remove_drone(self, drone):
        floor = self.floors[getattr(drone, "floor_id", 0)]
        floor.drone_occupancy_grid.set(drone.grid_x, drone.grid_y, None)

    def get_step_duration_s(self):
        if not self.floors:
            return 0.5
        cell_sizes = [
            getattr(f, "cell_size_m", 0.6)
            for f in self.floors.values()
            if getattr(f, "cell_size_m", None) and 0.05 <= getattr(f, "cell_size_m", 0.6) <= 10.0
        ]
        cell_m = (sum(cell_sizes) / len(cell_sizes)) if cell_sizes else 0.6
        return cell_m / 1.2

    def stair_transit_steps(self, floor_id, target_floor_id, entity_type):
        low_f = min(floor_id, target_floor_id)
        high_f = max(floor_id, target_floor_id)
        if high_f > low_f:
            h = sum(
                getattr(self.floors.get(f), "floor_height_m", 3.0)
                for f in range(low_f + 1, high_f + 1)
            )
        else:
            h = 0.0
        dt = max(0.05 / 1.2, self.get_step_duration_s())
        stair_time_s = h * (0.75 if entity_type == "drone" else 1.5)
        return max(1, int(round(stair_time_s / dt)))

    def get_desired_moves(self, entities, actions, entity_type):
        proposals = {}
        for entity, action in zip(entities, actions):
            if action == Action.STAY or getattr(entity, "in_stair_transit", False):
                continue

            if action is Action.USE_STAIRS:
                floor_id = getattr(entity, "floor_id", 0)
                source_node = self.stair_cluster_at(floor_id, entity.grid_x, entity.grid_y)
                if source_node is not None:
                    source_cluster = self._get_stair_cluster(source_node)
                    if source_cluster is not None and source_cluster.linked_to is not None:
                        target_floor_id = source_cluster.linked_to[0]
                        delay = self.stair_transit_steps(floor_id, target_floor_id, entity_type)
                        entity.in_stair_transit = True
                        entity.stair_steps_left = delay
                        entity.stair_target_node = source_cluster.linked_to
                        self._occupancy_grid(floor_id, entity_type).set(entity.grid_x, entity.grid_y, None)
                continue

            delta_x, delta_y = ACTION_DIRECTIONS[action]
            floor_id = getattr(entity, "floor_id", 0)
            x = entity.grid_x + delta_x
            y = entity.grid_y + delta_y

            if not self.can_move_to(x, y, floor_id):
                continue

            proposals[entity] = (floor_id, x, y)

        order = proposals
        if entity_type == "evacuee":
            # A third claimant cannot complete its move if it breaks a reciprocal swap.
            def priority(entity):
                floor_id, x, y = proposals[entity]
                occupant = self._occupancy_grid(floor_id, entity_type).get(x, y)
                swaps = proposals.get(occupant) == (entity.floor_id, entity.grid_x, entity.grid_y)
                return not swaps, not entity.smart

            order = sorted(proposals, key=priority)
        desired_moves = {}
        destinations = set()
        for entity in order:
            destination = proposals[entity]
            if destination not in destinations:
                destinations.add(destination)
                desired_moves[entity] = destination
        return desired_moves

    def _occupancy_grid(self, floor_id, entity_type):
        floor = self.floors[floor_id]
        if entity_type == "drone":
            return floor.drone_occupancy_grid
        return floor.evacuee_occupancy_grid

    def can_complete_move(self, entity, root, desired_moves, visited, entity_type):
        destination = desired_moves.get(entity)
        if destination is None:
            return False

        floor_id, x, y = destination
        occupant = self._occupancy_grid(floor_id, entity_type).get(x, y)
        if occupant is None or occupant is root:
            return True

        if occupant in visited:
            return False

        visited.add(entity)
        return self.can_complete_move(
            occupant, root, desired_moves, visited, entity_type
        )

    def resolve_moves(self, entities, desired_moves, entity_type):
        moves = {}
        for entity in entities:
            if entity in desired_moves and self.can_complete_move(
                entity, entity, desired_moves, set(), entity_type
            ):
                moves[entity] = desired_moves[entity]
        return moves

    def apply_moves(self, moves, entity_type):
        for entity in moves:
            self._occupancy_grid(
                getattr(entity, "floor_id", 0), entity_type
            ).set(entity.grid_x, entity.grid_y, None)

        for entity, (floor_id, x, y) in moves.items():
            entity.floor_id = floor_id
            entity.grid_x = x
            entity.grid_y = y
            self._occupancy_grid(floor_id, entity_type).set(x, y, entity)

    def step_evacuees(self, evacuees, actions):
        return self._step_entities(evacuees, actions, "evacuee")

    def step_drones(self, drones, actions):
        return self._step_entities(drones, actions, "drone")

    def _step_entities(self, entities, actions, entity_type):
        landing_order = sorted(entities, key=lambda entity: not entity.smart) if entity_type == "evacuee" else entities
        for entity in landing_order:
            if getattr(entity, "in_stair_transit", False):
                entity.stair_steps_left -= 1
                if entity.stair_steps_left <= 0:
                    target_node = getattr(entity, "stair_target_node", None)
                    target_cluster = self._get_stair_cluster(target_node) if target_node else None
                    if target_cluster is not None:
                        target_floor_id = target_node[0]
                        occupancy = self._occupancy_grid(target_floor_id, entity_type)
                        distances = self.floors[target_floor_id].distance_map
                        candidates = sorted(
                            target_cluster.cells,
                            key=lambda c: (
                                distances[c[1]][c[0]] if distances is not None else float("inf"),
                                abs(c[0] - entity.grid_x) + abs(c[1] - entity.grid_y),
                            )
                        )
                        landed = False
                        for cx, cy in candidates:
                            if occupancy.get(cx, cy) is None:
                                entity.floor_id = target_floor_id
                                entity.grid_x = cx
                                entity.grid_y = cy
                                entity.in_stair_transit = False
                                entity.stair_steps_left = 0
                                entity.stair_target_node = None
                                occupancy.set(cx, cy, entity)
                                landed = True
                                break
                        if not landed:
                            entity.stair_steps_left = 1
                    else:
                        entity.in_stair_transit = False

        desired_moves = self.get_desired_moves(entities, actions, entity_type)
        if entity_type == "evacuee" and self.door_flow is not None:
            moves = self.door_flow.limit(
                entities,
                desired_moves,
                lambda granted: self.resolve_moves(entities, granted, entity_type),
            )
        else:
            moves = self.resolve_moves(entities, desired_moves, entity_type)
        self.apply_moves(moves, entity_type)
        if entity_type == "evacuee" and self.door_flow is not None:
            self.door_flow.record_moves(moves)
        return moves
