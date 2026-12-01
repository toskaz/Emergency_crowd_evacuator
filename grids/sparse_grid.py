from collections import deque

from grids.cluster import Cluster, ClusterType, StairCluster
from grids.map_grid import Map_Grid
from map.cell import CellType


class SparseGrid:
    """Infinite 2D grid backed by a sparse dictionary keyed by 'x,y' coordinates."""

    is_sparse = True

    def __init__(self, default=CellType.EMPTY):
        self.default = default
        self.cells: dict[str, CellType] = {}

    @staticmethod
    def _key(x: int, y: int) -> str:
        return f"{int(x)},{int(y)}"

    @staticmethod
    def _parse_key(key: str) -> tuple[int, int]:
        x_str, y_str = key.split(",", 1)
        return int(x_str), int(y_str)

    def in_bounds(self, x, y) -> bool:
        return True

    def get(self, x, y):
        return self.cells.get(self._key(x, y), self.default)

    def set(self, x, y, value):
        key = self._key(x, y)
        if value is None or value == self.default:
            self.cells.pop(key, None)
        else:
            self.cells[key] = value

    def add_wall(self, x, y):
        self.set(x, y, CellType.WALL)

    def add_exit(self, x, y):
        self.set(x, y, CellType.EXIT)

    def add_evacuee(self, x, y):
        self.set(x, y, CellType.EVACUEE)

    def add_drone(self, x, y):
        self.set(x, y, CellType.DRONE)

    def add_stairs(self, x, y):
        self.set(x, y, CellType.STAIRS)

    def clear_cell(self, x, y):
        self.set(x, y, self.default)

    def clear(self):
        self.cells.clear()

    def is_empty(self) -> bool:
        return len(self.cells) == 0

    def iter_cells(self):
        for key, value in self.cells.items():
            x, y = self._parse_key(key)
            yield x, y, value

    def get_bounding_box(self) -> tuple[int, int, int, int] | None:
        """Return (min_x, max_x, min_y, max_y) across all non-empty cells, or None if empty."""
        if not self.cells:
            return None

        min_x = None
        max_x = None
        min_y = None
        max_y = None

        for x, y, value in self.iter_cells():
            if value is None or value == self.default:
                continue
            if min_x is None:
                min_x = max_x = x
                min_y = max_y = y
            else:
                if x < min_x:
                    min_x = x
                elif x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                elif y > max_y:
                    max_y = y

        if min_x is None:
            return None
        return min_x, max_x, min_y, max_y

    def compile_to_map_grid(
        self, padding: int = 2, fallback_size: tuple[int, int] = (10, 10)
    ) -> tuple[Map_Grid, tuple[int, int]]:
        """Compile sparse cells into a finite rectangular Map_Grid with padding.

        Returns (compiled_map_grid, (bound_min_x, bound_min_y)).
        """
        bounds = self.get_bounding_box()
        if bounds is None:
            fallback_w, fallback_h = fallback_size
            compiled = Map_Grid(fallback_w, fallback_h, CellType.EMPTY)
            origin = (0, 0)
        else:
            min_x, max_x, min_y, max_y = bounds
            bound_min_x = min_x - padding
            bound_max_x = max_x + padding
            bound_min_y = min_y - padding
            bound_max_y = max_y + padding
            width = bound_max_x - bound_min_x + 1
            height = bound_max_y - bound_min_y + 1
            compiled = Map_Grid(width, height, CellType.EMPTY)
            for x, y, value in self.iter_cells():
                compiled.set(x - bound_min_x, y - bound_min_y, value)
            origin = (bound_min_x, bound_min_y)

        for attr in ("cell_size_m", "floor_height_m", "plan_reference", "reference_image"):
            if hasattr(self, attr):
                setattr(compiled, attr, getattr(self, attr))

        return compiled, origin

    @property
    def exits(self):
        exits = []
        seen = set()
        exit_coords = {
            (x, y) for x, y, value in self.iter_cells() if value == CellType.EXIT
        }
        for coord in sorted(exit_coords, key=lambda c: (c[1], c[0])):
            if coord in seen:
                continue
            component = []
            queue = deque([coord])
            seen.add(coord)
            while queue:
                cx, cy = queue.popleft()
                component.append((cx, cy))
                for neighbor in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if neighbor in exit_coords and neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            exits.append(component)
        return exits

    def copy(self):
        copied = SparseGrid(self.default)
        copied.cells = self.cells.copy()
        for attr in (
            "cell_size_m",
            "floor_height_m",
            "plan_reference",
            "reference_image",
            "plan_origin",
            "plan_grid_size",
        ):
            if hasattr(self, attr):
                setattr(copied, attr, getattr(self, attr))
        return copied

    def to_sparse_dict(self) -> dict[str, int]:
        return {key: int(value) for key, value in self.cells.items()}

    @classmethod
    def from_sparse_dict(cls, raw_cells: dict, default=CellType.EMPTY):
        grid = cls(default=default)
        for key, value in raw_cells.items():
            x, y = cls._parse_key(key)
            cell_type = CellType(value)
            if cell_type != default:
                grid.set(x, y, cell_type)
        return grid

    @classmethod
    def from_map_grid(cls, map_grid: Map_Grid, offset_x: int = 0, offset_y: int = 0):
        grid = cls(CellType.EMPTY)
        for y in range(map_grid.height):
            for x in range(map_grid.width):
                value = map_grid.get(x, y)
                if value is not None and value != CellType.EMPTY:
                    grid.set(x + offset_x, y + offset_y, value)
        for attr in ("cell_size_m", "floor_height_m", "plan_reference", "reference_image"):
            if hasattr(map_grid, attr):
                setattr(grid, attr, getattr(map_grid, attr))
        if getattr(map_grid, "plan_reference", None) is not None or getattr(map_grid, "reference_image", None) is not None:
            grid.plan_origin = (offset_x, offset_y)
            grid.plan_grid_size = (map_grid.width, map_grid.height)
        return grid


class SparseClusterGrid:
    """Lightweight cluster container for exit and stair sectors in infinite editor space."""

    def __init__(self, sparse_grid: SparseGrid):
        self.clusters = []
        self.adjacent_cluster_pairs = set()
        self.doorway_count = 0
        self._cell_to_cluster: dict[tuple[int, int], int] = {}
        self._build(sparse_grid)

    def _build(self, sparse_grid: SparseGrid):
        exit_coords = set()
        stair_coords = set()
        for x, y, value in sparse_grid.iter_cells():
            if value == CellType.EXIT:
                exit_coords.add((x, y))
            elif value == CellType.STAIRS:
                stair_coords.add((x, y))

        self._extract_components(exit_coords, ClusterType.EXIT)
        self._extract_components(stair_coords, ClusterType.STAIRS)
        for cluster in self.clusters:
            cluster.calculate_centroid()

    def _extract_components(self, coords: set[tuple[int, int]], cluster_type: ClusterType):
        seen = set()
        for seed in sorted(coords, key=lambda c: (c[1], c[0])):
            if seed in seen:
                continue
            cluster_id = len(self.clusters)
            cluster = StairCluster(type=cluster_type) if cluster_type is ClusterType.STAIRS else Cluster(type=cluster_type)
            self.clusters.append(cluster)

            queue = deque([seed])
            seen.add(seed)
            while queue:
                cx, cy = queue.popleft()
                self._cell_to_cluster[(cx, cy)] = cluster_id
                cluster.cells.append((cx, cy))
                for neighbor in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if neighbor in coords and neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)

            if cluster_type is ClusterType.EXIT and cluster.cells:
                cluster.doorway_id = self.doorway_count
                self.doorway_count += 1
                cluster.width = max(
                    max(x for x, _ in cluster.cells) - min(x for x, _ in cluster.cells) + 1,
                    max(y for _, y in cluster.cells) - min(y for _, y in cluster.cells) + 1,
                )

    def in_bounds(self, x, y) -> bool:
        return True

    def get(self, x, y):
        return self._cell_to_cluster.get((int(x), int(y)))
