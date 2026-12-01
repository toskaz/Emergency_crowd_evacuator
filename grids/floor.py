import logging

from grids.cluster_grid import ClusterGrid
from grids.grid import Grid
from grids.map_grid import Map_Grid
from grids.sparse_grid import SparseClusterGrid, SparseGrid
from map.cell import CellType


logger = logging.getLogger(__name__)


class Floor:
    def __init__(self, floor_id, map_grid, floor_height_m=3.0):
        self.id = floor_id
        self.cell_size_m = getattr(map_grid, "cell_size_m", 0.6)
        self.floor_height_m = float(floor_height_m)
        self.plan_reference = getattr(map_grid, "plan_reference", None)
        self.reference_image = getattr(map_grid, "reference_image", None)
        self.reference_surface = None
        self.view_drawing_size = None
        self.view_camera_offset_x = None
        self.view_camera_offset_y = None
        self.crop_origin = (0, 0)

        if getattr(map_grid, "is_sparse", False):
            self.editor_grid = map_grid
            self.plan_origin = getattr(map_grid, "plan_origin", (0, 0))
            self.plan_grid_size = getattr(map_grid, "plan_grid_size", (0, 0))
            self.map_grid = Map_Grid(10, 10, CellType.EMPTY)
            self.wall_and_exit_grid = Grid(10, 10, CellType.EMPTY)
            self.simulation_grid = Grid(10, 10, CellType.EMPTY)
            self.temporary_wall_grid = Grid(10, 10, False)
            self.evacuee_occupancy_grid = Grid(10, 10, None)
            self.drone_occupancy_grid = Grid(10, 10, None)
            self.heatmap_grid = Grid(10, 10, 0)
            self.drone_assignment_grid = Grid(10, 10, None)
            self.distance_map = None
            self.rebuild_editor_clusters()
        else:
            self.map_grid = map_grid
            self.editor_grid = SparseGrid.from_map_grid(map_grid, offset_x=0, offset_y=0)
            self.plan_origin = getattr(map_grid, "plan_origin", (0, 0))
            self.plan_grid_size = getattr(
                map_grid, "plan_grid_size", (map_grid.width, map_grid.height)
            )
            self.evacuee_occupancy_grid = Grid(map_grid.width, map_grid.height, None)
            self.drone_occupancy_grid = Grid(map_grid.width, map_grid.height, None)
            self.temporary_wall_grid = None
            self.rebuild_map_data()

    def rebuild_editor_clusters(self):
        self.cluster_grid = SparseClusterGrid(self.editor_grid)
        self.distance_map = None

    def compile_from_editor(self, padding=2, fallback_size=(10, 10)):
        compiled_grid, origin = self.editor_grid.compile_to_map_grid(
            padding=padding, fallback_size=fallback_size
        )
        self.map_grid = compiled_grid
        self.crop_origin = origin
        self.evacuee_occupancy_grid = Grid(compiled_grid.width, compiled_grid.height, None)
        self.drone_occupancy_grid = Grid(compiled_grid.width, compiled_grid.height, None)
        self.temporary_wall_grid = Grid(compiled_grid.width, compiled_grid.height, False)
        self.rebuild_map_data()
        return origin

    def restore_to_editor(self):
        self.temporary_wall_grid = Grid(10, 10, False)
        self.rebuild_editor_clusters()

    def rebuild_map_data(self):
        self.wall_and_exit_grid = Grid(
            self.map_grid.width, self.map_grid.height, CellType.EMPTY
        )
        for y in range(self.map_grid.height):
            for x in range(self.map_grid.width):
                cell_type = self.map_grid.get(x, y)
                if cell_type in (CellType.WALL, CellType.EXIT, CellType.STAIRS):
                    self.wall_and_exit_grid.set(x, y, cell_type)

        self.simulation_grid = self.wall_and_exit_grid.copy()
        if (
            not hasattr(self, "temporary_wall_grid")
            or self.temporary_wall_grid is None
            or self.temporary_wall_grid.width != self.map_grid.width
            or self.temporary_wall_grid.height != self.map_grid.height
        ):
            self.temporary_wall_grid = Grid(
                self.map_grid.width, self.map_grid.height, False
            )
        self.cluster_grid = ClusterGrid(self.map_grid)
        logger.debug("Clusters generated for floor %d", self.id + 1)
        self.distance_map = None
        self.heatmap_grid = Grid(
            self.map_grid.width, self.map_grid.height, 0
        )
        self.drone_assignment_grid = Grid(
            self.map_grid.width, self.map_grid.height, None
        )
