import unittest

from grids.cluster import ClusterType
from grids.map_grid import Map_Grid
from grids.sparse_grid import SparseClusterGrid, SparseGrid
from map.cell import CellType


class SparseGridTest(unittest.TestCase):
    def test_setting_default_value_removes_the_cell(self):
        grid = SparseGrid()
        grid.add_wall(3, -4)
        self.assertFalse(grid.is_empty())
        grid.set(3, -4, CellType.EMPTY)
        self.assertTrue(grid.is_empty())
        grid.add_exit(1, 1)
        grid.clear_cell(1, 1)
        self.assertEqual(grid.get(1, 1), CellType.EMPTY)
        self.assertTrue(grid.is_empty())

    def test_exits_are_grouped_into_connected_components(self):
        grid = SparseGrid()
        for x in (0, 1, 2):
            grid.add_exit(x, 0)
        grid.add_exit(10, 5)
        grid.add_exit(10, 6)
        grid.add_exit(-3, -3)
        components = sorted(sorted(component) for component in grid.exits)
        self.assertEqual(components, [[(-3, -3)], [(0, 0), (1, 0), (2, 0)], [(10, 5), (10, 6)]])

    def test_diagonal_exits_are_separate(self):
        grid = SparseGrid()
        grid.add_exit(0, 0)
        grid.add_exit(1, 1)
        self.assertEqual(len(grid.exits), 2)

    def test_copy_is_independent(self):
        grid = SparseGrid()
        grid.add_wall(0, 0)
        grid.cell_size_m = 0.4
        copied = grid.copy()
        copied.add_wall(5, 5)
        self.assertEqual(grid.get(5, 5), CellType.EMPTY)
        self.assertEqual(copied.cell_size_m, 0.4)

    def test_sparse_dict_round_trip(self):
        grid = SparseGrid()
        grid.add_wall(-7, 2)
        grid.add_stairs(4, 4)
        grid.add_evacuee(0, -1)
        restored = SparseGrid.from_sparse_dict(grid.to_sparse_dict())
        self.assertEqual(sorted(restored.iter_cells()), sorted(grid.iter_cells()))

    def test_from_sparse_dict_drops_default_cells(self):
        restored = SparseGrid.from_sparse_dict({"0,0": 0, "1,0": 1})
        self.assertEqual(list(restored.iter_cells()), [(1, 0, CellType.WALL)])

    def test_from_map_grid_applies_offset_and_skips_empty(self):
        source = Map_Grid(3, 2, CellType.EMPTY)
        source.set(0, 0, CellType.WALL)
        source.set(2, 1, CellType.EXIT)
        grid = SparseGrid.from_map_grid(source, offset_x=-10, offset_y=4)
        self.assertEqual(
            sorted(grid.iter_cells()),
            [(-10, 4, CellType.WALL), (-8, 5, CellType.EXIT)],
        )

    def test_compile_then_reimport_restores_coordinates(self):
        grid = SparseGrid()
        grid.add_wall(-5, -5)
        grid.add_exit(3, 7)
        compiled, origin = grid.compile_to_map_grid(padding=1)
        restored = SparseGrid.from_map_grid(compiled, *origin)
        self.assertEqual(sorted(restored.iter_cells()), sorted(grid.iter_cells()))


class SparseClusterGridTest(unittest.TestCase):
    def test_exit_and_stair_sectors_become_clusters(self):
        grid = SparseGrid()
        for y in (0, 1, 2):
            grid.add_exit(-2, y)
        grid.add_exit(8, 0)
        grid.add_stairs(4, 4)
        grid.add_stairs(5, 4)
        clusters = SparseClusterGrid(grid)

        exits = [c for c in clusters.clusters if c.type is ClusterType.EXIT]
        stairs = [c for c in clusters.clusters if c.type is ClusterType.STAIRS]
        self.assertEqual(len(exits), 2)
        self.assertEqual(len(stairs), 1)
        self.assertEqual(clusters.doorway_count, 2)
        self.assertEqual(sorted(c.width for c in exits), [1, 3])
        self.assertIsNone(stairs[0].doorway_id)

    def test_cell_lookup_and_centroid(self):
        grid = SparseGrid()
        grid.add_exit(0, 0)
        grid.add_exit(2, 0)
        grid.add_exit(1, 0)
        clusters = SparseClusterGrid(grid)
        cluster_id = clusters.get(0, 0)
        self.assertEqual(clusters.get(2, 0), cluster_id)
        self.assertIsNone(clusters.get(5, 5))
        self.assertEqual(clusters.clusters[cluster_id].get_centroid()[1], 0)

    def test_empty_grid_has_no_clusters(self):
        clusters = SparseClusterGrid(SparseGrid())
        self.assertEqual(clusters.clusters, [])
        self.assertEqual(clusters.doorway_count, 0)


if __name__ == "__main__":
    unittest.main()
