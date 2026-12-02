import unittest

from controls.action import Action
from grids.map_grid import Map_Grid
from map.cell import CellType
from simulation import Simulation


def corridor(width, people, exits):
    grid = Map_Grid(width, 3, CellType.WALL)
    for x in range(width):
        grid.set(x, 1, CellType.EMPTY)
    for x in exits:
        grid.set(x, 1, CellType.EXIT)
    for x in people:
        grid.set(x, 1, CellType.EVACUEE)
    simulation = Simulation(evacuee_seed=0)
    simulation.grid_world.add_floor_from_map(grid)
    simulation.prepare()
    return simulation


class SimulationMetricsTest(unittest.TestCase):
    def test_reset_counts_initial_evacuees_and_exits(self):
        simulation = corridor(10, [3, 6], exits=[0, 9])
        metrics = simulation.metrics
        self.assertEqual(metrics.initial_evacuee_count, 2)
        self.assertEqual(metrics.floor_initial_counts, {0: 2})
        self.assertEqual(len(metrics.exit_counts), 2)
        self.assertTrue(all(count == 0 for count in metrics.exit_counts.values()))

    def test_escape_is_counted_at_the_exit_it_used(self):
        simulation = corridor(10, [1], exits=[0])
        simulation.step([Action.LEFT])
        metrics = simulation.metrics
        self.assertEqual(simulation.evacuees, [])
        self.assertEqual(metrics.evacuated_count, 1)
        self.assertEqual(sum(metrics.exit_counts.values()), 1)
        self.assertEqual(metrics.history[-1]["remaining"], 0)
        self.assertEqual(metrics.history[-1]["evacuated"], 1)

    def test_walking_and_waiting_steps(self):
        simulation = corridor(12, [5], exits=[0])
        simulation.step([Action.STAY])
        simulation.step([Action.STAY])
        simulation.step([Action.RIGHT])
        metrics = simulation.metrics
        self.assertEqual(metrics.waiting_steps, 1)
        self.assertEqual(metrics.walking_steps, 1)
        kpis = metrics.get_summary_kpis(simulation)
        self.assertEqual(kpis["efficiency_val"], "50% Walking")
        self.assertEqual(kpis["total_steps"], 3)

    def test_time_advances_by_step_duration(self):
        simulation = corridor(12, [5], exits=[0])
        for _ in range(4):
            simulation.step([Action.STAY])
        metrics = simulation.metrics
        self.assertAlmostEqual(metrics.physical_time_s, 4 * simulation.get_step_duration_s())
        self.assertEqual([row["step"] for row in metrics.history], [1, 2, 3, 4])

    def test_hud_progress_after_half_escape(self):
        simulation = corridor(12, [1, 8], exits=[0])
        simulation.step([Action.LEFT, Action.STAY])
        hud = simulation.metrics.get_live_hud_data(simulation)
        self.assertEqual(hud["progress_str"], "50%")
        self.assertEqual(hud["remaining_str"], "1 / 2")
        self.assertEqual(hud["bottlenecks_str"], "None")

    def test_summary_without_drones(self):
        simulation = corridor(8, [4], exits=[0])
        kpis = simulation.metrics.get_summary_kpis(simulation)
        self.assertEqual(kpis["drone_impact_val"], "No guide agents used")
        self.assertEqual(kpis["evacuated_str"], "0 / 1 (0%)")
        self.assertEqual(kpis["efficiency_val"], "100% Walking")

    def test_update_does_nothing_before_start(self):
        simulation = corridor(8, [4], exits=[0])
        simulation.metrics.update(simulation)
        self.assertEqual(simulation.metrics.history, [])
        self.assertEqual(simulation.metrics.physical_time_s, 0.0)


if __name__ == "__main__":
    unittest.main()
