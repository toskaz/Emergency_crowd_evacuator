import unittest

from flow_maps import simulation_from_rows

from controls.action import Action
from controls.drone_astar import AStarDroneController
from controls.evacuee_rl import QLearningFollowController
from controls.global_coordinator import GlobalCoordinator
from map.cell import CellType


class EvacueeExitCommitmentTest(unittest.TestCase):
    def test_newly_visible_exit_does_not_reverse_route(self):
        simulation = simulation_from_rows([
            "####################",
            "#..................#",
            "#.......#.........##",
            "#....#...........#.#",
            "#..#.............###",
            "#...#..............#",
            "E.......#......#...#",
            "#.##.#....#......#.E",
            "#.##...#.#....#.##.#",
            "#.....#..#......#..#",
            "#.......#..#.......#",
            "#......#...........#",
            "####################",
        ])
        world = simulation.grid_world
        world.set_map_cell(0, 11, 4, CellType.EVACUEE)
        simulation.prepare()
        person = simulation.evacuees[0]
        coordinator = GlobalCoordinator(world)
        controller = AStarDroneController()
        follower = QLearningFollowController()
        right_exit = (0, world.active_floor.cluster_grid.get(19, 7))

        coordinator.observe_evacuees(simulation)
        self.assertEqual(coordinator.evacuee_route(person)[-1], right_exit)
        simulation.step([Action.DOWN])  # The left exit first becomes visible on this row.
        coordinator.observe_evacuees(simulation)
        self.assertEqual(coordinator.evacuee_route(person)[-1], right_exit)

        def route_actions(routes, agents):
            return controller.get_actions(simulation, routes, agents=agents, assigned_only=True)

        for _ in range(60):
            if not simulation.evacuees:
                break
            simulation.step(follower.get_actions(
                simulation, coordinator=coordinator, route_actions=route_actions
            ))
        self.assertEqual(simulation.evacuated_count, 1)
        self.assertEqual((person.grid_x, person.grid_y), (19, 7))

    def test_blocked_route_keeps_exit_if_a_detour_exists(self):
        for bypass in (True, False):
            with self.subTest(bypass=bypass):
                rows = ["#" * 40 for _ in range(8)]
                rows[6] = "E" + "." * 38 + "E"
                if bypass:
                    rows[1] = "#" * 20 + "." * 17 + "#" * 3
                    for y in range(2, 6):
                        rows[y] = "#" * 20 + "." + "#" * 15 + "." + "#" * 3
                simulation = simulation_from_rows(rows)
                world = simulation.grid_world
                world.set_map_cell(0, 26, 6, CellType.EVACUEE)
                simulation.prepare()
                person = simulation.evacuees[0]
                coordinator = GlobalCoordinator(world)
                clusters = world.active_floor.cluster_grid
                left_exit = (0, clusters.get(0, 6))
                right_exit = (0, clusters.get(39, 6))
                blocked_node = (0, clusters.get(30, 6))

                coordinator.observe_evacuees(simulation)
                initial = coordinator.evacuee_route(person)
                self.assertEqual(initial[-1], right_exit)
                self.assertIn(blocked_node, initial)

                self.assertTrue(world.set_temporary_wall(0, 30, 6, True))
                coordinator.observe_evacuees(simulation)
                rerouted = coordinator.evacuee_route(person)
                self.assertNotIn(blocked_node, rerouted)
                self.assertEqual(rerouted[-1], right_exit if bypass else left_exit)
