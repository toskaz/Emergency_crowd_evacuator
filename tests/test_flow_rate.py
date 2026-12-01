import random
import unittest

from flow_maps import (
    CORRIDOR,
    DOOR_ROOM,
    ONE_CELL_EXIT,
    WIDE_EXIT,
    map_from_rows,
    place_drone,
    place_people,
    simulation_from_rows,
    walk_to_exit,
)

import compare_flow_rate
from controls.flow_forecast import FlowForecast, door_timeline
from controls.action import Action
from controls.global_coordinator import GlobalCoordinator
from grids.cluster import ClusterType
from grids.cluster_grid import ClusterGrid
from grids.door_flow import DoorFlow
from map.cell import CellType
from utils import config


SETTINGS = (
    "door_flow_enabled",
    "door_reroute_enabled",
    "reroute_min_gain",
    "min_ticks_between_reroutes",
)


class ConfigTestCase(unittest.TestCase):
    def setUp(self):
        self.saved = {name: getattr(config, name) for name in SETTINGS}

    def tearDown(self):
        for name, value in self.saved.items():
            setattr(config, name, value)


def doorways_of(rows):
    simulation = simulation_from_rows(rows)
    return DoorFlow(simulation.grid_world).doorways


class DoorwayWidthTest(unittest.TestCase):
    def test_through_doors_are_detected_up_to_three_cells_wide(self):
        for width in range(1, 5):
            with self.subTest(width=width):
                rows = (
                    ["##############"] + ["#.....#......#"] * 2
                    + ["#............#"] * width + ["#.....#......#"] * 2
                    + ["##############"]
                )
                doors = [doorway for doorway in doorways_of(rows) if doorway.kind == "door"]
                self.assertEqual(
                    [(doorway.width, doorway.capacity) for doorway in doors],
                    [(width, width)] if width <= 3 else [],
                )

    def test_three_sided_dead_end_is_ordinary_walkable_space(self):
        for width in range(1, 4):
            pocket_row = "#" * 4 + "." * width + "#" * (7 - width)
            rows = ["#" * 11] + ["#.........#"] * 4 + [pocket_row] * 4 + ["#" * 11]
            for rotation in range(4):
                with self.subTest(width=width, rotation=rotation):
                    clusters = ClusterGrid(map_from_rows(rows))
                    self.assertEqual({cluster.type for cluster in clusters.clusters}, {ClusterType.NORMAL})
                    self.assertEqual(sum(len(cluster.cells) for cluster in clusters.clusters), 36 + 4 * width)
                rows = ["".join(column) for column in zip(*reversed(rows))]

    def test_corridor_is_one_doorway_with_its_width(self):
        corridor = max(doorways_of(CORRIDOR), key=lambda doorway: len(doorway.cells))
        self.assertEqual(corridor.kind, "door")
        self.assertEqual(corridor.width, 3)
        self.assertEqual(len(corridor.cells), 15)
        self.assertGreater(len(corridor.cluster_ids), 1)

    def test_exit_width_is_its_long_side(self):
        exits = [doorway for doorway in doorways_of(WIDE_EXIT) if doorway.kind == "exit"]
        self.assertEqual([doorway.width for doorway in exits], [3])


class DoorPassageTest(ConfigTestCase):
    def crowd(self, rows, cells):
        simulation = simulation_from_rows(rows)
        place_people(simulation, cells)
        return simulation

    def test_inner_door_is_not_limited(self):
        simulation = self.crowd(DOOR_ROOM, [(x, y) for x in range(1, 6) for y in range(1, 7)][:20])
        for _ in range(25):
            walk_to_exit(simulation, max_steps=1)
        door = next(d for d in simulation.grid_world.door_flow.doorways if d.kind == "door")
        self.assertEqual(door.passed, 20)

    def test_all_three_exit_lanes_can_depart_on_the_first_tick(self):
        simulation = self.crowd(WIDE_EXIT, [(8, 1), (8, 2), (8, 3)])
        simulation.step([Action.RIGHT] * 3)
        exit_doorway = simulation.grid_world.door_flow.doorway_at(0, 9, 2)
        self.assertEqual(simulation.evacuated_count, 3)
        self.assertEqual(exit_doorway.passed, 3)
        self.assertEqual(exit_doorway.queue, 0)

    def test_flow_tracking_does_not_change_departure_times(self):
        cells = [(x, y) for x in range(1, 6) for y in range(1, 7)][:20]
        config.door_flow_enabled = False
        untracked = walk_to_exit(self.crowd(DOOR_ROOM, cells))
        config.door_flow_enabled = True
        tracked = walk_to_exit(self.crowd(DOOR_ROOM, cells))
        self.assertEqual(len(untracked), 20)
        self.assertEqual(tracked, untracked)

    def test_one_cell_exit_allows_departures_on_consecutive_ticks(self):
        simulation = self.crowd(ONE_CELL_EXIT, [(7, 2), (8, 2)])
        self.assertEqual(walk_to_exit(simulation), [1, 2])

    def test_disabled_flow_changes_nothing(self):
        config.door_flow_enabled = False
        simulation = self.crowd(DOOR_ROOM, [(1, 1), (2, 2)])
        walk_to_exit(simulation)
        self.assertIsNone(simulation.grid_world.door_flow)
        self.assertEqual(simulation.evacuated_count, 2)


class TimelineTest(unittest.TestCase):
    def test_worked_example(self):
        timeline = door_timeline([("A", 100, 20), ("B", 104, 15)], 1.2)
        (_, _, a_start, a_end), (_, b_arrival, b_start, b_end) = timeline
        self.assertEqual(a_start, 100)
        self.assertAlmostEqual(a_end, 116.67, places=2)
        self.assertAlmostEqual(b_start - b_arrival, 12.67, places=2)
        self.assertAlmostEqual(b_end, 129.17, places=2)

    def test_group_of_twenty_through_two_cell_door(self):
        timeline = door_timeline([("A", 0, 20)], 2.0)
        self.assertEqual(timeline[0][3], 10)


class LiveQueueForecastTest(ConfigTestCase):
    def test_exit_forecast_uses_observed_flow_and_excludes_own_followers_from_wait(self):
        config.door_flow_enabled = True
        simulation = simulation_from_rows(ONE_CELL_EXIT)
        place_people(simulation, [(8, 2), (8, 3)])
        own_drone = place_drone(simulation, 6, 2)
        other_drone = place_drone(simulation, 6, 3)
        own_person, other_person = simulation.evacuees
        simulation.drone_followers = {own_person: own_drone}
        for _ in range(10):
            simulation.step([Action.STAY, Action.STAY])

        flow = simulation.grid_world.door_flow
        doorway = flow.doorway_at(0, 9, 2)
        forecast = FlowForecast(simulation.grid_world)
        forecast.observe(simulation)
        self.assertEqual(flow.forecast_doorway(doorway).queue, 1)
        self.assertEqual(doorway.capacity, 1.0)
        capacity = flow.forecast_doorway(doorway).effective_capacity()
        self.assertLess(capacity, doorway.capacity)
        self.assertAlmostEqual(forecast.pass_ticks(doorway, 1), 1 / capacity)
        self.assertAlmostEqual(forecast.wait_at(doorway, forecast.tick, own_drone), 0)

        simulation.drone_followers[other_person] = other_drone
        simulation.step([Action.STAY, Action.STAY])
        forecast.observe(simulation)
        self.assertEqual(flow.forecast_doorway(doorway).queue, 2)
        self.assertAlmostEqual(
            forecast.wait_at(doorway, forecast.tick, own_drone), forecast.pass_ticks(doorway, 1)
        )


class InitialFlowEstimateTest(ConfigTestCase):
    def test_starting_crowd_changes_planned_exit_before_first_tick(self):
        config.door_flow_enabled = True
        config.door_reroute_enabled = True
        config.reroute_min_gain = 3
        simulation = compare_flow_rate.two_exit_simulation(random.Random(1000))
        coordinator = GlobalCoordinator(simulation.grid_world)
        starting_crowd = simulation.evacuees[:]
        simulation.evacuees.clear()
        routes = coordinator.plan_initial_routes(simulation.drones)
        empty_routes = routes.copy()
        coordinator.plan_initial_flow_routes(simulation)
        self.assertEqual(routes, empty_routes)

        simulation.evacuees[:] = starting_crowd
        before = coordinator.forecast_initial_flow(simulation)
        coordinator.plan_initial_flow_routes(simulation)
        after = coordinator.forecast_initial_flow(simulation)

        self.assertTrue(any(routes[drone][-1] != route[-1] for drone, route in empty_routes.items()))
        self.assertLess(after.clearance_seconds, before.clearance_seconds)
        self.assertFalse(simulation.started)
        self.assertEqual(simulation.step_count, 0)
        self.assertIsNone(simulation.grid_world.flow_forecast)

    def test_preview_matches_live_forecast_for_same_groups_and_routes(self):
        config.door_flow_enabled = True
        simulation = compare_flow_rate.two_exit_simulation(random.Random(1000))
        world = simulation.grid_world
        coordinator = GlobalCoordinator(world)
        routes = coordinator.plan_initial_routes(simulation.drones)
        self.assertEqual(len({route[-1] for route in routes.values()}), 1)

        estimate = coordinator.forecast_initial_flow(simulation)

        self.assertEqual(estimate.people_covered, 35)
        self.assertEqual(estimate.total_people, 35)
        self.assertFalse(simulation.started)
        self.assertEqual(simulation.step_count, 0)
        self.assertIsNone(world.flow_forecast)
        self.assertEqual(simulation.drone_followers, {})

        by_id = {drone.drone_id: drone for drone in simulation.drones}
        simulation.drone_followers = {
            person: by_id[person.assigned_drone_id] for person in simulation.evacuees
        }
        live = FlowForecast(world)
        live.rebuild(simulation, routes)
        finish = max(live.finish_time(drone, route) for drone, route in routes.items())
        self.assertGreater(finish, max(live.pass_ticks(
            world.door_flow.doorway_of_node(route[-1]), live.group_size(drone)
        ) for drone, route in routes.items()))
        self.assertAlmostEqual(estimate.clearance_seconds, finish * simulation.get_step_duration_s())
        self.assertAlmostEqual(estimate.people_per_second, 35 / estimate.clearance_seconds)

    def test_preview_counts_only_groups_with_planned_routes(self):
        config.door_flow_enabled = True
        simulation = simulation_from_rows(["##########", "#..#.....E", "##########"])
        floor = simulation.grid_world.active_floor
        floor.map_grid.set(1, 1, CellType.EVACUEE)
        floor.map_grid.set(5, 1, CellType.DRONE)
        floor.map_grid.set(6, 1, CellType.EVACUEE)
        simulation.prepare()
        coordinator = GlobalCoordinator(simulation.grid_world)
        routes = coordinator.plan_initial_routes(simulation.drones)

        estimate = coordinator.forecast_initial_flow(simulation)
        self.assertEqual((estimate.people_covered, estimate.total_people), (1, 2))

        routes.clear()
        estimate = coordinator.forecast_initial_flow(simulation)
        self.assertEqual((estimate.people_covered, estimate.total_people), (0, 2))


class RerouteTest(ConfigTestCase):
    def test_second_group_goes_round_to_the_other_exit(self):
        seeds = range(1000, 1005)
        flow_only = [compare_flow_rate.run(compare_flow_rate.two_exit_simulation, seed, True, False) for seed in seeds]
        rerouted = [compare_flow_rate.run(compare_flow_rate.two_exit_simulation, seed, True, True) for seed in seeds]
        self.assertTrue(all(result[4] >= 1 for result in rerouted))
        self.assertTrue(all(len(result[1]) == result[0] for result in rerouted))
        self.assertLess(
            sum(max(result[1]) for result in rerouted),
            sum(max(result[1]) for result in flow_only),
        )

    def test_no_reroute_when_the_gain_is_too_small(self):
        config.reroute_min_gain = 10000
        result = compare_flow_rate.run(compare_flow_rate.two_exit_simulation, 1000, True, True)
        self.assertEqual(result[4], 0)

    def test_drone_does_not_switch_twice_in_a_row(self):
        config.reroute_min_gain = 0
        random.seed(0)
        simulation = compare_flow_rate.two_exit_simulation(random.Random(1000))
        from controls.drone_astar import AStarDroneController
        from controls.evacuee_rl import QLearningFollowController
        from controls.flow_forecast import FlowRerouter
        from controls.global_coordinator import GlobalCoordinator

        evacuees = QLearningFollowController()
        evacuees.load(config.q_table_path)
        drones = AStarDroneController()
        coordinator = GlobalCoordinator(simulation.grid_world)
        routes = coordinator.plan_initial_routes(simulation.drones)
        rerouter = FlowRerouter(coordinator)
        for _ in range(150):
            if not simulation.evacuees:
                break
            rerouter.step(simulation, routes, drones)
            simulation.step(evacuees.get_actions(simulation), drones.get_actions(simulation, routes))
        by_drone = {}
        for reroute in rerouter.reroutes:
            by_drone.setdefault(reroute["drone"], []).append(reroute["step"])
        for steps in by_drone.values():
            for earlier, later in zip(steps, steps[1:]):
                self.assertGreaterEqual(later - earlier, config.min_ticks_between_reroutes)


if __name__ == "__main__":
    unittest.main()
