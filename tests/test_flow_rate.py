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
from controls.flow_forecast import FlowForecast, FlowRerouter, door_timeline
from controls.action import Action
from controls.global_coordinator import GlobalCoordinator
from controls.initial_flow import _schedule_doorways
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
    def test_routing_wait_uses_nominal_capacity_and_excludes_own_followers(self):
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
            forecast.wait_at(doorway, forecast.tick, own_drone), 1 / doorway.capacity
        )


class InitialFlowEstimateTest(ConfigTestCase):
    def test_starting_in_a_doorway_still_allows_the_quieter_exit(self):
        config.door_flow_enabled = True
        config.door_reroute_enabled = True
        simulation = simulation_from_rows(compare_flow_rate.TWO_EXITS)
        guide = place_drone(simulation, 5, 6)
        other = place_drone(simulation, 5, 10)
        crowded_room = [(x, y) for x in range(1, 13) for y in range(8, 13) if (x, y) != (5, 10)]
        place_people(simulation, [(5, 5), *crowded_room])
        guide.drone_id, other.drone_id = 0, 1
        simulation.evacuees[0].assigned_drone_id = guide.drone_id
        for person in simulation.evacuees[1:]:
            person.assigned_drone_id = other.drone_id
        simulation.reset_door_flow()
        world = simulation.grid_world
        coordinator = GlobalCoordinator(world)
        routes = coordinator.plan_initial_routes(simulation.drones)
        original_exit = routes[guide][-1]
        self.assertEqual(routes[other][-1], original_exit)
        self.assertEqual(world.door_flow.doorway_of_node(routes[guide][0]).kind, "door")

        coordinator.plan_initial_flow_routes(simulation)

        self.assertNotEqual(routes[guide][-1], original_exit)
        self.assertEqual(routes[other][-1], original_exit)
        self.assertEqual(simulation.step_count, 0)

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

    def test_preview_is_repeatable_and_does_not_change_live_state(self):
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

        self.assertEqual(coordinator.forecast_initial_flow(simulation), estimate)
        self.assertAlmostEqual(estimate.people_per_second, 35 / estimate.clearance_seconds)

    def test_preview_uses_people_positions_and_startup_even_without_live_tracking(self):
        config.door_flow_enabled = False
        for x, startup in ((22, 0), (4, config.drone_startup_catchup_ticks)):
            with self.subTest(x=x):
                simulation = simulation_from_rows(["#" * 50, "#" + "." * 48 + "E", "#" * 50])
                floor = simulation.grid_world.active_floor
                floor.map_grid.set(24, 1, CellType.DRONE)
                floor.map_grid.set(x, 1, CellType.EVACUEE)
                simulation.prepare()
                coordinator = GlobalCoordinator(simulation.grid_world)
                coordinator.plan_initial_routes(simulation.drones)

                estimate = coordinator.forecast_initial_flow(simulation)

                self.assertEqual(estimate.people_covered, 1)
                steps = 49 - x + startup
                self.assertEqual(estimate.clearance_seconds, steps * simulation.get_step_duration_s())
                self.assertIsNone(simulation.grid_world.door_flow)

    def test_preview_uses_evacuee_stair_transit_time(self):
        rows = ["#" * 12, "#" + "." * 10 + "#", "#" * 12]
        upper = map_from_rows(rows)
        upper.set(6, 1, CellType.STAIRS)
        upper.set(11, 1, CellType.EXIT)
        simulation = simulation_from_rows(rows)
        world = simulation.grid_world
        world.set_map_cell(0, 2, 1, CellType.EVACUEE)
        world.set_map_cell(0, 3, 1, CellType.DRONE)
        world.set_map_cell(0, 6, 1, CellType.STAIRS)
        world.add_floor_from_map(upper)
        world.connect_stair_clusters(world.stair_cluster_at(0, 6, 1), world.stair_cluster_at(1, 6, 1))
        simulation.prepare()
        coordinator = GlobalCoordinator(world)
        coordinator.plan_initial_routes(simulation.drones)

        estimate = coordinator.forecast_initial_flow(simulation)

        self.assertEqual(estimate.people_covered, 1)
        steps = 4 + world.stair_transit_steps(0, 1, "evacuee") + 5
        self.assertEqual(estimate.clearance_seconds, steps * simulation.get_step_duration_s())

    def test_preview_allows_parallel_departures_across_a_wide_exit(self):
        simulation = simulation_from_rows(WIDE_EXIT)
        floor = simulation.grid_world.active_floor
        floor.map_grid.set(7, 2, CellType.DRONE)
        for y in (1, 2, 3):
            floor.map_grid.set(8, y, CellType.EVACUEE)
        simulation.prepare()
        coordinator = GlobalCoordinator(simulation.grid_world)
        coordinator.plan_initial_routes(simulation.drones)

        estimate = coordinator.forecast_initial_flow(simulation)

        simulation.step([Action.RIGHT] * 3)
        self.assertEqual(estimate.people_covered, simulation.evacuated_count)
        self.assertEqual(estimate.clearance_seconds, simulation.get_step_duration_s())

    def test_preview_uses_the_exit_cells_the_people_reach(self):
        doorway = next(door for door in doorways_of(WIDE_EXIT) if door.kind == "exit")
        first, second, _ = sorted((doorway.floor_id, *cell) for cell in doorway.cells)
        same_entrance = [(iter([(1, doorway, first), (0, None, None)]), {}) for _ in range(2)]
        separate_entrances = [
            (iter([(1, doorway, entrance), (0, None, None)]), {}) for entrance in (first, second)
        ]

        self.assertEqual(_schedule_doorways(same_entrance), 2)
        self.assertEqual(_schedule_doorways(separate_entrances), 1)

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
    def test_own_followers_do_not_trigger_or_cause_a_reroute(self):
        config.door_flow_enabled = True
        config.door_reroute_enabled = True
        simulation = simulation_from_rows(compare_flow_rate.TWO_EXITS)
        drone = place_drone(simulation, 11, 3)
        place_people(simulation, [(x, y) for x in range(1, 15) for y in (11, 12)])
        simulation.drone_followers = dict.fromkeys(simulation.evacuees, drone)
        coordinator = GlobalCoordinator(simulation.grid_world)
        routes = coordinator.plan_initial_routes(simulation.drones)
        initial_route = routes[drone][:]
        rerouter = FlowRerouter(coordinator)
        departing = next(
            index for index, person in enumerate(simulation.evacuees)
            if (person.grid_x, person.grid_y) == (5, 12)
        )
        actions = [Action.STAY] * len(simulation.evacuees)
        for tick in range(1, config.flow_forecast_interval + 1):
            if tick == config.flow_forecast_interval:
                actions[departing] = Action.DOWN
            simulation.step(actions)
            flow = simulation.grid_world.door_flow
            self.assertNotIn(drone, flow.newly_congested_for_drones)

        self.assertEqual(simulation.evacuated_count, 1)
        exit_doorway = flow.doorway_of_node(initial_route[-1])
        self.assertEqual(exit_doorway.capacity, 1)
        self.assertGreater(flow.forecast_doorway(exit_doorway).queue, config.door_congestion_ticks)
        self.assertLess(flow.forecast_doorway(exit_doorway).effective_capacity(), 0.5)
        self.assertEqual(rerouter.step(simulation, routes), [])
        self.assertEqual(routes[drone], initial_route)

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
