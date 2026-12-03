import unittest

import networkx as nx

from controls.action import Action
from controls.drone_astar import AStarDroneController
from controls.drone_dqn import DQNDroneController
from controls.evacuee_rl import GUIDE_SEARCH_TICKS, QLearningFollowController
from controls.flow_forecast import FlowForecast
from controls.global_coordinator import GlobalCoordinator
from editor.editor import place
from editor.tool import Tool
from grids.map_grid import Map_Grid
from map.cell import CellType
from simulation import Simulation
from utils import config


def corridor(width, people, *, smart_people=(), drone=None, drones=(), exits=None, height=3):
    grid = Map_Grid(width, height, CellType.WALL)
    for x in range(width):
        grid.set(x, 1, CellType.EMPTY)
    for x in (0, width - 1) if exits is None else exits:
        grid.set(x, 1, CellType.EXIT)
    for x in people:
        grid.set(x, 1, CellType.EVACUEE)
    for x in smart_people:
        grid.set(x, 1, CellType.SMART_EVACUEE)
    if drone is not None:
        grid.set(drone, 1, CellType.DRONE)
    for x in drones:
        grid.set(x, 1, CellType.DRONE)
    simulation = Simulation(evacuee_seed=0)
    simulation.grid_world.add_floor_from_map(grid)
    simulation.prepare()
    return simulation


class EvacueeNavigationTest(unittest.TestCase):
    def test_drone_with_no_followers_waits_fifteen_ticks_at_startup(self):
        simulation = corridor(50, [27], drone=30, exits=[49])
        coordinator = GlobalCoordinator(simulation.grid_world)
        routes = coordinator.plan_initial_routes(simulation.drones)
        controller = AStarDroneController()

        for _ in range(config.drone_startup_wait_ticks):
            self.assertEqual(controller.get_actions(simulation, routes), [Action.STAY])
            simulation.step([Action.STAY], [Action.STAY])
        self.assertEqual(controller.get_actions(simulation, routes), [Action.RIGHT])

    def test_drone_startup_wait_ends_once_every_follower_is_within_six_cells(self):
        simulation = corridor(50, [23, 25, 27], drone=30, exits=[49])
        person = simulation.evacuees[0]
        drone = simulation.drones[0]
        coordinator = GlobalCoordinator(simulation.grid_world)
        routes = coordinator.plan_initial_routes(simulation.drones)
        controller = AStarDroneController()

        self.assertEqual(controller.get_actions(simulation, routes), [Action.STAY])
        simulation.drone_followers = dict.fromkeys(simulation.evacuees, drone)
        self.assertEqual(controller.get_actions(simulation, routes), [Action.STAY])
        simulation.step([Action.RIGHT, Action.STAY, Action.STAY], [Action.STAY])
        self.assertEqual(person.grid_x, 24)
        self.assertEqual(controller.get_actions(simulation, routes), [Action.RIGHT])

        simulation.step([Action.STAY] * 3, [Action.RIGHT])
        simulation.drone_followers.clear()
        controller.reset()
        self.assertEqual(controller.get_actions(simulation, routes), [Action.RIGHT])

    def test_drone_gives_newly_spotted_followers_ten_ticks_to_catch_up(self):
        simulation = corridor(50, [22], drone=30, exits=[49])
        drone = simulation.drones[0]
        coordinator = GlobalCoordinator(simulation.grid_world)
        routes = coordinator.plan_initial_routes(simulation.drones)
        controller = AStarDroneController()

        for _ in range(config.drone_startup_wait_ticks - 1):
            self.assertEqual(controller.get_actions(simulation, routes), [Action.STAY])
            simulation.step([Action.STAY], [Action.STAY])

        simulation.drone_followers = {simulation.evacuees[0]: drone}
        for _ in range(config.drone_startup_catchup_ticks):
            self.assertEqual(controller.get_actions(simulation, routes), [Action.STAY])
            simulation.step([Action.STAY], [Action.STAY])
        self.assertEqual(controller.get_actions(simulation, routes), [Action.RIGHT])

    def test_drone_spots_followers_at_twenty_cells(self):
        for detector_distance in (20, 21):
            with self.subTest(distance=detector_distance):
                simulation = corridor(70, [30 - detector_distance], drone=30, exits=[69])
                drone = simulation.drones[0]
                simulation.drone_followers = {simulation.evacuees[0]: drone}
                coordinator = GlobalCoordinator(simulation.grid_world)
                routes = coordinator.plan_initial_routes(simulation.drones)
                AStarDroneController().get_actions(simulation, routes)
                expected_deadline = config.drone_startup_catchup_ticks if detector_distance == 20 else None
                self.assertEqual(drone.startup_catchup_until, expected_deadline)

    def test_drone_waits_for_up_to_two_followers_within_six_cells(self):
        simulation = corridor(50, [2, 23, 25], drone=30, exits=[49])
        tail, second, front = simulation.evacuees
        drone = simulation.drones[0]
        coordinator = GlobalCoordinator(simulation.grid_world)
        routes = coordinator.plan_initial_routes(simulation.drones)
        controller = AStarDroneController()

        simulation.drone_followers = {front: drone}
        self.assertEqual(controller.get_actions(simulation, routes), [Action.RIGHT])

        simulation.drone_followers = dict.fromkeys(simulation.evacuees, drone)
        self.assertEqual(controller.get_actions(simulation, routes), [Action.STAY])
        simulation.step([Action.STAY, Action.RIGHT, Action.STAY], [Action.STAY])
        self.assertEqual(second.grid_x, 24)
        self.assertEqual(controller.get_actions(simulation, routes), [Action.RIGHT])

        simulation.drone_followers = {front: drone}
        self.assertEqual(controller.get_actions(simulation, routes), [Action.RIGHT])
        simulation.drone_followers = {tail: drone}
        self.assertEqual(controller.get_actions(simulation, routes), [Action.STAY])
        for _ in range(config.drone_max_pacing_wait):
            simulation.step([Action.STAY] * 3, [Action.STAY])
        self.assertEqual(controller.get_actions(simulation, routes), [Action.RIGHT])

    def test_drone_measures_six_cells_around_walls(self):
        grid = Map_Grid(21, 5, CellType.WALL)
        for x in range(1, 20):
            grid.set(x, 1, CellType.EMPTY)
            grid.set(x, 3, CellType.EMPTY)
        grid.set(19, 2, CellType.EMPTY)
        grid.set(7, 1, CellType.EVACUEE)
        grid.set(2, 3, CellType.EVACUEE)
        grid.set(7, 3, CellType.DRONE)
        grid.set(20, 3, CellType.EXIT)
        simulation = Simulation()
        simulation.grid_world.add_floor_from_map(grid)
        simulation.prepare()
        drone = simulation.drones[0]
        simulation.drone_followers = {person: drone for person in simulation.evacuees}
        coordinator = GlobalCoordinator(simulation.grid_world)
        routes = coordinator.plan_initial_routes(simulation.drones)

        self.assertEqual(AStarDroneController().get_actions(simulation, routes), [Action.STAY])

    def test_smart_evacuee_wins_conflicts_in_grid_and_route_controller(self):
        simulation = corridor(12, [4], smart_people=[6])
        first, smart = simulation.evacuees
        self.assertFalse(first.smart)
        self.assertTrue(smart.smart)
        coordinator = GlobalCoordinator(simulation.grid_world)
        graph = simulation.grid_world.navigation_graph.G
        left, right = coordinator.get_exit_nodes()
        routes = {
            first: nx.shortest_path(graph, coordinator.get_agent_cluster(first), right),
            smart: nx.shortest_path(graph, coordinator.get_agent_cluster(smart), left),
        }
        controller = AStarDroneController()
        actions = controller.get_actions(
            simulation, routes, agents=simulation.evacuees, assigned_only=True
        )
        self.assertEqual(actions, [Action.STAY, Action.LEFT])

        # Manual and Q-table actions still meet the same rule in the movement engine.
        simulation.step([Action.RIGHT, Action.LEFT])
        self.assertEqual((first.grid_x, smart.grid_x), (4, 5))

    def test_priority_does_not_deadlock_a_reciprocal_move(self):
        simulation = corridor(12, [4, 5], smart_people=[6])
        simulation.step([Action.RIGHT, Action.LEFT, Action.LEFT])
        self.assertEqual([person.grid_x for person in simulation.evacuees], [5, 4, 6])

    def test_visible_exit_overrides_random_exit_in_both_controller_modes(self):
        for controller in (AStarDroneController(), DQNDroneController(training=False)):
            with self.subTest(controller=type(controller).__name__):
                if isinstance(controller, DQNDroneController):
                    self.assertTrue(controller.load(config.drone_model_path))
                simulation = corridor(50, [20])
                person = simulation.evacuees[0]
                world = simulation.grid_world
                coordinator = GlobalCoordinator(world)
                follower = QLearningFollowController()
                coordinator.observe_evacuees(simulation)
                random_exit = coordinator.get_exit_nodes()[-1]
                self.assertEqual(coordinator.evacuee_routes[person].exit_node, random_exit)

                def route_actions(routes, agents):
                    return controller.get_actions(
                        simulation, routes, agents=agents, assigned_only=True
                    )

                for _ in range(80):
                    actions = follower.get_actions(
                        simulation, coordinator=coordinator, route_actions=route_actions
                    )
                    simulation.step(actions)
                    if not simulation.evacuees:
                        break
                self.assertEqual(coordinator.evacuee_routes[person].exit_node,
                                 coordinator.get_exit_nodes()[0])
                self.assertEqual(simulation.evacuated_count, 1)
                self.assertEqual(person.grid_x, 0)

    def test_ordinary_evacuee_joins_three_visible_peers_heading_the_same_way(self):
        for seed, last_peer_x, joins in ((21, 63, True), (21, 64, False), (1, 63, False)):
            with self.subTest(seed=seed, last_peer_x=last_peer_x):
                simulation = corridor(100, [43, 46, 49, last_peer_x])
                simulation.evacuee_rng.seed(seed)
                person = simulation.evacuees[0]
                coordinator = GlobalCoordinator(simulation.grid_world)
                follower = QLearningFollowController()
                controller = AStarDroneController()
                left, right = coordinator.get_exit_nodes()

                def actions():
                    return follower.get_actions(
                        simulation, coordinator=coordinator,
                        route_actions=lambda routes, agents: controller.get_actions(
                            simulation, routes, agents=agents, assigned_only=True
                        ),
                    )

                coordinator.observe_evacuees(simulation)
                state = coordinator.evacuee_routes[person]
                self.assertEqual(state.exit_node, left)
                self.assertEqual(actions()[0], Action.RIGHT if joins else Action.LEFT)
                self.assertEqual(state.exit_node, right if joins else left)
                self.assertEqual(state.exit_committed, joins)
                self.assertFalse(state.exit_observed)
                self.assertEqual(simulation.drone_followers, {})

                if joins:
                    simulation.step([Action.STAY] * 3 + [Action.RIGHT])
                    self.assertEqual(actions()[0], Action.RIGHT)
                    self.assertEqual(state.exit_node, right)

    def test_assigned_visible_drone_then_visible_exit_take_precedence(self):
        simulation = corridor(50, [9], drones=(11, 29, 30))
        person = simulation.evacuees[0]
        _, assigned, out_of_sight = simulation.drones
        coordinator = GlobalCoordinator(simulation.grid_world)
        follower = QLearningFollowController()
        follower.q_table[..., int(Action.RIGHT)] = 1
        controller = AStarDroneController()

        def actions():
            return follower.get_actions(
                simulation, coordinator=coordinator,
                route_actions=lambda routes, agents: controller.get_actions(
                    simulation, routes, agents=agents, assigned_only=True
                ),
            )

        person.assigned_drone_id = assigned.drone_id
        self.assertEqual(actions(), [Action.RIGHT])
        self.assertEqual(simulation.drone_followers, {person: assigned})

        person.assigned_drone_id = out_of_sight.drone_id
        self.assertEqual(actions(), [Action.LEFT])
        self.assertEqual(simulation.drone_followers, {})

    def test_ordinary_evacuee_can_guide_others_after_drone_reaches_exit(self):
        simulation = corridor(45, [23, 34], drone=43)
        tail, guide = simulation.evacuees
        drone = simulation.drones[0]
        coordinator = GlobalCoordinator(simulation.grid_world)
        follower = QLearningFollowController()
        controller = AStarDroneController()

        def actions():
            return follower.get_actions(
                simulation, coordinator=coordinator,
                route_actions=lambda routes, agents: controller.get_actions(
                    simulation, routes, agents=agents, assigned_only=True
                ),
            )

        self.assertEqual(actions(), [Action.RIGHT, Action.RIGHT])
        self.assertEqual(simulation.drone_followers, {tail: drone, guide: drone})
        simulation.step([Action.STAY] * 2, [Action.RIGHT])
        self.assertEqual(simulation.drones, [])

        self.assertEqual(actions(), [Action.RIGHT, Action.RIGHT])
        self.assertIs(follower.last_seen[tail].guide, guide)
        self.assertTrue(coordinator.evacuee_routes[guide].exit_committed)
        self.assertFalse(coordinator.evacuee_routes[tail].exit_committed)
        self.assertEqual(simulation.drone_followers, {})
        for _ in range(40):
            if not simulation.evacuees:
                break
            simulation.step(actions())
        self.assertEqual(simulation.evacuated_count, 2)

    def test_ordinary_evacuee_loses_guide_role_when_rerouted_to_an_unseen_exit(self):
        simulation = corridor(50, [27, 35])
        tail, guide = simulation.evacuees
        world = simulation.grid_world
        coordinator = GlobalCoordinator(world)
        follower = QLearningFollowController()
        controller = AStarDroneController()

        def actions():
            return follower.get_actions(
                simulation, coordinator=coordinator,
                route_actions=lambda routes, agents: controller.get_actions(
                    simulation, routes, agents=agents, assigned_only=True
                ),
            )

        actions()
        self.assertIs(follower.last_seen[tail].guide, guide)
        self.assertTrue(coordinator.has_seen_route_exit(guide))

        self.assertTrue(world.set_temporary_wall(0, 41, 1, True))
        self.assertEqual(actions()[1], Action.LEFT)
        self.assertEqual(coordinator.evacuee_routes[guide].exit_node, coordinator.get_exit_nodes()[0])
        self.assertFalse(coordinator.has_seen_route_exit(guide))
        self.assertNotIn(tail, follower.last_seen)

    def test_uneducated_replans_with_only_discovered_blockages(self):
        simulation = corridor(60, [28])
        world = simulation.grid_world
        person = simulation.evacuees[0]
        coordinator = GlobalCoordinator(world)
        coordinator.observe_evacuees(simulation)
        exits = coordinator.get_exit_nodes()
        self.assertEqual(coordinator.evacuee_route(person)[-1], exits[-1])

        self.assertTrue(world.set_temporary_wall(0, 37, 1, True))
        self.assertTrue(world.set_temporary_wall(0, 12, 1, True))
        coordinator.observe_evacuees(simulation)
        clusters = world.floors[0].cluster_grid
        first = (0, clusters.get(37, 1))
        second = (0, clusters.get(12, 1))
        state = coordinator.evacuee_routes[person]
        self.assertEqual(set(state.blocked), {first})
        new_route = coordinator.evacuee_route(person)
        self.assertEqual(new_route[-1], exits[0])
        self.assertIn(second, new_route)
        self.assertNotIn(first, new_route)

        for _ in range(12):
            simulation.step([Action.LEFT])
        coordinator.observe_evacuees(simulation)
        self.assertEqual(set(state.blocked), {first, second})
        self.assertEqual(coordinator.evacuee_route(person), [])
        follower = QLearningFollowController()
        controller = AStarDroneController()
        actions = follower.get_actions(
            simulation, coordinator=coordinator,
            route_actions=lambda routes, agents: controller.get_actions(
                simulation, routes, agents=agents, assigned_only=True
            ),
        )
        self.assertEqual(actions, [Action.STAY])

    def test_following_does_not_redraw_the_random_exit(self):
        simulation = corridor(65, [25], drone=20)
        person = simulation.evacuees[0]
        drone = simulation.drones[0]
        coordinator = GlobalCoordinator(simulation.grid_world)
        follower = QLearningFollowController()
        follower.q_table[..., int(Action.LEFT)] = 1
        controller = AStarDroneController()

        def actions():
            return follower.get_actions(
                simulation, coordinator=coordinator,
                route_actions=lambda routes, agents: controller.get_actions(
                    simulation, routes, agents=agents, assigned_only=True
                ),
            )

        self.assertEqual(actions(), [Action.LEFT])
        assigned_exit = coordinator.get_exit_nodes()[-1]
        self.assertEqual(coordinator.evacuee_routes[person].exit_node, assigned_exit)
        simulation.grid_world.remove_drone(drone)
        simulation.drones.clear()
        for _ in range(15):
            simulation.step(actions())
        self.assertEqual(coordinator.evacuee_routes[person].exit_node, assigned_exit)
        self.assertEqual(actions(), [Action.RIGHT])
        self.assertEqual(simulation.drone_followers, {})

    def test_independent_stairs_in_both_controller_modes(self):
        for controller in (AStarDroneController(), DQNDroneController(training=False)):
            with self.subTest(controller=type(controller).__name__):
                if isinstance(controller, DQNDroneController):
                    self.assertTrue(controller.load(config.drone_model_path))
                simulation = Simulation(evacuee_seed=0)
                world = simulation.grid_world
                for floor_id in range(2):
                    grid = Map_Grid(12, 3, CellType.WALL)
                    for x in range(12):
                        grid.set(x, 1, CellType.EMPTY)
                    grid.set(6, 1, CellType.STAIRS)
                    grid.set(2 if floor_id == 0 else 11, 1,
                             CellType.SMART_EVACUEE if floor_id == 0 else CellType.EXIT)
                    world.add_floor_from_map(grid)
                world.connect_stair_clusters(world.stair_cluster_at(0, 6, 1),
                                             world.stair_cluster_at(1, 6, 1))
                simulation.prepare()
                person = simulation.evacuees[0]
                coordinator = GlobalCoordinator(world)
                follower = QLearningFollowController()

                def route_actions(routes, agents):
                    return controller.get_actions(
                        simulation, routes, agents=agents, assigned_only=True
                    )

                for _ in range(100):
                    actions = follower.get_actions(
                        simulation, coordinator=coordinator, route_actions=route_actions
                    )
                    simulation.step(actions)
                    if not simulation.evacuees:
                        break
                self.assertEqual((person.floor_id, person.grid_x), (1, 11))
                self.assertEqual(simulation.evacuated_count, 1)

    def test_smart_guide_and_relay_count_only_when_following_a_drone(self):
        simulation = corridor(55, [12], smart_people=[20], drone=42, exits=[54])
        uneducated, smart = simulation.evacuees
        drone = simulation.drones[0]
        self.assertTrue(smart.smart)
        coordinator = GlobalCoordinator(simulation.grid_world)
        follower = QLearningFollowController()
        follower.q_table[..., int(Action.RIGHT)] = 1
        forecast = FlowForecast(simulation.grid_world)

        def actions():
            return follower.get_actions(
                simulation, coordinator=coordinator,
                route_actions=lambda routes, agents: [
                    Action.UP if routes[agent] else Action.STAY for agent in agents
                ],
            )

        self.assertEqual(actions(), [Action.RIGHT, Action.UP])
        forecast.observe(simulation)
        self.assertEqual(forecast.group_size(drone), 0)
        for _ in range(3):
            simulation.step([Action.STAY, Action.STAY], [Action.LEFT])

        self.assertEqual(actions(), [Action.RIGHT, Action.RIGHT])
        forecast.observe(simulation)
        self.assertEqual(simulation.drone_followers, {smart: drone, uneducated: drone})
        self.assertEqual(forecast.group_size(drone), 2)

    def test_evacuee_can_follow_a_guide_searching_around_a_corner(self):
        grid = Map_Grid(24, 8, CellType.WALL)
        for x in range(23):
            grid.set(x, 1, CellType.EMPTY)
        for y in range(2, 7):
            grid.set(22, y, CellType.EMPTY)
        grid.set(22, 6, CellType.EXIT)
        grid.set(1, 1, CellType.EVACUEE)
        grid.set(2, 1, CellType.EVACUEE)
        grid.set(22, 1, CellType.DRONE)
        simulation = Simulation(evacuee_seed=0)
        simulation.grid_world.add_floor_from_map(grid)
        simulation.prepare()
        tail, guide = simulation.evacuees
        drone = simulation.drones[0]
        coordinator = GlobalCoordinator(simulation.grid_world)
        follower = QLearningFollowController()
        controller = AStarDroneController()

        def actions():
            return follower.get_actions(
                simulation, coordinator=coordinator,
                route_actions=lambda routes, agents: controller.get_actions(
                    simulation, routes, agents=agents, assigned_only=True
                ),
            )

        actions()
        self.assertIs(follower.last_seen[tail].guide, guide)
        simulation.step([Action.STAY, Action.STAY], [Action.DOWN])

        self.assertEqual(actions(), [Action.STAY, Action.RIGHT])
        self.assertEqual(follower.last_seen[guide].tick, 0)
        self.assertIs(follower.last_seen[tail].guide, guide)
        self.assertEqual(follower.last_seen[tail].tick, 1)
        self.assertEqual(follower.last_seen[tail].guidance_tick, 0)
        self.assertEqual(simulation.drone_followers, {tail: drone, guide: drone})

    def test_followers_drop_the_drone_when_their_guide_chain_ends(self):
        for reason in ("drone leaves", "search reaches last sighting", "search expires"):
            with self.subTest(reason=reason):
                simulation = corridor(60, [8, 19], drone=29, exits=[59], height=4)
                tail, guide = simulation.evacuees
                drone = simulation.drones[0]
                world = simulation.grid_world
                world.set_map_cell(0, 29, 2, CellType.EMPTY)
                world.set_map_cell(0, 29, 3, CellType.EMPTY)
                world.rebuild_changed_map_data()
                coordinator = GlobalCoordinator(world)
                follower = QLearningFollowController()
                controller = AStarDroneController()

                def actions():
                    return follower.get_actions(
                        simulation, coordinator=coordinator,
                        route_actions=lambda routes, agents: controller.get_actions(
                            simulation, routes, agents=agents, assigned_only=True
                        ),
                    )

                actions()
                simulation.step([Action.STAY] * 2, [Action.DOWN])
                self.assertEqual(actions(), [Action.RIGHT, Action.RIGHT])
                self.assertEqual(simulation.drone_followers, {tail: drone, guide: drone})

                if reason == "drone leaves":
                    world.remove_drone(drone)
                    simulation.drones.clear()
                    simulation.step([Action.STAY] * 2)
                elif reason == "search reaches last sighting":
                    for drone_action in [Action.DOWN] + [Action.STAY] * 7:
                        simulation.step([Action.RIGHT] * 2, [drone_action])
                        actions()
                    simulation.step([Action.RIGHT] * 2, [Action.STAY])
                    self.assertEqual((tail.grid_x, guide.grid_x), (17, 28))
                else:
                    for _ in range(GUIDE_SEARCH_TICKS - 1):
                        simulation.step([Action.STAY] * 2, [Action.STAY])
                        actions()
                    self.assertEqual(follower.last_seen[tail].tick, GUIDE_SEARCH_TICKS)
                    simulation.step([Action.STAY] * 2, [Action.STAY])

                self.assertEqual(actions(), [Action.RIGHT, Action.RIGHT])
                self.assertEqual(simulation.drone_followers, {})
                self.assertEqual(follower.last_seen, {})

    def test_forecast_doorway_counts_only_drone_followers(self):
        simulation = corridor(12, [8], smart_people=[9], drone=6, exits=[10])
        uneducated, smart = simulation.evacuees
        drone = simulation.drones[0]
        simulation.drone_followers = {smart: drone}
        simulation.step([Action.STAY, Action.STAY], [Action.STAY])
        flow = simulation.grid_world.door_flow
        exit_door = flow.doorway_at(0, 10, 1)
        self.assertIn(uneducated, simulation.evacuees)
        self.assertEqual(exit_door.queue, 2)
        self.assertEqual(flow.forecast_doorway(exit_door).queue, 1)


if __name__ == "__main__":
    unittest.main()
