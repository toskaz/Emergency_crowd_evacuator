from collections import Counter, deque
from dataclasses import dataclass, field
import logging
import math

import networkx as nx

from controls.flow_forecast import FlowForecast, InitialFlowEstimate
from controls.line_of_sight import can_see
from graph_approach.navigation_graphx import NavigationGraphx
from grids.cluster import ClusterType
from utils import config

logger = logging.getLogger(__name__)


@dataclass
class EvacueeRoute:
    exit_node: tuple | None = None
    route: list = field(default_factory=list)
    blocked: dict = field(default_factory=dict)
    initialized: bool = False
    closest_exit: bool = False
    exit_committed: bool = False
    exit_observed: bool = False
    last_request: tuple | None = None


class GlobalCoordinator:
    def __init__(self, grid_world, routing_algorithm="Dijkstra"):
        self.world = grid_world
        self.drone_routes = {}
        self._drones_awaiting_replan = set()
        self.reset_evacuee_routes()
        self.routing_algorithm = routing_algorithm
        if self.world and hasattr(self.world, "navigation_graph") and self.world.navigation_graph:
            self.world.navigation_graph.algorithm = routing_algorithm

    def set_routing_algorithm(self, algorithm_name):
        self.routing_algorithm = algorithm_name
        if self.world and hasattr(self.world, "navigation_graph") and self.world.navigation_graph:
            self.world.navigation_graph.algorithm = algorithm_name

    def get_exit_nodes(self):
        return [
            (floor_id, cluster_id)
            for floor_id, floor in self.world.floors.items()
            for cluster_id, cluster in enumerate(floor.cluster_grid.clusters)
            if cluster.type is ClusterType.EXIT
        ]

    def reset_evacuee_routes(self):
        self.evacuee_routes = {}
        self._evacuee_topology = None
        self._static_graph = None
        self._exit_cells = {}
        self._blockages = {}
        self._blockage_maps = ()

    def observe_evacuees(self, simulation):
        world = self.world
        if self._evacuee_topology is not world.navigation_graph or self._static_graph is None:
            self.reset_evacuee_routes()
            self._evacuee_topology = world.navigation_graph
            self._static_graph = NavigationGraphx(world.floors).G
            self._exit_cells = {
                node: sorted(world.floors[node[0]].cluster_grid.clusters[node[1]].cells)
                for node in sorted(self.get_exit_nodes())
            }
        active = set(simulation.evacuees)
        for person in self.evacuee_routes.keys() - active:
            del self.evacuee_routes[person]

        blockage_maps = tuple(floor.distance_map for floor in world.floors.values())
        if (len(blockage_maps) != len(self._blockage_maps)
                or any(current is not previous
                       for current, previous in zip(blockage_maps, self._blockage_maps))):
            self._blockages = {
                (floor_id, cluster_id): blocked
                for floor_id, floor in world.floors.items()
                for cluster_id, cluster in enumerate(floor.cluster_grid.clusters)
                if (blocked := tuple(cell for cell in cluster.cells
                                     if floor.temporary_wall_grid.get(*cell)))
            }
            self._blockage_maps = blockage_maps
        for person in simulation.evacuees:
            if person.in_stair_transit or simulation.touching_exit(person):
                continue
            state = self.evacuee_routes.setdefault(person, EvacueeRoute(closest_exit=person.smart))
            start = self.get_agent_cluster(person)
            if start not in self._static_graph:
                continue
            if not state.initialized:
                state.initialized = True
                if not person.smart:
                    reachable = nx.node_connected_component(self._static_graph, start)
                    exits = [node for node in self._exit_cells if node in reachable]
                    if exits:
                        state.exit_node = simulation.evacuee_rng.choice(exits)
                        state.route = self._shortest_evacuee_route(
                            self._static_graph, start, [state.exit_node]
                        )
            self._observe_blockages(person, start, state)

    def _observe_blockages(self, person, start, state):
        def observable(node, cells):
            return node[0] == start[0] and (
                node == start or self._static_graph.has_edge(start, node)
                or any(can_see(self.world, start[0], person.grid_x, person.grid_y, *cell,
                               radius=config.evacuee_blockage_vision_radius,
                               see_blockage=True) for cell in cells)
            )

        for node, cells in list(state.blocked.items()):
            if node not in self._blockages and observable(node, cells):
                del state.blocked[node]
        for node, cells in self._blockages.items():
            if node not in state.blocked and observable(node, cells):
                state.blocked[node] = cells

    def evacuee_route(self, person, *, visible_only=False):
        start = self.get_agent_cluster(person)
        state = self.evacuee_routes.get(person)
        if state is None or start not in self._static_graph:
            return []

        visible_exits = self._visible_evacuee_exits(person) if visible_only else []
        if visible_only and not visible_exits:
            return []

        remaining = state.route[state.route.index(start):] if start in state.route else []
        blocked_route = (state.blocked.keys() & set(remaining or state.route)) - {start}
        was_committed = state.exit_committed
        if was_committed and state.exit_node in visible_exits:
            state.exit_observed = True
        keep_committed = was_committed and (not visible_only or state.exit_observed)
        if keep_committed and remaining and not blocked_route:
            return state.route

        allowed = self._evacuee_allowed_graph(start, state)
        if keep_committed:
            route = self._shortest_evacuee_route(allowed, start, [state.exit_node])
            if route:
                state.route = route
                return route

        if visible_only:
            return self._commit_visible_exit(state, allowed, start, visible_exits)

        needs_new_exit = bool(blocked_route) or was_committed
        if needs_new_exit:
            state.exit_committed = False
            state.exit_observed = False
            state.closest_exit = True
            state.exit_node = None
            state.route = []
            remaining = []

        if not person.smart and not needs_new_exit:
            visible_exits = self._visible_evacuee_exits(person)
        request = (start, state.exit_node, frozenset(state.blocked), tuple(visible_exits))
        if not needs_new_exit and request == state.last_request:
            return state.route
        state.last_request = None if needs_new_exit else request

        if visible_exits and self._commit_visible_exit(state, allowed, start, visible_exits):
            return state.route
        if remaining:
            return state.route
        exits = self._exit_cells if state.closest_exit else [state.exit_node]
        state.route = self._shortest_evacuee_route(allowed, start, exits)
        if not state.route and not state.closest_exit and state.blocked:
            state.closest_exit = True
            state.exit_node = None
            state.route = self._shortest_evacuee_route(allowed, start, self._exit_cells)
        if state.closest_exit:
            state.exit_node = state.route[-1] if state.route else None
            state.exit_committed = was_committed and bool(state.route)
        return state.route

    def adopt_crowd_exit(self, person, exits):
        state = self.evacuee_routes.get(person)
        if state is None or state.exit_committed:
            return []

        exits = tuple(dict.fromkeys(exits))
        if not exits:
            return []
        start = self.get_agent_cluster(person)
        if start not in self._static_graph:
            return []
        allowed = self._evacuee_allowed_graph(start, state)
        for exit_node in exits:
            if exit_node == state.exit_node and start in state.route:
                route = state.route
            else:
                route = self._shortest_evacuee_route(allowed, start, [exit_node])
            if route:
                state.exit_node = exit_node
                state.route = route
                state.exit_committed = True
                state.closest_exit = False
                state.last_request = None
                return route
        return []

    def _evacuee_allowed_graph(self, start, state):
        return nx.subgraph_view(
            self._static_graph, filter_node=lambda node: node == start or node not in state.blocked
        )

    def has_seen_route_exit(self, person):
        state = self.evacuee_routes.get(person)
        return state is not None and state.exit_observed

    def _visible_evacuee_exits(self, person):
        return [
            node for node, cells in self._exit_cells.items()
            if node[0] == person.floor_id
            and any(can_see(self.world, person.floor_id, person.grid_x, person.grid_y, *cell,
                            radius=config.evacuee_exit_vision_radius)
                    for cell in cells)
        ]

    def _commit_visible_exit(self, state, graph, start, exits):
        route = self._shortest_evacuee_route(graph, start, exits)
        if route:
            state.route = route
            state.exit_node = route[-1]
            state.exit_committed = True
            state.exit_observed = True
        return route

    @staticmethod
    def _shortest_evacuee_route(graph, start, exits):
        exits = sorted(node for node in exits if node in graph)
        if not exits:
            return []
        try:
            _, path = nx.multi_source_dijkstra(graph, exits, target=start)
        except nx.NetworkXNoPath:
            return []
        return path[::-1]

    def get_agent_cluster(self, agent):
        floor_id = getattr(agent, "floor_id", 0)
        floor = self.world.floors.get(floor_id)
        if floor is None:
            return None
        cluster_grid = floor.cluster_grid

        cluster_id = cluster_grid.get(agent.grid_x, agent.grid_y)
        if cluster_id is not None and cluster_id >= 0:
            return (floor_id, cluster_id)

        for radius in (1, 2):
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    nx_pos, ny_pos = agent.grid_x + dx, agent.grid_y + dy
                    if not floor.map_grid.in_bounds(nx_pos, ny_pos):
                        continue
                    cid = cluster_grid.get(nx_pos, ny_pos)
                    if cid is not None and cid >= 0:
                        return (floor_id, cid)

        return None

    def get_drone_cluster(self, drone):
        return self.get_agent_cluster(drone)

    def request_route(self, drone, current_cluster_node=None):
        if current_cluster_node is None:
            current_cluster_node = self.get_drone_cluster(drone)

        if current_cluster_node is None:
            logger.warning(
                "Coordinator: Drone at floor %d (%d, %d) is outside any valid cluster!",
                getattr(drone, "floor_id", 0) + 1,
                drone.grid_x,
                drone.grid_y,
            )
            self.drone_routes[drone] = []
            return []

        self.update_flow_weights(drone, current_cluster_node)

        exit_nodes = self.get_exit_nodes()
        distance, route = self.world.navigation_graph.distance_to_closest_source(
            exit_nodes, current_cluster_node, algorithm=self.routing_algorithm
        )

        if math.isinf(distance) or not route:
            logger.warning(
                "Coordinator: No passable route found for drone from cluster %s",
                current_cluster_node,
            )
            self.drone_routes[drone] = []
            return []

        self.drone_routes[drone] = route
        logger.info(
            "Coordinator assigned route for drone from %s: %s (%d clusters)",
            current_cluster_node,
            route,
            len(route),
        )
        return route

    def plan_initial_routes(self, drones):
        self.drone_routes.clear()
        self._drones_awaiting_replan.clear()
        self.update_graph_passability()

        for drone in drones:
            drone_cluster = self.get_drone_cluster(drone)
            self.request_route(drone, drone_cluster)

        return self.drone_routes

    def _initial_flow_forecast(self, simulation):
        forecast = FlowForecast(self.world)
        routes = {}
        if forecast.door_flow is None:
            return forecast, routes

        # Live followers are discovered after Start. Use the map's assignments at tick zero.
        forecast.group_sizes = Counter(person.assigned_drone_id for person in simulation.evacuees)
        exits = set(self.get_exit_nodes())
        for drone in simulation.drones:
            route = self.drone_routes.get(drone)
            start = self.get_drone_cluster(drone)
            if not forecast.group_size(drone) or not route or start is None:
                continue
            if route[-1] in exits and self._is_remaining_route_passable(start, route):
                routes[drone] = forecast.remaining_route(drone, route, {drone: start})

        forecast.reserve_routes(simulation.drones, routes)
        return forecast, routes

    def plan_initial_flow_routes(self, simulation):
        if not config.door_reroute_enabled or self.world.door_flow is None:
            return

        forecast, routes = self._initial_flow_forecast(simulation)
        for drone in forecast.route_order(routes, routes):
            current = routes[drone]
            start = current[0]
            if forecast.door_flow.doorway_of_node(start) is not None:
                continue
            candidates = self.flow_routes(drone, start, forecast=forecast)
            route, _, _ = forecast.faster_route(drone, current, candidates)
            if route is not None:
                routes[drone] = self.drone_routes[drone] = route
                forecast.reserve_routes(simulation.drones, routes)

    def forecast_initial_flow(self, simulation):
        forecast, routes = self._initial_flow_forecast(simulation)
        finish_ticks = max(
            (forecast.finish_time(drone, route) for drone, route in routes.items()), default=0.0
        )
        return InitialFlowEstimate(
            finish_ticks * simulation.get_step_duration_s(),
            sum(forecast.group_size(drone) for drone in routes),
            len(simulation.evacuees),
        )

    def on_environment_changed(self, drones):
        replanned_drones = []
        self.update_graph_passability()

        for drone in drones:
            if getattr(drone, "in_stair_transit", False):
                self._drones_awaiting_replan.add(drone)
                logger.debug("Coordinator: Drone %s is in stair transit; deferring replan until arrival.", drone)
                continue
            drone_cluster = self.get_drone_cluster(drone)
            if drone_cluster is None:
                continue

            old_route = self.drone_routes.get(drone, [])
            new_route = self.request_route(drone, drone_cluster)
            if new_route != old_route:
                replanned_drones.append(drone)

        return self.drone_routes, replanned_drones

    def refresh_drone_routes(self, drones):
        self._drones_awaiting_replan.intersection_update(drones)
        for drone in drones:
            if drone.in_stair_transit:
                continue
            start = self.get_drone_cluster(drone)
            route = self.drone_routes.get(drone, ())
            if drone in self._drones_awaiting_replan or (route and start not in route):
                self._drones_awaiting_replan.discard(drone)
                self.request_route(drone, start)

    def _is_remaining_route_passable(self, drone_cluster, route):
        if not route or drone_cluster is None:
            return False

        if drone_cluster not in route:
            return False

        current_index = route.index(drone_cluster)
        remaining_route = route[current_index:]

        G = self.world.navigation_graph.G
        for i in range(len(remaining_route) - 1):
            u, v = remaining_route[i], remaining_route[i + 1]
            if not G.has_edge(u, v):
                return False
            if G[u][v].get("weight", 1.0) >= 1000.0:
                return False

        for node in remaining_route:
            floor_id, cluster_id = node
            floor = self.world.floors.get(floor_id)
            if floor and hasattr(floor, "temporary_wall_grid") and floor.temporary_wall_grid:
                cluster = floor.cluster_grid.clusters[cluster_id]
                if any(floor.temporary_wall_grid.get(x, y) for x, y in cluster.cells):
                    return False

        return True

    def update_graph_passability(self):
        if self.world.navigation_graph is None:
            self.world.rebuild_navigation()

        self.world.navigation_graph.rebuild_base_graph()
        G = self.world.navigation_graph.G

        for node_u, node_v in list(G.edges()):
            if not self.is_cluster_transition_passable(node_u, node_v):
                G.remove_edge(node_u, node_v)
                logger.debug(
                    "Coordinator: Transition between %s and %s is blocked and removed.",
                    node_u,
                    node_v,
                )
            else:
                floor_u, cid_u = node_u
                floor_v, cid_v = node_v
                has_hazard_u = False
                has_hazard_v = False
                fl_u = self.world.floors.get(floor_u)
                fl_v = self.world.floors.get(floor_v)
                if fl_u and hasattr(fl_u, "temporary_wall_grid") and fl_u.temporary_wall_grid:
                    cl_u = fl_u.cluster_grid.clusters[cid_u]
                    has_hazard_u = any(fl_u.temporary_wall_grid.get(x, y) for x, y in cl_u.cells)
                if fl_v and hasattr(fl_v, "temporary_wall_grid") and fl_v.temporary_wall_grid:
                    cl_v = fl_v.cluster_grid.clusters[cid_v]
                    has_hazard_v = any(fl_v.temporary_wall_grid.get(x, y) for x, y in cl_v.cells)

                if has_hazard_u or has_hazard_v:
                    G[node_u][node_v]["weight"] = 1000.0
                else:
                    G[node_u][node_v]["weight"] = 1.0

    def is_cluster_transition_passable(self, node_u, node_v):
        floor_u, cluster_u_id = node_u
        floor_v, cluster_v_id = node_v

        if floor_u != floor_v:
            cells_u = self.world.floors[floor_u].cluster_grid.clusters[cluster_u_id].cells
            cells_v = self.world.floors[floor_v].cluster_grid.clusters[cluster_v_id].cells
            free_u = any(self.world.can_move_to(x, y, floor_u) for x, y in cells_u)
            free_v = any(self.world.can_move_to(x, y, floor_v) for x, y in cells_v)
            return free_u and free_v

        floor = self.world.floors[floor_u]
        cluster_u = floor.cluster_grid.clusters[cluster_u_id]
        cluster_v = floor.cluster_grid.clusters[cluster_v_id]

        walkable_u = {
            (x, y) for x, y in cluster_u.cells if self.world.can_move_to(x, y, floor_u)
        }
        walkable_v = {
            (x, y) for x, y in cluster_v.cells if self.world.can_move_to(x, y, floor_u)
        }

        if not walkable_u or not walkable_v:
            return False

        has_open_border = any(
            (x + dx, y + dy) in walkable_v
            for x, y in walkable_u
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )
        if not has_open_border:
            return False

        cx_u, cy_u = cluster_u.get_centroid()
        start_cell = min(walkable_u, key=lambda c: abs(c[0] - cx_u) + abs(c[1] - cy_u))

        allowed_cells = walkable_u | walkable_v
        queue = deque([start_cell])
        visited = {start_cell}

        while queue:
            x, y = queue.popleft()
            if (x, y) in walkable_v:
                return True
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor = (x + dx, y + dy)
                if neighbor in allowed_cells and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return False

    def update_flow_weights(self, drone=None, start_node=None):
        forecast = getattr(self.world, "flow_forecast", None)
        if not config.door_reroute_enabled or forecast is None:
            return
        forecast.apply_edge_weights(self.world.navigation_graph.G, drone, start_node)

    def flow_routes(self, drone, start_node, *, forecast=None):
        graph = self.world.navigation_graph.G
        if forecast is None:
            self.update_flow_weights(drone, start_node)
        else:
            graph = graph.copy()
            forecast.apply_edge_weights(graph, drone, start_node)
        routes = []
        if start_node not in graph:
            return routes
        for exit_node in self.get_exit_nodes():
            try:
                route = nx.dijkstra_path(graph, start_node, exit_node, weight="weight")
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            if not self._is_remaining_route_passable(start_node, route):
                continue
            routes.append(route)
        return routes
