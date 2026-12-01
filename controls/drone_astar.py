"""Cell navigation along coordinator routes, with a rolling cluster horizon."""

from collections import deque
from heapq import heappop, heappush
from itertools import count
import math

from controls.action import Action
from controls.evacuee_rl import EXIT_REACH
from controls.global_coordinator import GlobalCoordinator
from entities.drone import Drone
from grids.grid_world import ACTION_DIRECTIONS
from utils.config import (
    drone_lead_distance,
    drone_lookahead_clusters,
    drone_max_pacing_wait,
    drone_wall_clearance,
    drone_wall_cost,
)


MOVES = tuple((action, delta) for action, delta in ACTION_DIRECTIONS.items()
              if action != Action.STAY)


class AStarDroneController:
    def __init__(self, *, lookahead=drone_lookahead_clusters,
                 wall_clearance=drone_wall_clearance, wall_cost=drone_wall_cost,
                 pace_evacuees=True):
        if not isinstance(lookahead, int) or lookahead < 1:
            raise ValueError("lookahead must be a positive number of clusters")
        if not isinstance(wall_clearance, int) or wall_clearance < 0:
            raise ValueError("wall_clearance must be a nonnegative cell distance")
        if not math.isfinite(wall_cost) or wall_cost < 0:
            raise ValueError("wall_cost must be finite and nonnegative")
        self.lookahead = lookahead
        self.wall_clearance = wall_clearance
        self.wall_cost = wall_cost
        self.pace_evacuees = pace_evacuees
        self.reset()

    def reset(self):
        self.paths = {}
        self.planned_windows = {}
        self.route_cursors = {}
        self._routes = {}
        self._last_moves = {}
        self._last_ticks = {}
        self._blocked_moves = {}
        self._pacing = {}
        self._world = None
        self._topology = None
        self._clearances = {}
        self._exit_distances = {}
        self.coordinator = None

    def invalidate(self, drone=None):
        """Discard paths after a route change or an edit to the environment."""
        if drone is None:
            self.paths.clear()
            self.planned_windows.clear()
            self.route_cursors.clear()
            self._routes.clear()
            self._last_moves.clear()
            self._last_ticks.clear()
            self._blocked_moves.clear()
            self._pacing.clear()
        else:
            for cache in (self.paths, self.planned_windows, self.route_cursors,
                          self._routes, self._last_moves, self._last_ticks, self._blocked_moves,
                          self._pacing):
                cache.pop(drone, None)

    def _sync_world(self, world):
        topology = tuple((floor_id, id(floor.cluster_grid), id(floor.distance_map))
                         for floor_id, floor in world.floors.items())
        if world is not self._world:
            self.invalidate()
            algorithm = getattr(world.navigation_graph, "algorithm", "Dijkstra")
            self.coordinator = GlobalCoordinator(world, routing_algorithm=algorithm)
        if world is not self._world or topology != self._topology:
            self.invalidate()
            self._clearances.clear()
            self._exit_distances.clear()
        self._world, self._topology = world, topology

    @staticmethod
    def _position(entity):
        return entity.floor_id, entity.grid_x, entity.grid_y

    def _node(self, position):
        floor_id, x, y = position
        return floor_id, self._world.floors[floor_id].cluster_grid.get(x, y)

    def route_guidance(self, simulation, drone, route):
        """Return a suggested cell path and its goal for a separate policy."""
        self._sync_world(simulation.grid_world)
        if not route or drone not in simulation.drones or drone.in_stair_transit:
            return (), None
        route = tuple(route)
        if route != self._routes.get(drone):
            self.invalidate(drone)
            self._routes[drone] = route
        position = self._position(drone)
        node = self._node(position)
        if node in route:
            cursor = route.index(node)
        else:
            cursor = self.route_cursors.get(drone, 0)
        if self.route_cursors.get(drone) != cursor:
            self.paths.pop(drone, None)
        self.route_cursors[drone] = cursor
        path = self.paths.get(drone)
        if path and len(path) > 1 and path[1] == position:
            path.popleft()
        if not path or path[0] != position:
            path = self._plan(drone, route, cursor, set())
        goal = self.planned_windows[drone][-1] if path else route[min(cursor + self.lookahead, len(route) - 1)]
        return tuple(path or ()), goal

    def get_actions(self, simulation, routes=None, *, policy=None, agents=None, assigned_only=False):
        """Use policy decisions when supplied, with None delegating movement to A*."""
        self._sync_world(simulation.grid_world)
        if routes is None:
            routes = self.coordinator.drone_routes
        elif not assigned_only:
            self.coordinator.drone_routes = routes
        active = set(simulation.drones) | set(simulation.evacuees)
        for drone in (self._routes.keys() | self._last_ticks.keys()) - active:
            self.invalidate(drone)

        agents = simulation.drones if agents is None else agents
        decisions = {}
        for drone in agents:
            tick = simulation.step_count
            if assigned_only and tick > self._last_ticks.get(drone, tick) + 1:
                self.invalidate(drone)
            decisions[drone] = self._choose_action(simulation, drone, routes, policy, assigned_only)
            self._last_ticks[drone] = tick

        # A reciprocal move can clear an opposing queue even when a third agent wants the same cell.
        occupants = {self._position(agent): agent for agent in agents}
        swaps = set()
        for agent, (action, destination) in decisions.items():
            other = occupants.get(destination)
            if other is not None and action != Action.USE_STAIRS:
                other_action, other_destination = decisions[other]
                if other_action != Action.USE_STAIRS and other_destination == self._position(agent):
                    swaps.add(agent)

        reserved = set()
        actions = {}
        for drone in sorted(agents, key=lambda agent: (agent not in swaps, not getattr(agent, "smart", False))):
            action, destination = decisions[drone]
            if destination is not None and destination in reserved:
                action, destination = Action.STAY, None
            if destination is not None:
                reserved.add(destination)
                self._last_moves[drone] = (
                    self._position(drone), simulation.step_count,
                )
            actions[drone] = action
        return [actions[drone] for drone in agents]

    def _choose_action(self, simulation, drone, routes, policy=None, assigned_only=False):
        if getattr(drone, "in_stair_transit", False):
            return Action.STAY, None
        world = self._world
        position = self._position(drone)
        entity_type = "drone" if isinstance(drone, Drone) else "evacuee"
        peers = simulation.drones if entity_type == "drone" else simulation.evacuees
        if world.is_exit(drone.grid_x, drone.grid_y, drone.floor_id):
            return Action.STAY, None

        previous = self._last_moves.pop(drone, None)
        if previous is not None and simulation.step_count > previous[1]:
            self._blocked_moves[drone] = (
                self._blocked_moves.get(drone, 0) + 1
                if previous[0] == position else 0
            )
        blocked = self._blocked_moves.get(drone, 0) >= 2
        if blocked:
            self.paths.pop(drone, None)

        if assigned_only and not routes.get(drone):
            return Action.STAY, None
        if policy is not None:
            route = tuple(routes.get(drone, ()))
            self._sync_route(drone, route)
            waiting = bool(route) and self._should_wait(simulation, drone, route)
            decision = policy(simulation, drone, route, waiting, assigned_only=assigned_only)
            if decision is not None:
                return decision

        for attempt in range(2):
            route = tuple(routes.get(drone, ()))
            if not route:
                route = tuple(self._request_route(drone))
                if not route:
                    return Action.STAY, None
            self._sync_route(drone, route)
            cursor = self.route_cursors.get(drone, 0)
            node = self._node(position)
            matching = [index for index in range(cursor, len(route))
                        if route[index] == node]
            if matching:
                if matching[0] != cursor:
                    self.paths.pop(drone, None)
                cursor = matching[0]
                self.route_cursors[drone] = cursor
            elif drone not in self.paths:
                if assigned_only:
                    return Action.STAY, None
                self._request_route(drone)
                continue

            path = self.paths.get(drone)
            if path and len(path) > 1 and path[1] == position:
                path.popleft()
            if not path or path[0] != position or len(path) < 2:
                forbidden = set()
                if assigned_only:
                    forbidden.update(
                        (drone.floor_id, drone.grid_x + dx, drone.grid_y + dy)
                        for _, (dx, dy) in MOVES
                        if not world.can_move_to(drone.grid_x + dx, drone.grid_y + dy, drone.floor_id)
                    )
                occupied = {
                    self._position(other) for other in peers
                    if other is not drone
                } if blocked else set()
                path = self._plan(drone, route, cursor, occupied | forbidden, static=assigned_only)
                if not path and occupied and assigned_only:
                    # The movement resolver can advance a queue into cells vacated this tick.
                    path = self._plan(drone, route, cursor, forbidden, static=True)
            if path and len(path) > 1:
                if policy is None and self._should_wait(simulation, drone, route):
                    return Action.STAY, None
                destination = path[1]
                if destination[0] != drone.floor_id:
                    arrival = world.stair_arrival(drone, entity_type)
                    if (arrival is not None and world.can_move_to(arrival[1], arrival[2], arrival[0])
                            and self._node(arrival) == self._node(destination)):
                        return Action.USE_STAIRS, arrival
                else:
                    delta = destination[1] - drone.grid_x, destination[2] - drone.grid_y
                    for action, direction in MOVES:
                        if direction == delta and world.can_move_to(
                                destination[1], destination[2], destination[0]):
                            return action, destination
                self.paths.pop(drone, None)
            if attempt == 0 and not blocked and not assigned_only:
                self._request_route(drone)
            else:
                break
        return Action.STAY, None

    def _sync_route(self, drone, route):
        if route != self._routes.get(drone):
            self.invalidate(drone)
            self._routes[drone] = route

    def _request_route(self, drone):
        self.coordinator.update_graph_passability()
        self.invalidate(drone)
        return self.coordinator.request_route(drone)

    def _cluster_cells(self, node, *, static=False):
        floor_id, cluster_id = node
        floor = self._world.floors.get(floor_id)
        if floor is None or cluster_id is None or not 0 <= cluster_id < len(floor.cluster_grid.clusters):
            return set()
        walkable = self._world.can_walk_on_layout if static else self._world.can_move_to
        return {(floor_id, x, y) for x, y in floor.cluster_grid.clusters[cluster_id].cells
                if walkable(x, y, floor_id)}

    def _plan(self, drone, route, cursor, occupied, *, static=False):
        start = self._position(drone)
        end = min(cursor + self.lookahead + 1, len(route))
        limits = [end]
        while limits[-1] < len(route):
            limits.append(min(len(route), cursor + 2 * (limits[-1] - cursor)))
        for limit in limits:
            window = route[cursor:limit]
            allowed = set().union(*(self._cluster_cells(node, static=static) for node in window))
            links = {frozenset(pair) for pair in zip(window, window[1:])}
            goals = self._cluster_cells(window[-1], static=static)
            path = self._astar(start, goals, allowed, links, occupied, static=static)
            if path:
                self.paths[drone] = path
                self.planned_windows[drone] = window
                return path

        if static:
            return None
        path = self._astar(start, self._cluster_cells(route[end - 1]), None, None, occupied)
        if path:
            self.paths[drone] = path
            self.planned_windows[drone] = route[cursor:end]
        return path

    def _neighbors(self, position, *, static=False):
        floor_id, x, y = position
        walkable = self._world.can_walk_on_layout if static else self._world.can_move_to
        for _, (dx, dy) in MOVES:
            if walkable(x + dx, y + dy, floor_id):
                yield floor_id, x + dx, y + dy
        node = self._world.stair_cluster_at(floor_id, x, y)
        if node is not None:
            stair = self._world._get_stair_cluster(node)
            if stair.linked_to is not None:
                yield from sorted(self._cluster_cells(stair.linked_to, static=static))

    def _astar(self, start, goals, allowed, links, occupied, *, static=False):
        goals = goals - occupied
        if not goals or (allowed is not None and start not in allowed):
            return None
        single_floor = (len(self._world.floors) == 1
                        or (allowed is not None
                            and all(cell[0] == start[0] for cell in allowed)))

        def heuristic(position):
            if not single_floor:
                return 0
            return min(abs(position[1] - goal[1]) + abs(position[2] - goal[2])
                       for goal in goals)

        serial = count()
        pending = [(heuristic(start), next(serial), 0.0, start)]
        costs = {start: 0.0}
        parents = {}
        while pending:
            _, _, cost, current = heappop(pending)
            if cost != costs[current]:
                continue
            if current in goals:
                path = deque([current])
                while current in parents:
                    current = parents[current]
                    path.appendleft(current)
                return path
            current_node = self._node(current)
            for neighbor in self._neighbors(current, static=static):
                if neighbor in occupied or (allowed is not None and neighbor not in allowed):
                    continue
                neighbor_node = self._node(neighbor)
                if (links is not None and current_node != neighbor_node
                        and frozenset((current_node, neighbor_node)) not in links):
                    continue
                new_cost = cost + self._cell_cost(neighbor, static=static)
                if new_cost < costs.get(neighbor, math.inf):
                    costs[neighbor] = new_cost
                    parents[neighbor] = current
                    heappush(pending, (new_cost + heuristic(neighbor),
                                      next(serial), new_cost, neighbor))
        return None

    def _cell_cost(self, position, *, static=False):
        floor_id, x, y = position
        clearance = self.wall_distances(floor_id, static=static)[y][x]
        return 1.0 + self.wall_cost * max(0, self.wall_clearance - clearance) ** 2

    def wall_distances(self, floor_id, *, static=False):
        key = floor_id, static
        if key not in self._clearances:
            self._clearances[key] = self._wall_distances(floor_id, static=static)
        return self._clearances[key]

    def _wall_distances(self, floor_id, *, static=False):
        floor = self._world.floors[floor_id]
        width, height = floor.map_grid.width, floor.map_grid.height
        distances = [[self.wall_clearance] * width for _ in range(height)]
        pending = deque()
        walkable = self._world.can_walk_on_layout if static else self._world.can_move_to
        for y in range(height):
            for x in range(width):
                distance = min(self.wall_clearance, x + 1, y + 1, width - x, height - y)
                if not walkable(x, y, floor_id):
                    distance = 0
                distances[y][x] = distance
                if distance < self.wall_clearance:
                    pending.append((x, y))
        while pending:
            x, y = pending.popleft()
            distance = distances[y][x] + 1
            for _, (dx, dy) in MOVES:
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height and distance < distances[ny][nx]:
                    distances[ny][nx] = distance
                    pending.append((nx, ny))
        return distances

    def _distances_to_exit(self, exit_node):
        if exit_node not in self._exit_distances:
            goals = self._cluster_cells(exit_node)
            distances = {position: 0 for position in goals}
            pending = deque(sorted(goals))
            expanded_stairs = set()
            while pending:
                current = pending.popleft()
                floor_id, x, y = current
                candidates = [(floor_id, x + dx, y + dy) for _, (dx, dy) in MOVES
                              if self._world.can_move_to(x + dx, y + dy, floor_id)]
                stair_node = self._world.stair_cluster_at(floor_id, x, y)
                if stair_node is not None and stair_node not in expanded_stairs:
                    expanded_stairs.add(stair_node)
                    stair = self._world._get_stair_cluster(stair_node)
                    if stair.linked_to is not None:
                        candidates.extend(sorted(self._cluster_cells(stair.linked_to)))
                for neighbor in candidates:
                    if neighbor not in distances:
                        distances[neighbor] = distances[current] + 1
                        pending.append(neighbor)
            self._exit_distances[exit_node] = distances
        return self._exit_distances[exit_node]

    def _should_wait(self, simulation, drone, route):
        if not self.pace_evacuees or not isinstance(drone, Drone) or drone.drone_id is None:
            return False
        followers = getattr(simulation, "drone_followers", None)
        group = [person for person in simulation.evacuees
                 if (followers.get(person) is drone if followers is not None else
                     person.assigned_drone_id == drone.drone_id
                     and self._world.floors[person.floor_id].distance_map[person.grid_y][person.grid_x] > EXIT_REACH)]
        if not group:
            self._pacing.pop(drone, None)
            return False
        distances = self._distances_to_exit(route[-1])
        drone_distance = distances.get(self._position(drone), math.inf)
        front_distance = min(distances.get(self._position(person), math.inf) for person in group)
        if not math.isfinite(drone_distance) or not math.isfinite(front_distance):
            return False
        gap = front_distance - drone_distance
        waiting, started = self._pacing.get(drone, (False, simulation.step_count))
        if waiting and gap <= drone_lead_distance:
            waiting = False
        elif not waiting and gap > drone_lead_distance + 2:
            waiting, started = True, simulation.step_count
        if waiting and simulation.step_count - started >= drone_max_pacing_wait:
            waiting = False
        self._pacing[drone] = waiting, started
        return waiting
