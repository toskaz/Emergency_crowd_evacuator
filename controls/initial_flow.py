from collections import defaultdict
from heapq import heappop, heappush
from itertools import count
import math

from controls.evacuee_rl import EXIT_REACH, distances_from
from controls.flow_forecast import InitialFlowEstimate
from controls.line_of_sight import can_see
from grids.door_flow import DoorFlow
from grids.grid_world import ACTION_DIRECTIONS
from utils import config


STEPS = tuple(delta for delta in ACTION_DIRECTIONS.values() if delta != (0, 0))
CROWDED_HEADWAY_TICKS = 1.75


def estimate_initial_flow(simulation, routes):
    if not routes:
        return InitialFlowEstimate(0.0, 0, len(simulation.evacuees))
    world = simulation.grid_world
    door_flow = world.door_flow or DoorFlow(world)
    groups = defaultdict(list)
    for person in simulation.evacuees:
        groups[person.assigned_drone_id].append(person)

    journeys = []
    for drone, route in routes.items():
        group = groups[drone.drone_id]
        origins = sorted((person.floor_id, person.grid_x, person.grid_y) for person in group)
        guide_origin = (drone.floor_id, drone.grid_x, drone.grid_y)
        next_steps, distances = _steps_to_exit(world, route, [guide_origin, *origins])
        startup = _startup_delay(world, drone, group)
        guide_arrivals = {}
        if guide_origin in next_steps:
            elapsed = startup
            visits = _doorway_visits(door_flow, next_steps, guide_origin, 0, guide=True)
            for delay, doorway, _ in visits:
                elapsed += delay
                if doorway is not None:
                    guide_arrivals.setdefault(doorway.key, elapsed)
        for origin in origins:
            if origin not in next_steps:
                continue
            follows_guide = distances[origin] > EXIT_REACH
            visits = _doorway_visits(door_flow, next_steps, origin, startup if follows_guide else 0)
            journeys.append((visits, guide_arrivals if follows_guide else {}))

    finish = _schedule_doorways(journeys)
    return InitialFlowEstimate(
        finish * simulation.get_step_duration_s(), len(journeys), len(simulation.evacuees)
    )


def _startup_delay(world, drone, group):
    floor_id, x, y = drone.floor_id, drone.grid_x, drone.grid_y
    distances = distances_from(world, floor_id, x, y, max_distance=config.drone_pacing_radius)
    followers = [
        person for person in group
        if world.floors[person.floor_id].distance_map[person.grid_y][person.grid_x] > EXIT_REACH
    ]
    if all(person.floor_id == floor_id and (person.grid_x, person.grid_y) in distances
           for person in followers):
        return 0
    if any(person.floor_id == floor_id and can_see(
        world, floor_id, x, y, person.grid_x, person.grid_y, radius=config.drone_vision_radius
    ) for person in followers):
        return config.drone_startup_catchup_ticks
    return config.drone_startup_wait_ticks


def _steps_to_exit(world, route, origins):
    # Search backward along the planned corridor. Off-route cells on the
    # starting floor can approach it, and people already inside can join ahead.
    previous_node = dict(zip(route[1:], route))
    route_nodes = set(route)
    start_floor = route[0][0]
    exit_floor, exit_cluster = route[-1]
    goals = [
        (exit_floor, x, y)
        for x, y in world.floors[exit_floor].cluster_grid.clusters[exit_cluster].cells
        if world.can_move_to(x, y, exit_floor)
    ]
    distances = dict.fromkeys(goals, 0)
    next_steps = dict.fromkeys(goals)
    pending = [(0, cell) for cell in sorted(goals)]
    remaining = set(origins)
    stair_ticks = {
        target: world.stair_transit_steps(source[0], target[0], "evacuee")
        for source, target in zip(route, route[1:]) if source[0] != target[0]
    }

    while pending and remaining:
        distance, cell = heappop(pending)
        if distance != distances[cell]:
            continue
        remaining.discard(cell)
        floor_id, x, y = cell
        grid = world.floors[floor_id].cluster_grid
        node = (floor_id, grid.get(x, y))
        prior = previous_node.get(node)
        neighbors = []
        for dx, dy in STEPS:
            nx, ny = x + dx, y + dy
            if not world.can_move_to(nx, ny, floor_id):
                continue
            neighbor = (floor_id, grid.get(nx, ny))
            if (neighbor == node or neighbor == prior
                    or (floor_id == start_floor and neighbor not in route_nodes)):
                neighbors.append(((floor_id, nx, ny), 1))
        if node in stair_ticks:
            cells = world.floors[prior[0]].cluster_grid.clusters[prior[1]].cells
            neighbors.extend(((prior[0], sx, sy), stair_ticks[node]) for sx, sy in cells
                             if world.can_move_to(sx, sy, prior[0]))
        for neighbor, cost in neighbors:
            arrival = distance + cost
            if arrival < distances.get(neighbor, math.inf):
                distances[neighbor] = arrival
                next_steps[neighbor] = (cell, cost)
                heappush(pending, (arrival, neighbor))

    return next_steps, distances


def _doorway_visits(door_flow, next_steps, cell, delay, *, guide=False):
    doorway = door_flow.doorway_at(*cell)
    while next_steps[cell] is not None:
        previous_floor = cell[0]
        cell, cost = next_steps[cell]
        if guide and cell[0] != previous_floor:
            cost = door_flow.world.stair_transit_steps(previous_floor, cell[0], "drone")
        delay += cost
        entered = door_flow.doorway_at(*cell)
        if entered is not None and entered is not doorway:
            yield delay, entered, cell
            delay = 0
        doorway = entered
    yield delay, None, None


def _schedule_doorways(journeys):
    # A passage uses a lane in its arrival tick. Downstream arrivals inherit delays.
    serial = count()
    events = []
    lanes = {}
    entrance_availability = {}
    finish = 0

    def schedule_next(journey, guide_arrivals, tick):
        delay, doorway, entrance = next(journey)
        guide_arrival = guide_arrivals.get(doorway.key, 0) if doorway is not None else 0
        arrival = max(1, tick + delay, guide_arrival)
        heappush(events, (arrival, next(serial), arrival, doorway, entrance, journey, guide_arrivals))

    for journey, guide_arrivals in journeys:
        schedule_next(journey, guide_arrivals, 0)

    while events:
        tick, order, arrival, doorway, entrance, journey, guide_arrivals = heappop(events)
        if doorway is None:
            finish = max(finish, tick)
            continue
        if doorway.key not in lanes:
            lanes[doorway.key] = [0] * doorway.width
        available = lanes[doorway.key]
        free_at = max(available[0], entrance_availability.get(entrance, 0))
        if tick < free_at:
            heappush(events, (free_at, order, arrival, doorway, entrance, journey, guide_arrivals))
            continue
        # A sustained queue leaves gaps as evacuees merge into the aperture.
        headway = CROWDED_HEADWAY_TICKS if arrival < tick else 1
        entrance_availability[entrance] = tick + headway
        heappop(available)
        heappush(available, tick + headway)
        schedule_next(journey, guide_arrivals, tick)
    return finish
