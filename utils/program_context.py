from pathlib import Path
from dataclasses import dataclass
import logging
import pickle

import pygame
import pygame_gui

from controls.action import Action
from controls.drone_astar import AStarDroneController
from controls.evacuee_rl import QLearningFollowController
from controls.flow_forecast import FlowRerouter
from controls.global_coordinator import GlobalCoordinator
from graphics.floor_preview import FloorMiniPreview
from graphics.window import Window
from graphics.fonts import init_ui_manager_fonts
from map.floorplan_loader import build_aligned_reference_surface, restore_reference_image
from simulation import Simulation
from utils.config import drawing_size, drone_model_path, q_table_path
from utils.program_state import MainMenuState
import utils.config as config


logger = logging.getLogger(__name__)

THEME_PATH = Path(__file__).resolve().parent.parent / "assets" / "ui" / "theme.json"
LOGO_PATH = Path(__file__).resolve().parent.parent / "logo" / "logoSquare.png"
MENU_WINDOW_SIZE = (1280, 800)
CALIBRATION_WINDOW_SIZE = (1280, 800)
MAIN_WINDOW_SIZE = (1280, 800)
SIDEBAR_WIDTH = 280
TOP_BAR_HEIGHT = 88


@dataclass
class ViewOptions:
    show_grid: bool = False
    show_plan_overlay: bool = False
    show_clusters: bool = True
    show_cluster_connections: bool = True
    show_drone_routes: bool = True
    show_assignments: bool = False
    show_heatmap: bool = False
    show_door_flow: bool = True


@dataclass
class SimulationOptions:
    action: Action = Action.STAY
    autonomous_drones: bool = True
    rl_evacuees: bool = True
    rl_drones: bool = False


class ProgramContext:
    def __init__(self):
        pygame.init()

        self.screen = pygame.display.set_mode(MENU_WINDOW_SIZE, pygame.RESIZABLE)
        pygame.display.set_caption("ARIADNE")
        if LOGO_PATH.exists():
            try:
                icon_surf = pygame.image.load(str(LOGO_PATH))
                pygame.display.set_icon(icon_surf)
            except Exception:
                pass
        theme_arg = str(THEME_PATH) if THEME_PATH.exists() else None
        self.ui_manager = pygame_gui.UIManager(MENU_WINDOW_SIZE, theme_path=theme_arg)
        init_ui_manager_fonts(self.ui_manager)

        self.simulation = None
        self.window = None
        self.drone_controller = None
        self.rl_drone_controller = None
        self.drone_mode_notice = ""
        self.rl_evacuee_controller = None
        self.coordinator = None
        self.flow_rerouter = None
        self.imported_image_path = None
        self.pending_floor_clone = None
        self.loaded_project_dir = None
        self.calibrated_floors = []
        self.floor_preview = FloorMiniPreview()
        self.hazards_dirty = False
        self.running = True

        self.drone_routes = {}
        self.link_stairs_mode = False
        self.same_height_for_all = True
        self.routing_algorithm = "Dijkstra"
        self.simulation_speed = 1.0
        self.sim_accumulator = 0.0
        self.time_delta = 0.0
        self.view_options = ViewOptions()
        self.simulation_options = SimulationOptions()

        self.state = MainMenuState()
        logger.debug("Initial application state: %s", self.state.name)
        self.state.enter(self)

    def _center_camera(self, map_grid, screen_width, screen_height):
        canvas_width = screen_width - SIDEBAR_WIDTH
        canvas_height = screen_height - TOP_BAR_HEIGHT

        if getattr(map_grid, "is_sparse", False):
            bounds = map_grid.get_bounding_box()
            if bounds is None:
                config.camera_offset_x = canvas_width // 2
                config.camera_offset_y = TOP_BAR_HEIGHT + canvas_height // 2
            else:
                min_x, max_x, min_y, max_y = bounds
                center_gx = (min_x + max_x + 1) / 2.0
                center_gy = (min_y + max_y + 1) / 2.0
                config.camera_offset_x = int(
                    round(canvas_width / 2.0 - center_gx * config.drawing_size)
                )
                config.camera_offset_y = int(
                    round(TOP_BAR_HEIGHT + canvas_height / 2.0 - center_gy * config.drawing_size)
                )
            return

        map_pixel_width = map_grid.width * config.drawing_size
        map_pixel_height = map_grid.height * config.drawing_size

        config.camera_offset_x = (canvas_width - map_pixel_width) // 2
        config.camera_offset_y = TOP_BAR_HEIGHT + max(0, (canvas_height - map_pixel_height) // 2)

    def _calculate_screen_size(self, map_grid):
        display_info = pygame.display.Info()
        max_w, max_h = display_info.current_w - 50, display_info.current_h - 100
        desired_w = map_grid.width * drawing_size + SIDEBAR_WIDTH
        desired_h = max(MAIN_WINDOW_SIZE[1], map_grid.height * drawing_size + TOP_BAR_HEIGHT)

        min_w, min_h = MAIN_WINDOW_SIZE
        target_w = max(min_w, min(desired_w, max_w))
        target_h = max(min_h, min(desired_h, max_h))

        return target_w, target_h

    def _load_controllers(self):
        self.drone_controller = AStarDroneController()
        self.rl_evacuee_controller = QLearningFollowController()
        self.rl_evacuee_controller.load(q_table_path)
        self.coordinator = GlobalCoordinator(self.simulation.grid_world, routing_algorithm=self.routing_algorithm)

    def save_active_floor_camera(self):
        if self.simulation is None or self.simulation.grid_world is None:
            return
        active_floor = self.simulation.grid_world.active_floor
        if active_floor is not None:
            active_floor.view_drawing_size = int(getattr(config, "drawing_size", 8))
            active_floor.view_camera_offset_x = int(getattr(config, "camera_offset_x", 0))
            active_floor.view_camera_offset_y = int(getattr(config, "camera_offset_y", 0))
            
    def select_drone_policy(self, *, use_model):
        options = self.simulation_options
        self.drone_mode_notice = ""
        if use_model and self.rl_drone_controller is None:
            if not Path(drone_model_path).is_file():
                self.drone_mode_notice = "Error: The DQN model file is missing."
                return False
            from controls.drone_dqn import DQNDroneController

            controller = DQNDroneController(training=False)
            try:
                if not controller.load(drone_model_path):
                    raise ValueError("Incompatible drone observations")
            except (ValueError, RuntimeError, KeyError, OSError, EOFError, pickle.UnpicklingError):
                logger.exception("Could not load DQN drone checkpoint")
                self.drone_mode_notice = "Error: The DQN model is incompatible or unreadable."
                return False
            self.rl_drone_controller = controller
        controller = self.rl_drone_controller if use_model else self.drone_controller
        controller.reset()
        options.autonomous_drones = True
        options.rl_drones = use_model
        return True

    def movement_controller(self):
        return self.rl_drone_controller if self.simulation_options.rl_drones else self.drone_controller

    def autonomous_drone_actions(self):
        self.coordinator.refresh_drone_routes(self.simulation.drones)
        self.reroute_for_door_flow()
        return self.movement_controller().get_actions(
            self.simulation, self.drone_routes, assigned_only=True
        )

    def autonomous_evacuee_actions(self):
        controller = self.movement_controller()
        return self.rl_evacuee_controller.get_actions(
            self.simulation,
            coordinator=self.coordinator,
            route_actions=lambda routes, agents: controller.get_actions(
                self.simulation, routes, agents=agents, assigned_only=True
            ),
        )

    def initialize_world(self, map_grid):
        if self.simulation is None:
            self.simulation = Simulation()
        h = getattr(map_grid, "floor_height_m", 3.0)
        self.simulation.grid_world.add_floor_from_map(map_grid, floor_height_m=h)
        self.simulation.grid_world.same_height_for_all = self.same_height_for_all
        self.loaded_project_dir = None
        self.hazards_dirty = False
        self.floor_preview.reset()

        screen_width, screen_height = self.screen.get_size()

        theme_arg = str(THEME_PATH) if THEME_PATH.exists() else None
        if self.ui_manager is None:
            self.ui_manager = pygame_gui.UIManager((screen_width, screen_height), theme_path=theme_arg)
            init_ui_manager_fonts(self.ui_manager)
        else:
            self.ui_manager.set_window_resolution((screen_width, screen_height))

        self.window = Window(map_grid)
        config.drawing_size = 8
        self._center_camera(map_grid, screen_width, screen_height)
        self.save_active_floor_camera()
        if self.drone_controller is None:
            self._load_controllers()
        else:
            self.coordinator = GlobalCoordinator(self.simulation.grid_world, routing_algorithm=self.routing_algorithm)

    def initialize_world_from_dict(self, data, project_path=None):
        self.simulation = Simulation()
        self.simulation.grid_world.from_dict(data)
        self.same_height_for_all = getattr(self.simulation.grid_world, "same_height_for_all", True)
        self.loaded_project_dir = str(Path(project_path).resolve().parent) if project_path else None
        self.hazards_dirty = False
        self.floor_preview.reset()

        any_ref_restored = False
        for floor in self.simulation.grid_world.floors.values():
            plan_ref = getattr(floor, "plan_reference", None)
            if plan_ref:
                ref_img = restore_reference_image(plan_ref, project_json_dir=self.loaded_project_dir)
                if ref_img is not None:
                    floor.reference_image = ref_img
                    bs = plan_ref.get("block_size") if isinstance(plan_ref, dict) else None
                    pw, ph = getattr(
                        floor, "plan_grid_size", (floor.map_grid.width, floor.map_grid.height)
                    )
                    floor.reference_surface = build_aligned_reference_surface(
                        ref_img,
                        pw,
                        ph,
                        bs,
                    )
                    any_ref_restored = True
        self.view_options.show_plan_overlay = any_ref_restored

        world = self.simulation.grid_world
        map_grid = (
            world.active_editor_grid
            if not getattr(world, "is_compiled_for_simulation", True)
            else world.map_grid
        )
        screen_width, screen_height = self.screen.get_size()
        theme_arg = str(THEME_PATH) if THEME_PATH.exists() else None
        if self.ui_manager is None:
            self.ui_manager = pygame_gui.UIManager((screen_width, screen_height), theme_path=theme_arg)
            init_ui_manager_fonts(self.ui_manager)
        else:
            self.ui_manager.set_window_resolution((screen_width, screen_height))

        self.window = Window(map_grid)
        config.drawing_size = 8
        self._center_camera(map_grid, screen_width, screen_height)
        self.save_active_floor_camera()
        if self.drone_controller is None:
            self._load_controllers()
        else:
            self.coordinator = GlobalCoordinator(self.simulation.grid_world, routing_algorithm=self.routing_algorithm)

    def set_routing_algorithm(self, algorithm_name):
        self.routing_algorithm = algorithm_name
        if self.coordinator:
            self.coordinator.set_routing_algorithm(algorithm_name)
        if self.simulation and self.simulation.grid_world and hasattr(self.simulation.grid_world, "navigation_graph"):
            self.simulation.grid_world.navigation_graph.algorithm = algorithm_name
            self.simulation.grid_world.routing_algorithm = algorithm_name
        self.plan_drone_routes()

    def update_window_for_active_floor(self):
        if self.simulation is None:
            return
        world = self.simulation.grid_world
        target_grid = (
            world.active_editor_grid
            if not getattr(world, "is_compiled_for_simulation", True)
            else world.map_grid
        )
        current_w, current_h = self.screen.get_size()
        active_floor = world.active_floor
        if active_floor is not None and getattr(active_floor, "view_drawing_size", None) is not None:
            config.drawing_size = active_floor.view_drawing_size
            config.camera_offset_x = active_floor.view_camera_offset_x
            config.camera_offset_y = active_floor.view_camera_offset_y
        else:
            config.drawing_size = 8
            self._center_camera(target_grid, current_w, current_h)
            self.save_active_floor_camera()
        if self.window is not None:
            self.window.screen = self.screen

    def handle_resize(self, width, height):
        target_size = (max(800, width), max(600, height))
        self.screen = pygame.display.set_mode(target_size, pygame.RESIZABLE)
        if self.ui_manager is not None:
            self.ui_manager.set_window_resolution(target_size)
        if self.window is not None:
            self.window.screen = self.screen
        if self.simulation is not None and hasattr(self.simulation, 'grid_world') and self.simulation.grid_world is not None:
            world = self.simulation.grid_world
            target_grid = (
                world.active_editor_grid
                if not getattr(world, "is_compiled_for_simulation", True)
                else world.map_grid
            )
            self._center_camera(target_grid, target_size[0], target_size[1])
            self.save_active_floor_camera()
        if hasattr(self.state, 'handle_resize'):
            self.state.handle_resize(self, target_size)
        elif hasattr(self.state, '_rebuild_ui'):
            self.state._rebuild_ui(self)

    def transition_to(self, state):
        logger.debug("Application state changed: %s -> %s", self.state.name, state.name)
        self.state.exit(self)
        self.state = state
        self.state.enter(self)

    def reset_simulation_run(self):
        if self.simulation is None:
            return
        self.simulation.grid_world.clear_temporary_walls()
        self.simulation.prepare()
        self.drone_routes = {}
        self.flow_rerouter = None
        self.simulation_options.action = Action.STAY
        if self.coordinator is not None:
            self.coordinator.reset_evacuee_routes()
        if self.drone_controller is not None:
            self.drone_controller.reset()
        if self.rl_evacuee_controller is not None:
            self.rl_evacuee_controller.reset()
        self.floor_preview.reset()
        self.plan_drone_routes()

    def reroute_for_door_flow(self):
        if self.coordinator is None or not self.simulation:
            return []
        if self.flow_rerouter is None or self.flow_rerouter.coordinator is not self.coordinator:
            self.flow_rerouter = FlowRerouter(self.coordinator)
        return self.flow_rerouter.step(
            self.simulation, self.drone_routes, self.drone_controller
        )

    def plan_drone_routes(self):
        if self.coordinator is None or not self.simulation:
            return
        if not self.simulation.grid_world.is_compiled_for_simulation:
            return
        if self.rl_evacuee_controller is not None and hasattr(self.rl_evacuee_controller, "path_cache"):
            self.rl_evacuee_controller.path_cache.clear()
        self.drone_routes = self.coordinator.plan_initial_routes(
            self.simulation.drones
        )
        if not self.simulation.started:
            self.coordinator.plan_initial_flow_routes(self.simulation)
        if self.drone_controller is not None:
            self.drone_controller.invalidate()
        if self.rl_drone_controller is not None:
            self.rl_drone_controller.reset()
        self.hazards_dirty = False

    def replan_drone_routes_after_hazard(self):
        if self.coordinator is None or not self.simulation:
            return
        if self.rl_evacuee_controller is not None and hasattr(self.rl_evacuee_controller, "path_cache"):
            self.rl_evacuee_controller.path_cache.clear()
        self.drone_routes, _ = self.coordinator.on_environment_changed(
            self.simulation.drones
        )
        if not self.simulation.started:
            self.coordinator.plan_initial_flow_routes(self.simulation)
        if self.drone_controller is not None:
            self.drone_controller.invalidate()
        if self.rl_drone_controller is not None:
            self.rl_drone_controller.invalidate()
        self.hazards_dirty = False

    def on_hazard_modified(self):
        if self.simulation is None:
            return
        self.floor_preview.invalidate_cache()
        state_name = getattr(getattr(self, "state", None), "name", "")
        if state_name in ("simulation_paused", "simulation_editor"):
            self.hazards_dirty = True
        else:
            self.replan_drone_routes_after_hazard()

    def flush_pending_hazard_replan(self):
        if self.hazards_dirty:
            self.replan_drone_routes_after_hazard()
            self.hazards_dirty = False

    def step_paused_simulation(self):
        if self.simulation is None:
            return
        self.flush_pending_hazard_replan()
        options = self.simulation_options
        if options.rl_evacuees and self.rl_evacuee_controller:
            evacuee_actions = self.rl_evacuee_controller.get_actions(self.simulation)
        else:
            from controls.action_controller import get_actions
            evacuee_actions = get_actions(self.simulation.evacuees, options.action)
        if options.autonomous_drones and self.drone_controller:
            self.reroute_for_door_flow()
            drone_actions = self.autonomous_drone_actions()
        else:
            from controls.action_controller import get_actions
            drone_actions = get_actions(self.simulation.drones, options.action)
        self.simulation.step(evacuee_actions, drone_actions)
        self.floor_preview.sync(self.simulation)
