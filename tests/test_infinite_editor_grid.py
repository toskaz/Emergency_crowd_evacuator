import json
import os
from pathlib import Path
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from editor.editor import erase, handle_map_editor, place
from editor.tool import Tool
from graphics.renderer import draw_infinite_map
from grids.coordinates import grid_to_pixel, pixel_to_grid
from grids.grid_world import Grid_World
from grids.sparse_grid import SparseGrid
from map.cell import CellType
from simulation import Simulation
from utils import config


class SparseGridTest(unittest.TestCase):
    def test_sparse_storage_keyed_by_xy_supports_negative_and_distant_coords(self):
        grid = SparseGrid(CellType.EMPTY)
        self.assertTrue(grid.is_empty())
        self.assertTrue(grid.in_bounds(-9999, 9999))

        grid.add_wall(-15, -20)
        grid.add_evacuee(120, -45)
        grid.add_exit(0, 0)

        self.assertIn("-15,-20", grid.cells)
        self.assertIn("120,-45", grid.cells)
        self.assertIn("0,0", grid.cells)
        self.assertEqual(grid.get(-15, -20), CellType.WALL)
        self.assertEqual(grid.get(120, -45), CellType.EVACUEE)
        self.assertEqual(grid.get(0, 0), CellType.EXIT)
        self.assertEqual(grid.get(5, 5), CellType.EMPTY)

        grid.clear_cell(120, -45)
        self.assertNotIn("120,-45", grid.cells)
        self.assertEqual(grid.get(120, -45), CellType.EMPTY)

    def test_bounding_box_crop_with_two_cell_padding_and_remapping(self):
        grid = SparseGrid(CellType.EMPTY)
        # Main structure around (-10..10, -5..5)
        for x in range(-10, 11):
            grid.add_wall(x, -5)
            grid.add_wall(x, 5)
        for y in range(-5, 6):
            grid.add_wall(-10, y)
            grid.add_wall(10, y)
        grid.add_exit(10, 0)
        # Distant isolated evacuee in upper right
        grid.add_evacuee(45, -25)

        bounds = grid.get_bounding_box()
        self.assertEqual(bounds, (-10, 45, -25, 5))

        compiled, origin = grid.compile_to_map_grid(padding=2, fallback_size=(10, 10))
        # boundMinX = -10 - 2 = -12, boundMaxX = 45 + 2 = 47 => width = 60
        # boundMinY = -25 - 2 = -27, boundMaxY = 5 + 2 = 7 => height = 35
        self.assertEqual(origin, (-12, -27))
        self.assertEqual(compiled.width, 60)
        self.assertEqual(compiled.height, 35)

        # Verify remapped coordinates stay aligned relative to each other
        self.assertEqual(compiled.get(-10 - (-12), -5 - (-27)), CellType.WALL)
        self.assertEqual(compiled.get(10 - (-12), 0 - (-27)), CellType.EXIT)
        self.assertEqual(compiled.get(45 - (-12), -25 - (-27)), CellType.EVACUEE)
        # 2-cell padding border is empty
        for x in range(compiled.width):
            self.assertEqual(compiled.get(x, 0), CellType.EMPTY)
            self.assertEqual(compiled.get(x, compiled.height - 1), CellType.EMPTY)
        for y in range(compiled.height):
            self.assertEqual(compiled.get(0, y), CellType.EMPTY)
            self.assertEqual(compiled.get(compiled.width - 1, y), CellType.EMPTY)

    def test_empty_sparse_grid_compiles_to_10x10_fallback(self):
        grid = SparseGrid(CellType.EMPTY)
        compiled, origin = grid.compile_to_map_grid(padding=2, fallback_size=(10, 10))
        self.assertEqual((compiled.width, compiled.height), (10, 10))
        self.assertEqual(origin, (0, 0))
        for y in range(compiled.height):
            for x in range(compiled.width):
                self.assertEqual(compiled.get(x, y), CellType.EMPTY)


class EditorSimulationTransitionTest(unittest.TestCase):
    def setUp(self):
        self.saved_cam = (
            config.drawing_size,
            config.camera_offset_x,
            config.camera_offset_y,
        )

    def tearDown(self):
        config.drawing_size, config.camera_offset_x, config.camera_offset_y = self.saved_cam

    def test_editor_to_simulation_to_editor_preserves_infinite_state_and_stair_links(self):
        sim = Simulation()
        floor0 = SparseGrid(CellType.EMPTY)
        floor1 = SparseGrid(CellType.EMPTY)
        sim.grid_world.add_floor_from_map(floor0)
        sim.grid_world.add_floor_from_map(floor1)
        self.assertFalse(sim.grid_world.is_compiled_for_simulation)

        # Edit floor 0 in negative/positive coordinates
        sim.grid_world.set_active_floor(0)
        for x in range(-6, 7):
            place(sim, x, -4, Tool.WALL)
            place(sim, x, 4, Tool.WALL)
        for y in range(-4, 5):
            place(sim, -6, y, Tool.WALL)
            place(sim, 6, y, Tool.WALL)
        place(sim, 6, 0, Tool.EXIT)
        place(sim, -2, 0, Tool.STAIRS)
        place(sim, -1, 0, Tool.STAIRS)
        place(sim, 0, 2, Tool.EVACUEE)
        place(sim, 30, -20, Tool.EVACUEE)  # Distant isolated evacuee
        place(sim, 2, 1, Tool.DRONE)

        # Edit floor 1 at shifted coordinates
        sim.grid_world.set_active_floor(1)
        for x in range(10, 21):
            place(sim, x, 10, Tool.WALL)
            place(sim, x, 18, Tool.WALL)
        for y in range(10, 19):
            place(sim, 10, y, Tool.WALL)
            place(sim, 20, y, Tool.WALL)
        place(sim, 15, 14, Tool.STAIRS)
        place(sim, 16, 14, Tool.STAIRS)
        place(sim, 12, 12, Tool.EVACUEE)

        sim.grid_world.rebuild_changed_map_data()

        # Link stairs between floor 0 and floor 1 in editor coordinates
        s0 = sim.grid_world.stair_cluster_at(0, -2, 0)
        s1 = sim.grid_world.stair_cluster_at(1, 15, 14)
        self.assertIsNotNone(s0)
        self.assertIsNotNone(s1)
        sim.grid_world.connect_stair_clusters(s0, s1)

        # Set floor 0 camera and compile for simulation
        sim.grid_world.floors[0].view_drawing_size = 10
        sim.grid_world.floors[0].view_camera_offset_x = 400
        sim.grid_world.floors[0].view_camera_offset_y = 300

        origins = sim.grid_world.compile_for_simulation(padding=2, fallback_size=(10, 10))
        self.assertTrue(sim.grid_world.is_compiled_for_simulation)
        self.assertEqual(origins[0], (-8, -22))
        self.assertEqual(origins[1], (8, 8))

        # Camera offset shifted to keep exact same visual position
        self.assertEqual(sim.grid_world.floors[0].view_camera_offset_x, 400 + (-8) * 10)
        self.assertEqual(sim.grid_world.floors[0].view_camera_offset_y, 300 + (-22) * 10)

        # Stair links remain intact in compiled simulation coordinates
        sim_s0 = sim.grid_world.stair_cluster_at(0, -2 - (-8), 0 - (-22))
        sim_s1 = sim.grid_world.stair_cluster_at(1, 15 - 8, 14 - 8)
        self.assertIsNotNone(sim_s0)
        self.assertIsNotNone(sim_s1)
        self.assertEqual(
            sim.grid_world.floors[0].cluster_grid.clusters[sim_s0[1]].linked_to,
            sim_s1,
        )

        # Prepare simulation and verify entities at remapped coordinates
        sim.prepare()
        evac_coords = {(e.floor_id, e.grid_x, e.grid_y) for e in sim.evacuees}
        self.assertIn((0, 0 - (-8), 2 - (-22)), evac_coords)
        self.assertIn((0, 30 - (-8), -20 - (-22)), evac_coords)
        self.assertIn((1, 12 - 8, 12 - 8), evac_coords)

        # Place a hazard in simulation and return to editor
        sim.grid_world.set_temporary_wall(0, 5, 5, True)
        sim.grid_world.restore_editor_state()
        self.assertFalse(sim.grid_world.is_compiled_for_simulation)

        # Original infinite coordinates and distant point are intact
        self.assertEqual(sim.grid_world.floors[0].editor_grid.get(-6, -4), CellType.WALL)
        self.assertEqual(sim.grid_world.floors[0].editor_grid.get(30, -20), CellType.EVACUEE)
        self.assertEqual(sim.grid_world.floors[0].editor_grid.get(2, 1), CellType.DRONE)
        self.assertEqual(sim.grid_world.floors[1].editor_grid.get(12, 12), CellType.EVACUEE)

        # Camera offset restored to exact original editor position
        self.assertEqual(sim.grid_world.floors[0].view_camera_offset_x, 400)
        self.assertEqual(sim.grid_world.floors[0].view_camera_offset_y, 300)

        # Stair link restored in original editor coordinates
        ed_s0 = sim.grid_world.stair_cluster_at(0, -2, 0)
        ed_s1 = sim.grid_world.stair_cluster_at(1, 15, 14)
        self.assertEqual(
            sim.grid_world.floors[0].cluster_grid.clusters[ed_s0[1]].linked_to,
            ed_s1,
        )

    def test_mouse_edit_negative_coords_via_handle_map_editor(self):
        sim = Simulation()
        sim.grid_world.add_floor_from_map(SparseGrid(CellType.EMPTY))
        config.drawing_size = 10
        config.camera_offset_x = 500
        config.camera_offset_y = 400

        # Click at pixel corresponding to (-3, -2)
        px, py = grid_to_pixel(-3, -2)
        handle_map_editor(sim, (px + 2, py + 2), 1, Tool.WALL)
        self.assertEqual(sim.grid_world.active_editor_grid.get(-3, -2), CellType.WALL)

        # Right click erases it
        handle_map_editor(sim, (px + 2, py + 2), 3, Tool.WALL)
        self.assertEqual(sim.grid_world.active_editor_grid.get(-3, -2), CellType.EMPTY)

    def test_save_and_load_round_trip_preserves_infinite_coords_and_links(self):
        world = Grid_World()
        world.add_floor_from_map(SparseGrid(CellType.EMPTY))
        world.add_floor_from_map(SparseGrid(CellType.EMPTY))
        world.set_editor_cell(0, -25, -18, CellType.WALL)
        world.set_editor_cell(0, 40, -10, CellType.EVACUEE)
        world.set_editor_cell(0, -5, 3, CellType.STAIRS)
        world.set_editor_cell(1, 12, 14, CellType.STAIRS)
        world.rebuild_changed_map_data()

        s0 = world.stair_cluster_at(0, -5, 3)
        s1 = world.stair_cluster_at(1, 12, 14)
        world.connect_stair_clusters(s0, s1)

        data = world.to_dict()
        # JSON serializable
        payload = json.loads(json.dumps(data))

        restored = Grid_World()
        restored.from_dict(payload)
        self.assertFalse(restored.is_compiled_for_simulation)
        self.assertEqual(restored.floors[0].editor_grid.get(-25, -18), CellType.WALL)
        self.assertEqual(restored.floors[0].editor_grid.get(40, -10), CellType.EVACUEE)
        rs0 = restored.stair_cluster_at(0, -5, 3)
        rs1 = restored.stair_cluster_at(1, 12, 14)
        self.assertEqual(
            restored.floors[0].cluster_grid.clusters[rs0[1]].linked_to,
            rs1,
        )

    def test_legacy_json_loads_centered_around_origin(self):
        project_path = Path(__file__).resolve().parent.parent / "assets" / "project.json"
        if not project_path.exists():
            self.skipTest("assets/project.json not found")
        with open(project_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        world = Grid_World()
        world.from_dict(data)
        self.assertFalse(world.is_compiled_for_simulation)
        bounds = world.active_editor_grid.get_bounding_box()
        self.assertIsNotNone(bounds)
        min_x, max_x, min_y, max_y = bounds
        self.assertLess(min_x, 0)
        self.assertGreater(max_x, 0)
        self.assertLess(min_y, 0)
        self.assertGreater(max_y, 0)

    def test_draw_infinite_map_renders_dynamically(self):
        pygame.init()
        surf = pygame.Surface((400, 300))
        grid = SparseGrid(CellType.EMPTY)
        grid.add_wall(-5, -5)
        grid.add_evacuee(12, -3)
        grid.add_exit(0, 0)
        config.drawing_size = 10
        config.camera_offset_x = 200
        config.camera_offset_y = 150
        draw_infinite_map(surf, grid, show_grid=True)
        # Smoke check: pixel at (-5, -5) has wall color, empty area has EMPTY color
        wx, wy = grid_to_pixel(-5, -5)
        self.assertEqual(surf.get_at((wx + 5, wy + 5))[:3], (28, 30, 34))

    def test_link_and_unlink_stairs_in_editor_then_plan_routes(self):
        import pygame_gui

        from utils.program_context import ProgramContext

        ctx = ProgramContext()

        def click(button):
            event = pygame.event.Event(pygame_gui.UI_BUTTON_PRESSED, ui_element=button)
            ctx.state.handle_ui_event(ctx, event)

        ctx.state._action_new_blank_grid(ctx)
        self.addCleanup(setattr, ctx.window, "is_open", False)
        world = ctx.simulation.grid_world
        world.add_floor_from_map(SparseGrid(CellType.EMPTY))
        place(ctx.simulation, 0, 0, Tool.STAIRS)
        place(ctx.simulation, 2, 0, Tool.EXIT)
        ctx.state.on_floor_changed(ctx)
        first = world.stair_cluster_at(0, 0, 0)
        click(ctx.state._stair_link_buttons[first[1]])

        click(ctx.state._floor_tabs[1])
        place(ctx.simulation, 0, 0, Tool.STAIRS)
        place(ctx.simulation, 2, 0, Tool.DRONE)
        ctx.state.on_floor_changed(ctx)
        second = world.stair_cluster_at(1, 0, 0)
        px, py = grid_to_pixel(0, 0)
        ctx.state.handle_mouse(ctx, pygame.event.Event(
            pygame.MOUSEBUTTONDOWN, button=1, pos=(px + 1, py + 1)
        ))
        self.assertEqual(world._get_stair_cluster(first).linked_to, second)
        self.assertEqual(world._get_stair_cluster(second).linked_to, first)

        click(ctx.state._stair_unlink_buttons[second[1]])
        self.assertIsNone(world._get_stair_cluster(first).linked_to)
        self.assertIsNone(world._get_stair_cluster(second).linked_to)

        click(ctx.state._stair_link_buttons[second[1]])
        click(ctx.state._floor_tabs[0])
        click(ctx.state._stair_link_buttons[first[1]])
        self.assertIsNone(world.pending_stair_endpoint)
        self.assertEqual(world._get_stair_cluster(first).linked_to, second)

        click(ctx.state._nav_sim)
        self.assertEqual(ctx.state.name, "overview")
        route = ctx.drone_routes[ctx.simulation.drones[0]]
        self.assertEqual(route[0][0], 1)
        self.assertEqual(route[-1][0], 0)

    def test_program_context_blank_grid_and_state_round_trip(self):
        import pygame_gui

        from utils.program_context import ProgramContext

        ctx = ProgramContext()

        def click(button):
            event = pygame.event.Event(pygame_gui.UI_BUTTON_PRESSED, ui_element=button)
            ctx.state.handle_ui_event(ctx, event)

        try:
            ctx.state._action_new_blank_grid(ctx)
            self.assertEqual(ctx.state.name, "editor")
            self.assertFalse(ctx.simulation.grid_world.is_compiled_for_simulation)
            self.assertTrue(ctx.simulation.grid_world.active_editor_grid.is_empty())

            # Place wall at (-4, -3), exit at (4, 0), evacuee at (20, -15)
            place(ctx.simulation, -4, -3, Tool.WALL)
            place(ctx.simulation, 4, 0, Tool.EXIT)
            place(ctx.simulation, 20, -15, Tool.EVACUEE)
            ctx.state.render(ctx)

            click(ctx.state._nav_sim)
            self.assertEqual(ctx.state.name, "overview")
            self.assertFalse(ctx.simulation.started)
            self.assertEqual(ctx.state._btn_start.text, "Start")
            self.assertIsNotNone(ctx.state.drone_policy_dropdown)
            self.assertIsNotNone(ctx.state._routing_dropdown)
            self.assertEqual(ctx.state._nav_edit.text, "Edit Map")
            self.assertIsNone(ctx.state._btn_reset)
            self.assertIsNone(ctx.state._btn_finish)
            for key in (pygame.K_m, pygame.K_r, pygame.K_x):
                ctx.state.handle_key_event(ctx, key)
                self.assertEqual(ctx.state.name, "overview")
            self.assertTrue(ctx.simulation.grid_world.is_compiled_for_simulation)
            sim_grid = ctx.simulation.grid_world.map_grid
            # minX=-4, maxX=20 -> padded width = 20 - (-4) + 1 + 4 = 29
            # minY=-15, maxY=0 -> padded height = 0 - (-15) + 1 + 4 = 20
            self.assertEqual((sim_grid.width, sim_grid.height), (29, 20))
            ctx.state.render(ctx)

            click(ctx.state._speed_buttons[2.0])
            self.assertEqual(ctx.simulation_speed, 2.0)
            ctx.state.handle_key_event(ctx, pygame.K_SPACE)
            self.assertEqual(ctx.state.name, "simulation_running")
            self.assertTrue(ctx.simulation.started)
            self.assertEqual(ctx.state._btn_pause.text, "Pause")
            self.assertEqual(ctx.state._nav_edit.text, "Hazards Editor")
            self.assertFalse(ctx.state._nav_edit.is_enabled)
            click(ctx.state._nav_edit)
            ctx.state.handle_key_event(ctx, pygame.K_m)
            self.assertEqual(ctx.state.name, "simulation_running")
            ctx.state.render(ctx)
            ctx.state.update(ctx)
            step_count = ctx.simulation.step_count
            self.assertGreater(step_count, 0)

            click(ctx.state._btn_pause)
            self.assertEqual(ctx.state.name, "simulation_paused")
            self.assertEqual(ctx.state._btn_resume.text, "Resume")
            self.assertIsNone(ctx.state.drone_policy_dropdown)
            self.assertIsNone(ctx.state._routing_dropdown)
            self.assertEqual(ctx.state._nav_edit.text, "Hazards Editor")
            self.assertTrue(ctx.state._nav_edit.is_enabled)
            ctx.state.render(ctx)

            click(ctx.state._nav_edit)
            self.assertEqual(ctx.state.name, "simulation_editor")
            self.assertEqual(ctx.state._nav_edit.text, "Hazards Editor")
            world = ctx.simulation.grid_world
            hazard_cell = (10, 10)
            px, py = grid_to_pixel(*hazard_cell)
            event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(px + 1, py + 1))
            ctx.state.handle_mouse(ctx, event)
            self.assertTrue(world.temporary_wall_grid.get(*hazard_cell))
            click(ctx.state._btn_clear_hazards)
            self.assertFalse(world.temporary_wall_grid.get(*hazard_cell))
            ctx.state.handle_mouse(ctx, event)
            ctx.state.render(ctx)
            click(ctx.state._btn_done)
            self.assertEqual(ctx.state.name, "simulation_paused")
            self.assertEqual(ctx.simulation.step_count, step_count)
            self.assertTrue(world.temporary_wall_grid.get(*hazard_cell))

            click(ctx.state._btn_resume)
            self.assertEqual(ctx.state.name, "simulation_running")
            click(ctx.state._btn_reset)
            self.assertEqual(ctx.state.name, "overview")
            self.assertFalse(ctx.simulation.started)
            self.assertEqual(ctx.simulation.step_count, 0)
            self.assertFalse(world.temporary_wall_grid.get(*hazard_cell))

            click(ctx.state._btn_start)
            ctx.state.update(ctx)
            click(ctx.state._btn_finish)
            self.assertEqual(ctx.state.name, "results")
            self.assertEqual(ctx.state._btn_new_run.text, "New Run")
            click(ctx.state._btn_new_run)
            self.assertEqual(ctx.state.name, "overview")
            self.assertFalse(ctx.simulation.started)

            # Return to editor and verify uncropped coordinates
            click(ctx.state._nav_edit)
            self.assertEqual(ctx.state.name, "editor")
            self.assertFalse(ctx.simulation.grid_world.is_compiled_for_simulation)
            ed_grid = ctx.simulation.grid_world.active_editor_grid
            self.assertEqual(ed_grid.get(-4, -3), CellType.WALL)
            self.assertEqual(ed_grid.get(4, 0), CellType.EXIT)
            self.assertEqual(ed_grid.get(20, -15), CellType.EVACUEE)
            ctx.state.render(ctx)
        finally:
            if ctx.window is not None:
                ctx.window.is_open = False

    def test_floorplan_calibration_places_walls_centered_around_origin(self):
        from utils.program_context import ProgramContext
        from utils.program_state import CalibrationState

        plan_path = Path(__file__).resolve().parent.parent / "assets" / "plan_black_white.jpg"
        if not plan_path.exists():
            self.skipTest("assets/plan_black_white.jpg not found")

        ctx = ProgramContext()
        try:
            ctx.imported_image_path = str(plan_path)
            ctx.transition_to(CalibrationState())
            ctx.state._finish_and_generate(ctx)
            self.assertEqual(ctx.state.name, "editor")
            floor = ctx.simulation.grid_world.active_floor
            bounds = floor.editor_grid.get_bounding_box()
            self.assertIsNotNone(bounds)
            min_x, max_x, min_y, max_y = bounds
            self.assertLess(min_x, 0)
            self.assertGreater(max_x, 0)
            self.assertLess(min_y, 0)
            self.assertGreater(max_y, 0)
            gw, gh = floor.plan_grid_size
            self.assertEqual(floor.plan_origin, (-(gw // 2), -(gh // 2)))
            ctx.state.render(ctx)
        finally:
            if ctx.window is not None:
                ctx.window.is_open = False


def tearDownModule():
    pygame.quit()


if __name__ == "__main__":
    unittest.main()
