import pygame

from graphics.colors import Color, assignment_color
from graphics.renderer import cluster_color
from grids.cluster import ClusterType
from map.cell import CellType


class FloorMiniPreview:
    HEADER_H = 26
    PAD_X = 6
    PAD_BOTTOM = 6
    MAX_BODY_W = 248
    MAX_BODY_H = 164
    MIN_W = 196
    MIN_BODY_H = 84

    def __init__(self):
        self.is_open = False
        self.preview_floor_id = None
        self.manual_selection = False
        self._had_entities_on_preview = False
        self.pos_x = None
        self.pos_y = None
        self.is_dragging = False
        self.drag_offset = (0, 0)
        self.rect = pygame.Rect(0, 0, 0, 0)
        self._header_rect = pygame.Rect(0, 0, 0, 0)
        self._body_rect = pygame.Rect(0, 0, 0, 0)
        self._close_rect = pygame.Rect(0, 0, 0, 0)
        self._prev_rect = pygame.Rect(0, 0, 0, 0)
        self._next_rect = pygame.Rect(0, 0, 0, 0)
        self._cached_surface = None
        self._cached_key = None
        self._cache_nonce = 0

    def invalidate_cache(self):
        self._cache_nonce += 1
        self._cached_surface = None
        self._cached_key = None

    def close(self):
        self.is_open = False
        self.manual_selection = False
        self._had_entities_on_preview = False
        self.is_dragging = False
        self._cached_surface = None
        self._cached_key = None

    def reset(self):
        self.close()
        self.preview_floor_id = None
        self.pos_x = None
        self.pos_y = None
        self.rect = pygame.Rect(0, 0, 0, 0)

    def other_floor_ids(self, world):
        if world is None or not world.floors:
            return []
        return [fid for fid in sorted(world.floors.keys()) if fid != world.active_floor_id]

    def _ordered_after_active(self, world):
        if world is None or not world.floors:
            return []
        ordered = sorted(world.floors.keys())
        active = world.active_floor_id
        if active not in ordered:
            return ordered
        idx = ordered.index(active)
        return ordered[idx + 1 :] + ordered[:idx]

    def has_active_entities(self, simulation, floor_id):
        if simulation is None or floor_id is None:
            return False
        for evacuee in simulation.evacuees:
            if evacuee.floor_id == floor_id:
                return True
        for drone in simulation.drones:
            if drone.floor_id == floor_id:
                return True
        return False

    def _pick_default_floor(self, simulation):
        if simulation is None or simulation.grid_world is None:
            return None
        ordered = self._ordered_after_active(simulation.grid_world)
        if not ordered:
            return None
        for fid in ordered:
            if self.has_active_entities(simulation, fid):
                return fid
        return ordered[0]

    def toggle(self, simulation):
        if self.is_open:
            self.close()
            return False
        if simulation is None or simulation.grid_world is None:
            return False
        target = self._pick_default_floor(simulation)
        if target is None:
            return False
        self.preview_floor_id = target
        self.manual_selection = False
        self._had_entities_on_preview = self.has_active_entities(simulation, target)
        self.is_open = True
        self.invalidate_cache()
        return True

    def sync(self, simulation):
        if not self.is_open:
            return False
        if simulation is None or simulation.grid_world is None or len(simulation.grid_world.floors) <= 1:
            self.close()
            return True
        others = self.other_floor_ids(simulation.grid_world)
        if self.preview_floor_id not in others:
            target = self._pick_default_floor(simulation)
            if target is None:
                self.close()
                return True
            self.preview_floor_id = target
            self.manual_selection = False
            self._had_entities_on_preview = self.has_active_entities(simulation, target)
            self.invalidate_cache()
            return False

        currently_has = self.has_active_entities(simulation, self.preview_floor_id)
        if currently_has:
            self._had_entities_on_preview = True
        elif self._had_entities_on_preview:
            self.close()
            return True
        return False

    def cycle_floor(self, simulation, delta):
        if simulation is None or simulation.grid_world is None:
            return
        others = self.other_floor_ids(simulation.grid_world)
        if not others:
            self.close()
            return
        if self.preview_floor_id in others:
            idx = others.index(self.preview_floor_id)
            self.preview_floor_id = others[(idx + delta) % len(others)]
        else:
            self.preview_floor_id = others[0]
        self.manual_selection = True
        self._had_entities_on_preview = self.has_active_entities(simulation, self.preview_floor_id)
        self.invalidate_cache()

    def update_layout(self, screen_size, world, sidebar_w=280, top_bar_h=88):
        if not self.is_open or world is None or self.preview_floor_id not in world.floors:
            self.rect = pygame.Rect(0, 0, 0, 0)
            return
        floor = world.floors[self.preview_floor_id]
        gw = max(1, floor.map_grid.width)
        gh = max(1, floor.map_grid.height)
        scale = min(self.MAX_BODY_W / float(gw), self.MAX_BODY_H / float(gh))
        body_w = max(140, int(round(gw * scale)))
        body_h = max(self.MIN_BODY_H, int(round(gh * scale)))

        total_w = max(self.MIN_W, body_w + 2 * self.PAD_X)
        total_h = self.HEADER_H + body_h + self.PAD_BOTTOM

        screen_w, screen_h = screen_size
        canvas_w = max(100, screen_w - sidebar_w)
        min_x = 8
        max_x = max(min_x, canvas_w - total_w - 8)
        min_y = top_bar_h + 8
        max_y = max(min_y, screen_h - total_h - 8)

        if self.pos_x is None or self.pos_y is None:
            self.pos_x = canvas_w - total_w - 20
            self.pos_y = screen_h - 62 - total_h

        self.pos_x = max(min_x, min(max_x, int(self.pos_x)))
        self.pos_y = max(min_y, min(max_y, int(self.pos_y)))

        self.rect = pygame.Rect(self.pos_x, self.pos_y, total_w, total_h)
        self._header_rect = pygame.Rect(self.pos_x, self.pos_y, total_w, self.HEADER_H)
        self._close_rect = pygame.Rect(self.rect.right - 24, self.pos_y + 3, 20, 20)
        if len(world.floors) > 2:
            self._next_rect = pygame.Rect(self._close_rect.x - 24, self.pos_y + 3, 20, 20)
            self._prev_rect = pygame.Rect(self._next_rect.x - 22, self.pos_y + 3, 20, 20)
        else:
            self._next_rect = pygame.Rect(0, 0, 0, 0)
            self._prev_rect = pygame.Rect(0, 0, 0, 0)
        self._body_rect = pygame.Rect(
            self.pos_x + (total_w - body_w) // 2,
            self.pos_y + self.HEADER_H + 2,
            body_w,
            body_h,
        )

    def handle_mouse_down(self, pos, button, simulation):
        if not self.is_open or not self.rect.collidepoint(pos):
            return False
        if button == 1:
            if self._close_rect.collidepoint(pos):
                self.close()
                return True
            if self._prev_rect.width > 0 and self._prev_rect.collidepoint(pos):
                self.cycle_floor(simulation, -1)
                return True
            if self._next_rect.width > 0 and self._next_rect.collidepoint(pos):
                self.cycle_floor(simulation, 1)
                return True
            if self._header_rect.collidepoint(pos):
                self.is_dragging = True
                self.drag_offset = (pos[0] - self.rect.x, pos[1] - self.rect.y)
                return True
        return True

    def handle_mouse_motion(self, pos, screen_size, sidebar_w=280, top_bar_h=88):
        if not self.is_dragging or not self.is_open:
            return False
        screen_w, screen_h = screen_size
        canvas_w = max(100, screen_w - sidebar_w)
        min_x = 8
        max_x = max(min_x, canvas_w - self.rect.width - 8)
        min_y = top_bar_h + 8
        max_y = max(min_y, screen_h - self.rect.height - 8)
        self.pos_x = max(min_x, min(max_x, pos[0] - self.drag_offset[0]))
        self.pos_y = max(min_y, min(max_y, pos[1] - self.drag_offset[1]))
        self.rect.topleft = (self.pos_x, self.pos_y)
        return True

    def handle_mouse_up(self, button):
        if self.is_dragging and button == 1:
            self.is_dragging = False
            return True
        return self.is_open and self.rect.collidepoint(pygame.mouse.get_pos())

    def handle_mouse_wheel(self, pos):
        return self.is_open and self.rect.collidepoint(pos)

    def _build_body_surface(self, simulation, view_options, drone_routes, body_w, body_h):
        world = simulation.grid_world
        floor = world.floors[self.preview_floor_id]
        map_grid = floor.map_grid
        gw = max(1, map_grid.width)
        gh = max(1, map_grid.height)
        cell_px = max(2, min(6, max(body_w // gw, body_h // gh, 2)))

        raw = pygame.Surface((gw * cell_px, gh * cell_px))
        raw.fill(Color.EMPTY.value)

        temp_grid = getattr(floor, "temporary_wall_grid", None)
        wall_col = Color.WALL.value
        exit_col = Color.EXIT.value
        stairs_col = Color.STAIRS.value
        hazard_col = Color.TEMPORARY_WALL.value

        for y in range(gh):
            py = y * cell_px
            for x in range(gw):
                cell = map_grid.get(x, y)
                if cell == CellType.WALL:
                    pygame.draw.rect(raw, wall_col, (x * cell_px, py, cell_px, cell_px))
                elif cell == CellType.EXIT:
                    pygame.draw.rect(raw, exit_col, (x * cell_px, py, cell_px, cell_px))
                elif cell == CellType.STAIRS:
                    pygame.draw.rect(raw, stairs_col, (x * cell_px, py, cell_px, cell_px))

        if getattr(view_options, "show_clusters", False) and getattr(floor, "cluster_grid", None):
            cluster_grid = floor.cluster_grid
            cells = cluster_grid.grid
            cluster_overlay = pygame.Surface(raw.get_size(), pygame.SRCALPHA)
            for y in range(cells.height):
                for x in range(cells.width):
                    cid = cells.get(x, y)
                    if cid is None or cid < 0:
                        continue
                    ctype = cluster_grid.clusters[cid].type
                    col = (
                        Color.EXIT.value
                        if ctype is ClusterType.EXIT
                        else Color.STAIRS.value
                        if ctype is ClusterType.STAIRS
                        else Color.DOOR.value
                        if ctype is ClusterType.DOOR
                        else cluster_color(x, y)
                    )
                    pygame.draw.rect(cluster_overlay, (*col, 110), (x * cell_px, y * cell_px, cell_px, cell_px))
            raw.blit(cluster_overlay, (0, 0))

        if temp_grid is not None:
            for y in range(gh):
                py = y * cell_px
                for x in range(gw):
                    if temp_grid.get(x, y):
                        pygame.draw.rect(raw, hazard_col, (x * cell_px, py, cell_px, cell_px))

        if getattr(view_options, "show_drone_routes", False) and drone_routes:
            clusters = floor.cluster_grid.clusters
            for route in drone_routes.values():
                points = []
                for rfid, cid in route:
                    if rfid != self.preview_floor_id or not (0 <= cid < len(clusters)):
                        if len(points) >= 2:
                            pygame.draw.lines(raw, Color.DRONE.value, False, points, max(1, cell_px // 2))
                        points = []
                        continue
                    cx, cy = clusters[cid].get_centroid()
                    points.append((int(cx * cell_px + cell_px // 2), int(cy * cell_px + cell_px // 2)))
                if len(points) >= 2:
                    pygame.draw.lines(raw, Color.DRONE.value, False, points, max(1, cell_px // 2))

        show_assign = getattr(view_options, "show_assignments", False)
        dot_r = max(1, int(round(cell_px * 0.35)))
        for evacuee in simulation.evacuees:
            if evacuee.floor_id != self.preview_floor_id or getattr(evacuee, "in_stair_transit", False):
                continue
            col = assignment_color(evacuee.assigned_drone_id) if show_assign else Color.EVACUEE.value
            cx = evacuee.grid_x * cell_px + cell_px // 2
            cy = evacuee.grid_y * cell_px + cell_px // 2
            pygame.draw.circle(raw, col, (cx, cy), dot_r)

        drone_r = max(1, int(round(cell_px * 0.4)))
        for drone in simulation.drones:
            if drone.floor_id != self.preview_floor_id or getattr(drone, "in_stair_transit", False):
                continue
            col = assignment_color(drone.drone_id) if show_assign else (220, 20, 60)
            cx = drone.grid_x * cell_px + cell_px // 2
            cy = drone.grid_y * cell_px + cell_px // 2
            pygame.draw.circle(raw, col, (cx, cy), drone_r)

        if raw.get_size() == (body_w, body_h):
            return raw
        return pygame.transform.smoothscale(raw, (body_w, body_h))

    def render(self, screen, font, tiny_font, simulation, view_options, drone_routes, sidebar_w=280, top_bar_h=88):
        if not self.is_open or simulation is None or simulation.grid_world is None:
            return
        world = simulation.grid_world
        if self.sync(simulation):
            return
        self.update_layout(screen.get_size(), world, sidebar_w=sidebar_w, top_bar_h=top_bar_h)
        if self.rect.width <= 0:
            return

        cache_key = (
            self.preview_floor_id,
            simulation.step_count,
            self._body_rect.width,
            self._body_rect.height,
            bool(getattr(view_options, "show_clusters", False)),
            bool(getattr(view_options, "show_drone_routes", False)),
            bool(getattr(view_options, "show_assignments", False)),
            self._cache_nonce,
        )
        if self._cached_surface is None or self._cached_key != cache_key:
            self._cached_surface = self._build_body_surface(
                simulation,
                view_options,
                drone_routes,
                self._body_rect.width,
                self._body_rect.height,
            )
            self._cached_key = cache_key

        panel_surf = pygame.Surface((self.rect.width, self.rect.height), pygame.SRCALPHA)
        panel_surf.fill((*Color.BACKGROUND.value, 240))
        pygame.draw.rect(panel_surf, (*Color.CARD_BORDER.value, 255), panel_surf.get_rect(), 1, border_radius=8)
        header_bg = pygame.Rect(1, 1, self.rect.width - 2, self.HEADER_H - 1)
        pygame.draw.rect(panel_surf, (*Color.CARD_BG.value, 255), header_bg, border_top_left_radius=7, border_top_right_radius=7)
        pygame.draw.line(panel_surf, Color.DIVIDER.value, (1, self.HEADER_H), (self.rect.width - 2, self.HEADER_H), 1)
        screen.blit(panel_surf, self.rect.topleft)

        title_lbl = tiny_font.render(f"PREVIEW: FLOOR {self.preview_floor_id + 1}", True, Color.TEXT_PRIMARY.value)
        screen.blit(title_lbl, title_lbl.get_rect(left=self.rect.x + 10, centery=self._header_rect.centery))

        if self._prev_rect.width > 0:
            for r, txt in ((self._prev_rect, "<"), (self._next_rect, ">")):
                pygame.draw.rect(screen, Color.FLOORTABS_BG.value, r, border_radius=4)
                pygame.draw.rect(screen, Color.CARD_BORDER.value, r, 1, border_radius=4)
                s = tiny_font.render(txt, True, Color.TEXT_PRIMARY.value)
                screen.blit(s, s.get_rect(center=r.center))

        pygame.draw.rect(screen, Color.FLOORTABS_BG.value, self._close_rect, border_radius=4)
        pygame.draw.rect(screen, Color.TEMPORARY_WALL.value, self._close_rect, 1, border_radius=4)
        close_s = font.render("×", True, Color.TEXT_PRIMARY.value)
        screen.blit(close_s, close_s.get_rect(center=(self._close_rect.centerx, self._close_rect.centery - 1)))

        if self._cached_surface is not None:
            screen.blit(self._cached_surface, self._body_rect.topleft)
            pygame.draw.rect(screen, Color.CARD_BORDER.value, self._body_rect, 1)
