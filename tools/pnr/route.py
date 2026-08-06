#!/usr/bin/env python3
"""Simple 2-layer grid maze router for small analog blocks.

Routes the nets in a placed (un-routed) GDS.  Uses a 50 nm grid over Metal1
and Metal2.  Vias are dropped when changing layer.

Only run under the pip `klayout` module (headless).  KLayout's built-in router
is not available in that wheel, so this is a small custom replacement.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional
import json
import heapq
import math

import klayout.db as db

from pdk import PDK, get_pdk
from parse import Subckt


GRID_UM = 0.05           # 50 nm router grid
VIA_COST = 5.0           # A* cost for changing layer
MIN_WIDTH_UM = 0.20      # use 0.2 µm for both M1 and M2
VIA_SIZE_UM = 0.19
VIA_ENCLOSURE_UM = 0.05  # M1/M2 overhang around via cut


@dataclass
class RoutePoint:
    x: float  # µm
    y: float
    layer: int  # 0 = M1, 1 = M2


@dataclass
class NetRoute:
    name: str
    paths: List[List[RoutePoint]]  # each path is a sequence of points
    layer1_paths: List[db.Path]
    layer2_paths: List[db.Path]
    vias: List[db.Box]


class GridRouter:
    def __init__(
        self,
        pdk: PDK,
        bounds_um: Tuple[float, float, float, float],  # x_min, y_min, x_max, y_max
        obstacles: Dict[int, Set[Tuple[int, int]]],    # layer_idx -> set of (gx, gy)
        net_pins: Dict[str, List[Tuple[float, float, int]]],  # net -> (x_um, y_um, layer)
        grid_um: float = GRID_UM,
    ):
        self.pdk = pdk
        self.grid_um = grid_um
        self.x0, self.y0, self.x1, self.y1 = bounds_um
        self.gx0 = int(math.floor(self.x0 / grid_um))
        self.gy0 = int(math.floor(self.y0 / grid_um))
        self.gx1 = int(math.ceil(self.x1 / grid_um)) + 1
        self.gy1 = int(math.ceil(self.y1 / grid_um)) + 1
        self.nx = self.gx1 - self.gx0 + 1
        self.ny = self.gy1 - self.gy0 + 1
        self._old_gx0 = self.gx0
        self._old_gy0 = self.gy0

        # obstacle maps: layer_idx -> 2D bool
        self.obstacles: Dict[int, List[List[bool]]] = {}
        for layer_idx, pts in obstacles.items():
            grid = [[False] * self.ny for _ in range(self.nx)]
            for gx, gy in pts:
                if self._inside(gx, gy):
                    grid[gx - self.gx0][gy - self.gy0] = True
            self.obstacles[layer_idx] = grid

        self.net_pins = {
            net: [(self._gx(x), self._gy(y), layer) for (x, y, layer) in pins]
            for net, pins in net_pins.items()
        }

    def _inside(self, gx: int, gy: int) -> bool:
        return self.gx0 <= gx <= self.gx1 and self.gy0 <= gy <= self.gy1

    def _rebuild_obstacles(self):
        """Rebuild obstacle grids after bounds have been expanded."""
        self.nx = self.gx1 - self.gx0 + 1
        self.ny = self.gy1 - self.gy0 + 1
        new_obstacles: Dict[int, List[List[bool]]] = {}
        for layer_idx, old_grid in self.obstacles.items():
            new_grid = [[False] * self.ny for _ in range(self.nx)]
            old_gx0 = getattr(self, "_old_gx0", self.gx0)
            old_gy0 = getattr(self, "_old_gy0", self.gy0)
            for ox, row in enumerate(old_grid):
                for oy, val in enumerate(row):
                    if val:
                        gx = old_gx0 + ox
                        gy = old_gy0 + oy
                        if self._inside(gx, gy):
                            new_grid[gx - self.gx0][gy - self.gy0] = True
            new_obstacles[layer_idx] = new_grid
        self.obstacles = new_obstacles
        self._old_gx0 = self.gx0
        self._old_gy0 = self.gy0

    def _gx(self, x: float) -> int:
        return int(round(x / self.grid_um))

    def _gy(self, y: float) -> int:
        return int(round(y / self.grid_um))

    def _x(self, gx: int) -> float:
        return gx * self.grid_um

    def _y(self, gy: int) -> float:
        return gy * self.grid_um

    def route_all(self, net_order: Optional[List[str]] = None) -> Dict[str, NetRoute]:
        if net_order is None:
            net_order = list(self.net_pins.keys())
        routes: Dict[str, NetRoute] = {}
        for net in net_order:
            pins = self.net_pins.get(net)
            if not pins or len(pins) < 2:
                continue
            route = self._route_net(net, pins)
            routes[net] = route
            # Mark this net's grid cells as obstacles for later nets.
            self._mark_route(route)
        return routes

    def _route_net(self, net: str, pins: List[Tuple[int, int, int]]) -> NetRoute:
        # Build a minimum spanning tree over the pins via A*.
        connected = {pins[0]}
        remaining = set(pins[1:])
        all_paths: List[List[Tuple[int, int, int]]] = []
        while remaining:
            best_path = None
            best_target = None
            best_cost = float("inf")
            for target in remaining:
                for src in connected:
                    path, cost = self._astar(src, target)
                    if cost < best_cost:
                        best_cost = cost
                        best_path = path
                        best_target = target
            assert best_path is not None
            all_paths.append(best_path)
            connected.add(best_target)
            remaining.remove(best_target)

        # Convert to RoutePoints and split into per-layer db.Path objects.
        route_points = [[RoutePoint(self._x(gx), self._y(gy), layer) for (gx, gy, layer) in p]
                        for p in all_paths]
        layer1_paths, layer2_paths, vias = self._to_klayout_paths(route_points)
        return NetRoute(net, route_points, layer1_paths, layer2_paths, vias)

    def _astar(
        self,
        start: Tuple[int, int, int],
        goal: Tuple[int, int, int],
    ) -> Tuple[List[Tuple[int, int, int]], float]:
        # 3D A* on (gx, gy, layer)
        open_set: List[Tuple[float, int, int, int, int]] = []
        heapq.heappush(open_set, (0.0, 0, start[0], start[1], start[2]))
        g_score: Dict[Tuple[int, int, int], float] = {start: 0.0}
        came_from: Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]] = {start: None}
        closed: Set[Tuple[int, int, int]] = set()
        counter = 0

        while open_set:
            f, _, gx, gy, layer = heapq.heappop(open_set)
            state = (gx, gy, layer)
            if state in closed:
                continue
            closed.add(state)
            if state == goal:
                return self._reconstruct_path(state, came_from), g_score[state]

            for ng, cost in self._neighbors(gx, gy, layer):
                if ng in closed:
                    continue
                tentative = g_score[state] + cost
                if ng not in g_score or tentative < g_score[ng]:
                    g_score[ng] = tentative
                    came_from[ng] = state
                    h = self._heuristic(ng, goal)
                    counter += 1
                    heapq.heappush(open_set, (tentative + h, counter, ng[0], ng[1], ng[2]))

        raise RuntimeError(f"Could not route from {start} to {goal}")

    def _neighbors(self, gx: int, gy: int, layer: int) -> List[Tuple[Tuple[int, int, int], float]]:
        result: List[Tuple[Tuple[int, int, int], float]] = []
        for dx, dy, cost in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)):
            ngx, ngy = gx + dx, gy + dy
            if not self._inside(ngx, ngy):
                continue
            if self.obstacles[layer][ngx - self.gx0][ngy - self.gy0]:
                continue
            result.append(((ngx, ngy, layer), cost))
        # Via to other layer at same (x,y)
        other_layer = 1 - layer
        if not self.obstacles[other_layer][gx - self.gx0][gy - self.gy0]:
            result.append(((gx, gy, other_layer), VIA_COST))
        return result

    def _heuristic(self, a: Tuple[int, int, int], b: Tuple[int, int, int]) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) + (0 if a[2] == b[2] else VIA_COST)

    def _reconstruct_path(
        self,
        state: Tuple[int, int, int],
        came_from: Dict[Tuple[int, int, int], Optional[Tuple[int, int, int]]],
    ) -> List[Tuple[int, int, int]]:
        path = []
        cur: Optional[Tuple[int, int, int]] = state
        while cur is not None:
            path.append(cur)
            cur = came_from[cur]
        path.reverse()
        return path

    def _mark_route(self, route: NetRoute) -> None:
        for path in route.paths:
            for rp in path:
                gx, gy = self._gx(rp.x), self._gy(rp.y)
                if self._inside(gx, gy):
                    self.obstacles[rp.layer][gx - self.gx0][gy - self.gy0] = True

    def _to_klayout_paths(self, route_points: List[List[RoutePoint]]) -> Tuple[List[db.Path], List[db.Path], List[db.Box]]:
        layer1: List[db.Path] = []
        layer2: List[db.Path] = []
        vias: List[db.Box] = []
        width = int(round(MIN_WIDTH_UM * self.pdk.dbu))
        for path in route_points:
            # Simplify path to only corners (remove collinear points).
            simplified = self._simplify(path)
            # Split by layer.
            segments: List[List[RoutePoint]] = []
            cur_seg: List[RoutePoint] = []
            for rp in simplified:
                if not cur_seg or rp.layer == cur_seg[-1].layer:
                    cur_seg.append(rp)
                else:
                    segments.append(cur_seg)
                    cur_seg = [rp]
            if cur_seg:
                segments.append(cur_seg)

            for seg in segments:
                if len(seg) < 2:
                    continue
                pts = [db.Point(int(round(p.x * self.pdk.dbu)), int(round(p.y * self.pdk.dbu)))
                       for p in seg]
                p = db.Path(db.Point(pts[0]), db.Point(pts[-1]), width) \
                    if len(pts) == 2 else db.Path(pts, width)
                if seg[0].layer == 0:
                    layer1.append(p)
                else:
                    layer2.append(p)

            # Vias at layer transitions inside simplified path.
            for i in range(1, len(simplified)):
                if simplified[i-1].layer != simplified[i].layer:
                    vias.append(self._via_box(simplified[i].x, simplified[i].y))

        return layer1, layer2, vias

    def _simplify(self, path: List[RoutePoint]) -> List[RoutePoint]:
        if len(path) <= 2:
            return path
        out = [path[0]]
        for i in range(1, len(path) - 1):
            p0, p1, p2 = path[i-1], path[i], path[i+1]
            if p1.layer != p0.layer or p1.layer != p2.layer:
                out.append(p1)
                continue
            # Collinear if same x or same y
            if not ((p0.x == p1.x == p2.x) or (p0.y == p1.y == p2.y)):
                out.append(p1)
        out.append(path[-1])
        return out

    def _via_box(self, x: float, y: float) -> db.Box:
        """Return a db.Box (dbu) for a Via1 + enclosures."""
        d = self.pdk.dbu
        # Enclosure on both sides.
        half = (VIA_SIZE_UM + 2 * VIA_ENCLOSURE_UM) / 2.0
        x1 = int(round((x - half) * d))
        y1 = int(round((y - half) * d))
        x2 = int(round((x + half) * d))
        y2 = int(round((y + half) * d))
        return db.Box(x1, y1, x2, y2)


def load_placement(placement_json: Path) -> Tuple[PDK, dict, Path, Path]:
    data = json.loads(Path(placement_json).read_text())
    pdk = get_pdk(data["pdk"])
    unit_gds = Path(data["unit_cells_gds"])
    placed_gds = Path(data["placed_gds"])
    return pdk, data, unit_gds, placed_gds


def extract_obstacles(layout: db.Layout, top_cell_name: str, metal_layers: List[Tuple[int, int]], grid_um: float) -> Dict[int, Set[Tuple[int, int]]]:
    """Mark grid cells occupied by existing metal shapes in the placed layout."""
    obstacles: Dict[int, Set[Tuple[int, int]]] = {0: set(), 1: set()}  # M1, M2
    cell = layout.cell(top_cell_name)
    for layer_idx, (gds_layer, gds_datatype) in enumerate(metal_layers):
        li = layout.layer(gds_layer, gds_datatype)
        for shape in cell.shapes(li).each():
            bbox = shape.bbox()
            if bbox.empty():
                continue
            gx0 = int(math.floor(bbox.left * grid_um / layout.dbu))  # wrong
            # bbox is in dbu, divide by layout.dbu to get µm, then by grid_um.
            x0 = bbox.left / layout.dbu
            y0 = bbox.bottom / layout.dbu
            x1 = bbox.right / layout.dbu
            y1 = bbox.top / layout.dbu
            gx0 = int(math.floor(x0 / grid_um))
            gy0 = int(math.floor(y0 / grid_um))
            gx1 = int(math.ceil(x1 / grid_um))
            gy1 = int(math.ceil(y1 / grid_um))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    obstacles[layer_idx].add((gx, gy))
    return obstacles


def extract_pins(
    layout: db.Layout,
    top_cell_name: str,
    instances: List[dict],
    metal_layers: Dict[str, int],  # pin_name -> layer_idx (0 M1, 1 M2)
    grid_um: float,
) -> Dict[str, List[Tuple[float, float, int]]]:
    """Extract top-level pin positions from the TEXT 63/1 labels inside each cell instance."""
    net_pins: Dict[str, List[Tuple[float, float, int]]] = {}
    top = layout.cell(top_cell_name)
    text_layer = layout.layer(63, 1)

    for inst in top.each_inst():
        cell_name = inst.cell.name
        inst_name = None
        # Find matching instance name from placement JSON.
        for info in instances:
            if (info["cell_name"] == cell_name and
                    abs(info["x_um"] - inst.trans.disp.x / layout.dbu) < 1e-6 and
                    abs(info["y_um"] - inst.trans.disp.y / layout.dbu) < 1e-6):
                inst_name = info["name"]
                break
        if inst_name is None:
            continue
        info = next(i for i in instances if i["name"] == inst_name)
        for shape in inst.cell.shapes(text_layer).each():
            if not shape.is_text():
                continue
            label = shape.dtext.string
            # Translate by instance transformation (trans.disp is in dbu).
            trans = inst.trans
            x = shape.dtext.x + trans.disp.x / layout.dbu
            y = shape.dtext.y + trans.disp.y / layout.dbu
            # Map pin label to net.
            terminal = None
            for term, net in info["terminals"].items():
                if term == label:
                    terminal = term
                    break
            if terminal is None:
                continue
            net = info["terminals"][terminal]
            # Pin layer: S/D/G are on Metal1; B is on Substrate and skipped here.
            layer_idx = metal_layers.get(label, 0)
            net_pins.setdefault(net, []).append((x, y, layer_idx))
    return net_pins


def route_layout(placement_json: Path, out_gds: Path) -> db.Layout:
    pdk, data, unit_gds, placed_gds = load_placement(placement_json)
    layout = db.Layout()
    layout.read(str(placed_gds))
    top_name = data["subckt"] + "_placed"

    # Flatten a copy for obstacle extraction (cell shapes are inside unit cells).
    obs_layout = db.Layout()
    obs_layout.read(str(placed_gds))
    obs_top = obs_layout.cell(top_name)
    obs_top.flatten(-1, True)

    # Obstacles from Metal1 (8/0) and Metal2 (10/0) shapes.
    metal_layers = [(8, 0), (10, 0)]
    obstacles = extract_obstacles(obs_layout, top_name, metal_layers, GRID_UM)

    pin_layer_map = {"S": 0, "D": 0, "G": 0, "B": 0}
    net_pins = extract_pins(layout, top_name, data["instances"], pin_layer_map, GRID_UM)

    # Determine bounds.
    bbox = layout.cell(top_name).bbox()
    bounds = (
        bbox.left / layout.dbu - 1.0,
        bbox.bottom / layout.dbu - 1.0,
        bbox.right / layout.dbu + 1.0,
        bbox.top / layout.dbu + 1.0,
    )

    router = GridRouter(pdk, bounds, obstacles, net_pins, GRID_UM)
    # Route supplies first, then critical signals, then internal nodes.
    net_order = ["vdd", "vss", "clkbar", "clk", "inn", "inp", "outn", "outp", "P", "Q"]
    # Expand bounds to include any pins that might sit outside the bbox.
    for pins in net_pins.values():
        for gx, gy, _ in pins:
            router.gx0 = min(router.gx0, gx)
            router.gy0 = min(router.gy0, gy)
            router.gx1 = max(router.gx1, gx)
            router.gy1 = max(router.gy1, gy)
    router.gx0 = int(router.gx0)
    router.gy0 = int(router.gy0)
    router.gx1 = int(router.gx1)
    router.gy1 = int(router.gy1)
    # Re-initialise obstacle grids with expanded bounds.
    router._rebuild_obstacles()
    routes = router.route_all([n for n in net_order if n in net_pins])
    print(f"Routed {len(routes)} nets. Pins found: { {k: len(v) for k, v in net_pins.items()} }")

    top = layout.cell(top_name)
    m1_layer = layout.layer(8, 0)
    m2_layer = layout.layer(10, 0)
    via1_layer = layout.layer(19, 0)
    total_paths = 0
    for net, route in routes.items():
        print(f"  {net}: {len(route.layer1_paths)} M1 paths, {len(route.layer2_paths)} M2 paths, {len(route.vias)} vias")
        total_paths += len(route.layer1_paths) + len(route.layer2_paths)
        for p in route.layer1_paths:
            top.shapes(m1_layer).insert(p)
        for p in route.layer2_paths:
            top.shapes(m2_layer).insert(p)
        for box in route.vias:
            top.shapes(m1_layer).insert(box)
            cut = (box.right - box.left - 100) // 2
            top.shapes(via1_layer).insert(db.Box(box.left + cut, box.bottom + cut, box.right - cut, box.top - cut))
            top.shapes(m2_layer).insert(box)

    out_gds.parent.mkdir(parents=True, exist_ok=True)
    layout.write(str(out_gds))
    print(f"Wrote routed GDS: {out_gds} ({total_paths} path objects)")
    return layout


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: route.py <placement.json> [out.gds]")
        sys.exit(1)
    placement_json = Path(sys.argv[1])
    out_gds = Path(sys.argv[2]) if len(sys.argv) > 2 else placement_json.with_suffix(".routed.gds")
    route_layout(placement_json, out_gds)
