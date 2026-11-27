"""Motor de layout 2D livre para a mesa de dominó (coordenadas em meias-pedras inteiras).

Convenção de coordenadas:
- 1 meia-pedra = 2x2 unidades inteiras.
- Pedra horizontal ("H"): 4x2 unidades; p0 = esquerda, p1 = direita.
- Pedra vertical   ("V"): 2x4 unidades; p0 = cima,     p1 = baixo.
- Coordenadas puramente cosméticas: nunca influenciam `Game`, `observe` ou a IA.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from domino.game import TILES

DIR_VECTORS: dict[str, tuple[int, int]] = {
    "left": (-1, 0),
    "right": (1, 0),
    "up": (0, -1),
    "down": (0, 1),
}
VEC_TO_NAME: dict[tuple[int, int], str] = {v: k for k, v in DIR_VECTORS.items()}

# Limites suaves para auto-curva (jogadas da IA ou clique simples sem direção manual).
SOFT_MAX_X = 14
SOFT_MAX_Y = 6


@dataclass
class OpenEnd:
    hx: int
    hy: int
    dx: int
    dy: int
    pip: int
    from_double: bool
    tile_index: int


class Board2D:
    """Mantém as pedras posicionadas em 2D, detecta colisões e calcula encaixes válidos."""

    def __init__(self):
        self.tiles: list[dict[str, Any]] = []
        self.ends: list[OpenEnd] | None = None  # [left_end (side 0), right_end (side 1)]

    def reset(self):
        self.tiles = []
        self.ends = None

    def snapshot(self) -> list[dict[str, Any]]:
        return [dict(t) for t in self.tiles]

    def _overlaps(self, box_a: list[int], box_b: list[int], pad: int = 0) -> bool:
        return (
            box_a[0] - pad < box_b[2]
            and box_a[2] + pad > box_b[0]
            and box_a[1] - pad < box_b[3]
            and box_a[3] + pad > box_b[1]
        )

    def _collides(self, bbox: list[int], parent_idx: int, *, strict_spacing: bool = False) -> bool:
        for idx, existing in enumerate(self.tiles):
            pad = 0 if (idx == parent_idx or not strict_spacing) else 1
            if self._overlaps(bbox, existing["bbox"], pad=pad):
                return True
        return False

    def _compute_placement(
        self,
        tile_id: int,
        side: int,
        ndir: tuple[int, int],
        seat: int = -1,
    ) -> tuple[dict[str, Any], OpenEnd]:
        a, b = TILES[tile_id]
        is_double = a == b
        assert self.ends is not None
        end = self.ends[side]
        ndx, ndy = ndir
        same_dir = (ndx == end.dx and ndy == end.dy)

        # Ponto de contato na face externa da pedra-mãe.
        edge_offset = 2 if (end.from_double and not same_dir) else 1
        ax = end.hx + edge_offset * ndx
        ay = end.hy + edge_offset * ndy

        if is_double and same_dir:
            # Carro perpendicular clássico no prolongamento reto.
            cx = ax + ndx
            cy = ay + ndy
            orient = "V" if ndy == 0 else "H"
            bbox = [cx - 1, cy - 2, cx + 1, cy + 2] if orient == "V" else [cx - 2, cy - 1, cx + 2, cy + 1]
            placed = {
                "tile": tile_id,
                "x": cx,
                "y": cy,
                "orient": orient,
                "p0": a,
                "p1": b,
                "double": True,
                "seat": seat,
                "bbox": bbox,
            }
            new_end = OpenEnd(cx, cy, ndx, ndy, a, True, len(self.tiles))
            return placed, new_end

        # Pedra alinhada ao longo de ndir (inclui curva de 90° com pedra comum ou carro).
        matching = end.pip
        exposed = b if a == matching else a
        cx = ax + 2 * ndx
        cy = ay + 2 * ndy
        far_x = ax + 3 * ndx
        far_y = ay + 3 * ndy

        if ndy == 0:
            orient = "H"
            bbox = [cx - 2, cy - 1, cx + 2, cy + 1]
            p0, p1 = (matching, exposed) if ndx > 0 else (exposed, matching)
        else:
            orient = "V"
            bbox = [cx - 1, cy - 2, cx + 1, cy + 2]
            p0, p1 = (matching, exposed) if ndy > 0 else (exposed, matching)

        placed = {
            "tile": tile_id,
            "x": cx,
            "y": cy,
            "orient": orient,
            "p0": p0,
            "p1": p1,
            "double": is_double,
            "seat": seat,
            "bbox": bbox,
        }
        new_end = OpenEnd(far_x, far_y, ndx, ndy, exposed, False, len(self.tiles))
        return placed, new_end

    def _candidate_dirs(self, end: OpenEnd) -> list[tuple[str, tuple[int, int]]]:
        """Retorna direção reta + duas curvas de 90° possíveis."""
        straight = (end.dx, end.dy)
        if end.from_double:
            # Em um carro perpendicular, continua reto saindo pelo meio do carro.
            return [("straight", straight)]
        if end.dy == 0:
            perps = [("up", (0, -1)), ("down", (0, 1))]
        else:
            perps = [("left", (-1, 0)), ("right", (1, 0))]
        return [("straight", straight), *perps]

    def _auto_turn_order(self, end: OpenEnd, side: int) -> list[tuple[str, tuple[int, int]]]:
        """Ordena direções para auto-curva suave (IA e clique rápido)."""
        cands = self._candidate_dirs(end)
        if len(cands) == 1:
            return cands
        straight_pair = cands[0]
        perp1, perp2 = cands[1], cands[2]

        # Se indo horizontalmente e já perto da borda lateral, prefere curvar em S.
        if end.dy == 0 and abs(end.hx) >= SOFT_MAX_X:
            if end.hy > 2:
                preferred = [p for p in (perp1, perp2) if p[1][1] < 0] + [p for p in (perp1, perp2) if p[1][1] > 0]
            elif end.hy < -2:
                preferred = [p for p in (perp1, perp2) if p[1][1] > 0] + [p for p in (perp1, perp2) if p[1][1] < 0]
            else:
                # Ponta à direita (hx >= 0) desce; ponta à esquerda (hx < 0) sobe -> S natural!
                want_y = 1 if end.hx >= 0 else -1
                preferred = [p for p in (perp1, perp2) if p[1][1] == want_y] + [p for p in (perp1, perp2) if p[1][1] != want_y]
            return [*preferred, straight_pair]

        # Se já está andando na vertical e avançou 1+ pedra, dobra de volta para o centro horizontal.
        if end.dx == 0 and abs(end.hy) >= SOFT_MAX_Y:
            want_x = -1 if end.hx >= 0 else 1
            preferred = [p for p in (perp1, perp2) if p[1][0] == want_x] + [p for p in (perp1, perp2) if p[1][0] != want_x]
            return [*preferred, straight_pair]

        return [straight_pair, perp1, perp2]

    def candidate_slots_for_action(self, action: int, *, visual_side: int | None = None) -> list[dict[str, Any]]:
        """Retorna todos os encaixes 2D válidos (sem colisão) para uma ação legal `0..55`."""
        tile_id, logical_side = divmod(int(action), 2)
        side = logical_side if visual_side is None else int(visual_side)
        a, b = TILES[tile_id]
        is_double = a == b

        if self.ends is None:
            orient = "V" if is_double else "H"
            bbox = [-1, -2, 1, 2] if is_double else [-2, -1, 2, 1]
            return [{
                "action": int(action),
                "tile": tile_id,
                "side": logical_side,
                "visual_side": logical_side,
                "turn": "straight",
                "x": 0,
                "y": 0,
                "orient": orient,
                "p0": a,
                "p1": b,
                "double": is_double,
                "bbox": bbox,
                "default": True,
            }]

        end = self.ends[side]
        # Primeiro tenta com espaçamento estrito; se nenhum couber, relaxa para não-sobreposição simples.
        slots = []
        default_order = [t for t, _ in self._auto_turn_order(end, side)]
        for strict in (True, False):
            for turn_name, ndir in self._candidate_dirs(end):
                if any(s["turn"] == turn_name for s in slots):
                    continue
                placed, _ = self._compute_placement(tile_id, side, ndir)
                if not self._collides(placed["bbox"], end.tile_index, strict_spacing=strict):
                    slots.append({
                        "action": int(action),
                        "tile": tile_id,
                        "side": logical_side,
                        "visual_side": side,
                        "turn": turn_name,
                        "x": placed["x"],
                        "y": placed["y"],
                        "orient": placed["orient"],
                        "p0": placed["p0"],
                        "p1": placed["p1"],
                        "double": placed["double"],
                        "bbox": placed["bbox"],
                        "default": False,
                    })
            if slots:
                break

        # Fallback extremo: garante ao menos o prolongamento reto mesmo em tabuleiros muito densos.
        if not slots:
            placed, _ = self._compute_placement(tile_id, side, (end.dx, end.dy))
            slots.append({
                "action": int(action),
                "tile": tile_id,
                "side": logical_side,
                "visual_side": side,
                "turn": "straight",
                "x": placed["x"],
                "y": placed["y"],
                "orient": placed["orient"],
                "p0": placed["p0"],
                "p1": placed["p1"],
                "double": placed["double"],
                "bbox": placed["bbox"],
                "default": True,
            })

        # Marca qual slot é o padrão (usado por clique simples).
        chosen_default = None
        for pref in default_order:
            for s in slots:
                if s["turn"] == pref:
                    chosen_default = s
                    break
            if chosen_default is not None:
                break
        if chosen_default is not None:
            chosen_default["default"] = True
        else:
            slots[0]["default"] = True
        return slots

    def place_tile(self, tile_id: int, side: int, seat: int, turn: str | None = None) -> dict[str, Any]:
        """Posiciona a pedra no tabuleiro 2D respeitando `turn` (se válido e sem colisão)."""
        a, b = TILES[tile_id]
        is_double = a == b
        if self.ends is None:
            orient = "V" if is_double else "H"
            bbox = [-1, -2, 1, 2] if is_double else [-2, -1, 2, 1]
            placed = {
                "tile": tile_id,
                "x": 0,
                "y": 0,
                "orient": orient,
                "p0": a,
                "p1": b,
                "double": is_double,
                "seat": seat,
                "bbox": bbox,
            }
            self.tiles = [placed]
            if is_double:
                self.ends = [
                    OpenEnd(0, 0, -1, 0, a, True, 0),
                    OpenEnd(0, 0, 1, 0, b, True, 0),
                ]
            else:
                self.ends = [
                    OpenEnd(-1, 0, -1, 0, a, False, 0),
                    OpenEnd(1, 0, 1, 0, b, False, 0),
                ]
            return placed

        end = self.ends[side]
        cands_map = dict(self._candidate_dirs(end))

        # 1) Se o jogador humano escolheu uma direção específica (arrastando para cima/baixo/reto).
        if turn and turn in cands_map:
            placed, new_end = self._compute_placement(tile_id, side, cands_map[turn], seat=seat)
            if not self._collides(placed["bbox"], end.tile_index, strict_spacing=False):
                self.tiles.append(placed)
                self.ends[side] = new_end
                return placed

        # 2) Auto-roteamento sem colisão (com espaçamento preferencial, depois relaxado).
        ordered = self._auto_turn_order(end, side)
        for strict in (True, False):
            for _, ndir in ordered:
                placed, new_end = self._compute_placement(tile_id, side, ndir, seat=seat)
                if not self._collides(placed["bbox"], end.tile_index, strict_spacing=strict):
                    self.tiles.append(placed)
                    self.ends[side] = new_end
                    return placed

        # 3) Fallback extremo.
        placed, new_end = self._compute_placement(tile_id, side, (end.dx, end.dy), seat=seat)
        self.tiles.append(placed)
        self.ends[side] = new_end
        return placed
