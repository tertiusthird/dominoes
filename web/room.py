"""Gerenciamento de salas 2v2, estado visual da mesa e inferência IA sem vazamento."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import secrets
import time
from typing import Any

import numpy as np
import torch

from domino.bots import baseline_action
from domino.game import CEDE, Game, KEEP, N_ACTIONS, PASS, REDEAL, TILES
from domino.match_equity import EQUITY_TABLE_6
from domino.observation import observe
from domino.pimc import NeuralPIMCPlayer
from domino.team_policy import TeamAgent, load_team

from .board2d import Board2D

DEFAULT_MODEL_PATH = Path(os.environ.get("DOMINO_MODEL_PATH", "models/ppo_256_champion"))
AI_LEVELS = ("ppo256", "ppo256_pimc", "tactical")
GAME_MODES = ("duo_vs_ai", "solo_vs_ai")

_SHARED_AGENT: TeamAgent | None = None
_SHARED_EQ_TABLE: np.ndarray = EQUITY_TABLE_6.copy()


def get_shared_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> tuple[TeamAgent, np.ndarray]:
    """Carrega o modelo campeão uma única vez em CPU (thread-safe em eval/no_grad)."""
    global _SHARED_AGENT, _SHARED_EQ_TABLE
    if _SHARED_AGENT is None:
        torch.set_num_threads(min(2, os.cpu_count() or 1))
        path = Path(model_path)
        if not path.with_suffix(".pt").exists():
            fallback = Path("runs/ppo_256_league_s42/latest")
            if fallback.with_suffix(".pt").exists():
                path = fallback
        agent, ckpt = load_team(path, device="cpu")
        agent.policy.eval()
        _SHARED_AGENT = agent
        if ckpt.get("equity_state") and "table" in ckpt["equity_state"]:
            _SHARED_EQ_TABLE = np.asarray(ckpt["equity_state"]["table"], dtype=np.float64)
    return _SHARED_AGENT, _SHARED_EQ_TABLE


def _tile_label(tile_id: int) -> str:
    a, b = TILES[tile_id]
    return f"{a}-{b}"


def _finish_label(kind: str) -> str:
    return {
        "normal": "Batida Simples (+1)",
        "carro": "Batida de Carro (+2)",
        "la_e_lo": "Lá-e-Lô (+3)",
        "cruzada": "Cruzada (+4)",
        "closed": "Jogo Fechado (+1)",
        "tie": "Empate no Fechamento (×2 próxima mão)",
        "six_doubles": "6 Carros na Mão (+1)",
        "redeal": "5 Carros — Nova Distribuição",
    }.get(kind, kind)


@dataclass
class SeatSlot:
    seat: int
    is_human: bool
    name: str
    token: str | None = None
    connected: bool = False


@dataclass
class DominoRoom:
    room_id: str
    mode: str = "duo_vs_ai"
    ai_level: str = "ppo256"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    slots: list[SeatSlot] = field(default_factory=list)
    game: Game | None = None
    started: bool = False
    board2d: Board2D = field(default_factory=Board2D)
    action_log: list[dict[str, Any]] = field(default_factory=list)
    last_hand_summary: dict[str, Any] | None = None
    just_ended_hand: bool = False
    session_stats: dict[str, Any] = field(default_factory=lambda: {
        "human_matches": 0,
        "ai_matches": 0,
        "history": [],
    })
    ai_states: dict[int, tuple] = field(default_factory=dict)
    ai_rounds: dict[int, int] = field(default_factory=dict)
    pimc_player: NeuralPIMCPlayer | None = None
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng())

    def __post_init__(self):
        if not self.slots:
            if self.mode == "solo_vs_ai":
                self.slots = [
                    SeatSlot(0, True, "Jogador 1"),
                    SeatSlot(1, False, "IA Direita"),
                    SeatSlot(2, False, "IA Parceira"),
                    SeatSlot(3, False, "IA Esquerda"),
                ]
            else:
                self.slots = [
                    SeatSlot(0, True, "Aguardando..."),
                    SeatSlot(1, False, "IA Direita"),
                    SeatSlot(2, True, "Aguardando parceiro..."),
                    SeatSlot(3, False, "IA Esquerda"),
                ]

    def _ai_display_name(self, seat: int) -> str:
        tag = {"ppo256": "PPO-256", "ppo256_pimc": "PPO-256 Mestre", "tactical": "Tactical"}.get(
            self.ai_level, "IA"
        )
        if seat == 2:
            return f"{tag} (Parceira)"
        return f"{tag} #{1 if seat == 1 else 2}"

    def _refresh_ai_names(self):
        for s in self.slots:
            if not s.is_human:
                s.name = self._ai_display_name(s.seat)

    def join(self, player_name: str, token: str | None = None) -> tuple[int | None, str, str]:
        """Retorna `(seat_or_None_if_spectator, token, role)`."""
        self.updated_at = time.time()
        clean_name = (player_name or "Jogador").strip()[:24] or "Jogador"

        # Reconexão via token existente.
        if token:
            for slot in self.slots:
                if slot.is_human and slot.token == token:
                    slot.name = clean_name
                    slot.connected = True
                    return slot.seat, token, "player"

        # Procura próximo assento humano livre (0 primeiro, depois 2).
        for slot in self.slots:
            if slot.is_human and slot.token is None:
                new_token = secrets.token_urlsafe(12)
                slot.token = new_token
                slot.name = clean_name
                slot.connected = True
                self._refresh_ai_names()
                if self.all_humans_joined() and not self.started:
                    self.start_new_match()
                return slot.seat, new_token, "player"

        # Sala cheia -> entra como espectador (sem ver mãos ocultas).
        spec_token = token or ("spec_" + secrets.token_urlsafe(10))
        return None, spec_token, "spectator"

    def seat_for_token(self, token: str | None) -> int | None:
        if not token:
            return None
        for slot in self.slots:
            if slot.is_human and slot.token == token:
                return slot.seat
        return None

    def set_connected(self, token: str | None, connected: bool):
        seat = self.seat_for_token(token)
        if seat is not None:
            self.slots[seat].connected = connected

    def all_humans_joined(self) -> bool:
        return all((not s.is_human) or (s.token is not None) for s in self.slots)

    def fill_partner_with_ai(self):
        """Permite ao criador iniciar imediatamente trocando o assento 2 vazio por IA."""
        slot2 = self.slots[2]
        if slot2.is_human and slot2.token is None:
            slot2.is_human = False
            self.mode = "solo_vs_ai"
            self._refresh_ai_names()
            if not self.started:
                self.start_new_match()

    def set_ai_level(self, ai_level: str):
        if ai_level not in AI_LEVELS:
            raise ValueError(f"Nível de IA inválido: {ai_level}")
        self.ai_level = ai_level
        self.pimc_player = None
        self._refresh_ai_names()
        self.updated_at = time.time()

    def _reset_ai_memory(self):
        self.ai_states.clear()
        self.ai_rounds.clear()
        if self.pimc_player is not None:
            self.pimc_player.reset()

    def start_new_match(self, seed: int | None = None):
        self._refresh_ai_names()
        match_seed = int(self.rng.integers(1, 2**31 - 1)) if seed is None else int(seed)
        self.game = Game(seed=match_seed, target=6)
        self.started = True
        self.board2d.reset()
        self.action_log = []
        self.last_hand_summary = None
        self.just_ended_hand = False
        self._reset_ai_memory()
        self._log_announcements()
        self.updated_at = time.time()

    def _log_announcements(self):
        if self.game is None:
            return
        for ev in self.game.history:
            if ev.kind == "announce":
                who = self.slots[ev.player].name
                self.action_log.append({
                    "seat": ev.player,
                    "player": who,
                    "text": f"sai obrigatório com o maior carro ({_tile_label(ev.tile)})",
                    "kind": "announce",
                })

    def is_ai_turn(self) -> bool:
        if not self.started or self.game is None or self.game.finished:
            return False
        return not self.slots[self.game.actor].is_human

    def compute_ai_action(self) -> int:
        assert self.game is not None and not self.game.finished
        seat = self.game.actor
        obs = observe(self.game, seat)
        legal = self.game.legal_actions()
        if len(legal) == 1:
            # Mantém o estado LSTM sincronizado mesmo em jogada forçada.
            if self.ai_level in ("ppo256", "ppo256_pimc"):
                agent, _ = get_shared_model()
                if self.ai_rounds.get(seat) != self.game.round_number:
                    self.ai_states.pop(seat, None)
                    self.ai_rounds[seat] = self.game.round_number
                agent.single_logits(obs, self.ai_states, seat)
            return int(legal[0])

        if self.ai_level == "tactical":
            return int(baseline_action(obs, "tactical", self.rng))

        agent, eq_table = get_shared_model()
        if self.ai_level == "ppo256_pimc":
            if self.pimc_player is None:
                self.pimc_player = NeuralPIMCPlayer(
                    agent,
                    equity_table=eq_table,
                    samples=16,
                    mode="neural_endgame",
                    max_hand_tiles=4,
                    max_total_tiles=14,
                    skip_confident=0.95,
                    prior_weight=0.04,
                )
            return int(self.pimc_player.act(obs, seat, self.game.round_number))

        if self.ai_rounds.get(seat) != self.game.round_number:
            self.ai_states.pop(seat, None)
            self.ai_rounds[seat] = self.game.round_number
        logits = agent.single_logits(obs, self.ai_states, seat)
        return int(logits.argmax().item())

    def apply_action(
        self,
        seat: int,
        action: int,
        turn: str | None = None,
        visual_side: int | None = None,
    ) -> dict[str, Any]:
        if not self.started or self.game is None:
            raise ValueError("A partida ainda não começou")
        if self.game.finished:
            raise ValueError("A partida já terminou")
        if self.game.actor != seat:
            raise ValueError("Não é a sua vez de jogar")
        action = int(action)
        if action not in self.game.legal_actions():
            raise ValueError("Jogada ilegal")

        self.updated_at = time.time()
        self.just_ended_hand = False
        g = self.game
        who = self.slots[seat].name
        old_heads = g.heads
        old_round = g.round_number
        old_results_len = len(g.results)
        pre_hands = [sorted(h) for h in g.hands]
        pre_sleep = sorted(g.sleep)

        # Atualiza a mesa 2D antes de chamar g.act (que pode iniciar nova mão).
        log_text = ""
        log_kind = "play"
        played_tile = -1
        if action == PASS:
            log_text = "passou a vez (toque)"
            log_kind = "pass"
        elif action == KEEP:
            log_text = "manteve a mão com 5 carros"
            log_kind = "special"
        elif action == REDEAL:
            log_text = "pediu nova distribuição (5 carros)"
            log_kind = "special"
        elif action == CEDE:
            log_text = "passou a saída para o parceiro"
            log_kind = "special"
        else:
            tile, side = divmod(action, 2)
            played_tile = tile
            # Quando as duas pontas têm o mesmo valor (ex.: após carro 6-6 ou duas pontas iguais),
            # permite ao humano encaixar fisicamente na ponta 1 e permuta as referências em board2d
            # para manter `board2d.ends[i].pip == g.heads[i]` 100% sincronizado com o motor!
            equal_heads = old_heads is not None and old_heads[0] == old_heads[1]
            use_side = int(visual_side) if (equal_heads and visual_side in (0, 1)) else side
            self.board2d.place_tile(tile, use_side, seat=seat, turn=turn)
            if equal_heads and use_side != side and self.board2d.ends is not None:
                self.board2d.ends[0], self.board2d.ends[1] = self.board2d.ends[1], self.board2d.ends[0]
            if old_heads is None:
                log_text = f"abriu com {_tile_label(tile)}"
            elif use_side == 0:
                log_text = f"jogou {_tile_label(tile)} na ponta ({old_heads[0]})"
            else:
                log_text = f"jogou {_tile_label(tile)} na ponta ({old_heads[1]})"

        self.action_log.append({"seat": seat, "player": who, "text": log_text, "kind": log_kind})
        if len(self.action_log) > 30:
            self.action_log = self.action_log[-30:]

        g.act(action)

        # Detecta fim de mão ou redeal.
        if action == REDEAL:
            self.last_hand_summary = {
                "round": old_round,
                "kind": "redeal",
                "title": _finish_label("redeal"),
                "team": None,
                "points": 0,
                "player_name": who,
                "final_board": [],
                "remaining_hands": None,
                "sleep": None,
            }
            self.board2d.reset()
            self.just_ended_hand = True
            self._reset_ai_memory()
            self._log_announcements()
        elif len(g.results) > old_results_len:
            res = g.results[old_results_len]
            if res["kind"] in ("closed", "tie"):
                rem_hands = res["revealed_hands"]
            else:
                rem_hands = [list(h) for h in pre_hands]
                if played_tile >= 0 and played_tile in rem_hands[seat]:
                    rem_hands[seat].remove(played_tile)
            self.last_hand_summary = {
                "round": res["round"],
                "kind": res["kind"],
                "title": _finish_label(res["kind"]),
                "team": res.get("team"),
                "points": res.get("points", 0),
                "multiplier": res.get("multiplier", 1),
                "pips": res.get("pips"),
                "player_name": self.slots[res["player"]].name if res.get("player") is not None else None,
                "scores": res.get("scores", g.scores.copy()),
                "final_board": self.board2d.snapshot(),
                "remaining_hands": [
                    {"seat": s, "name": self.slots[s].name, "tiles": [list(TILES[t]) for t in rem_hands[s]]}
                    for s in range(4)
                ],
                "sleep": [list(TILES[t]) for t in pre_sleep],
            }
            self.board2d.reset()
            self.just_ended_hand = True
            self._reset_ai_memory()
            if g.finished:
                if g.winner == 0:
                    self.session_stats["human_matches"] += 1
                else:
                    self.session_stats["ai_matches"] += 1
                self.session_stats["history"].append({
                    "match": len(self.session_stats["history"]) + 1,
                    "winner": g.winner,
                    "scores": g.scores.copy(),
                    "ai_level": self.ai_level,
                })
            else:
                self._log_announcements()

        return {"ok": True, "hand_ended": self.just_ended_hand, "finished": g.finished}

    def serialize_for(self, viewer_seat: int | None) -> dict[str, Any]:
        """Serializa o estado da sala **estritamente livre de vazamento** para o observador."""
        g = self.game
        base_seat = 0 if viewer_seat is None else viewer_seat
        # Perspectiva relativa: bottom=0, right=1, top=2 (parceiro), left=3.
        rel_seats = [(base_seat + offset) % 4 for offset in range(4)]

        seats_info = []
        for offset, s in enumerate(rel_seats):
            slot = self.slots[s]
            seats_info.append({
                "position": ("bottom", "right", "top", "left")[offset],
                "seat": s,
                "team": s % 2,
                "name": slot.name,
                "is_human": slot.is_human,
                "joined": (not slot.is_human) or (slot.token is not None),
                "connected": (not slot.is_human) or slot.connected,
                "hand_count": len(g.hands[s]) if g is not None else 0,
                "absent": [n for n in range(7) if g is not None and g.absent[s][n]],
                "is_turn": bool(g is not None and not g.finished and g.actor == s),
            })

        my_hand = []
        legal_actions: list[int] = []
        drop_slots: list[dict[str, Any]] = []
        if g is not None and viewer_seat is not None:
            my_hand = [
                {"id": t, "a": TILES[t][0], "b": TILES[t][1], "double": TILES[t][0] == TILES[t][1]}
                for t in sorted(g.hands[viewer_seat])
            ]
            if not g.finished and g.actor == viewer_seat:
                legal_actions = [int(a) for a in g.legal_actions()]
                equal_heads = g.heads is not None and g.heads[0] == g.heads[1]
                for a in legal_actions:
                    if a < 56:
                        drop_slots.extend(self.board2d.candidate_slots_for_action(a))
                        # Quando as duas pontas têm o mesmo valor, libera encaixe visual nos dois lados!
                        if equal_heads and (a % 2 == 0):
                            drop_slots.extend(self.board2d.candidate_slots_for_action(a, visual_side=1))

        return {
            "room_id": self.room_id,
            "mode": self.mode,
            "ai_level": self.ai_level,
            "started": self.started,
            "viewer_seat": viewer_seat,
            "viewer_team": (viewer_seat % 2) if viewer_seat is not None else None,
            "seats": seats_info,
            "my_hand": my_hand,
            "legal_actions": legal_actions,
            "drop_slots": drop_slots,
            "phase": g.phase if g is not None else "lobby",
            "round_number": g.round_number if g is not None else 0,
            "scores": g.scores.copy() if g is not None else [0, 0],
            "target": g.target if g is not None else 6,
            "multiplier": g.multiplier if g is not None else 1,
            "heads": list(g.heads) if (g is not None and g.heads is not None) else None,
            "public_sleep": [list(TILES[t]) for t in sorted(g.public_sleep)] if g is not None else [],
            "board_chain": self.board2d.snapshot(),
            "finished": bool(g.finished) if g is not None else False,
            "winner": g.winner if g is not None else None,
            "last_hand_summary": self.last_hand_summary,
            "action_log": self.action_log[-14:],
            "session_stats": self.session_stats,
            "can_fill_partner_with_ai": (
                not self.started
                and viewer_seat == 0
                and self.slots[2].is_human
                and self.slots[2].token is None
            ),
        }
