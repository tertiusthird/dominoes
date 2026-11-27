"""Servidor FastAPI + WebSockets para jogar Dominó Pernambucano 2v2 online contra o PPO-256."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import secrets
import string
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .room import AI_LEVELS, DominoRoom, GAME_MODES, get_shared_model

STATIC_DIR = Path(__file__).parent / "static"
ROOM_TTL_SECONDS = 6 * 3600
AI_THINK_DELAY = 0.45
HAND_END_PAUSE = 1.6


class CreateRoomRequest(BaseModel):
    player_name: str = "Jogador 1"
    mode: str = "duo_vs_ai"
    ai_level: str = "ppo256"


class JoinRoomRequest(BaseModel):
    player_name: str = "Jogador 2"
    token: str | None = None


class RoomManager:
    def __init__(self):
        self.rooms: dict[str, DominoRoom] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.connections: dict[str, dict[WebSocket, str | None]] = {}
        self.ai_tasks: dict[str, asyncio.Task] = {}

    def _new_code(self) -> str:
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        for _ in range(32):
            code = "".join(secrets.choice(alphabet) for _ in range(5))
            if code not in self.rooms:
                return code
        return secrets.token_hex(4).upper()

    def _prune_old_rooms(self):
        now = time.time()
        expired = [
            rid for rid, room in self.rooms.items()
            if (now - room.updated_at > ROOM_TTL_SECONDS) and not self.connections.get(rid)
        ]
        for rid in expired:
            self.rooms.pop(rid, None)
            self.locks.pop(rid, None)
            self.connections.pop(rid, None)
            task = self.ai_tasks.pop(rid, None)
            if task and not task.done():
                task.cancel()

    def create_room(self, player_name: str, mode: str, ai_level: str) -> tuple[DominoRoom, int | None, str, str]:
        self._prune_old_rooms()
        if mode not in GAME_MODES:
            raise HTTPException(status_code=400, detail=f"Modo inválido: {mode}")
        if ai_level not in AI_LEVELS:
            raise HTTPException(status_code=400, detail=f"Nível IA inválido: {ai_level}")
        room_id = self._new_code()
        room = DominoRoom(room_id=room_id, mode=mode, ai_level=ai_level)
        self.rooms[room_id] = room
        self.locks[room_id] = asyncio.Lock()
        self.connections[room_id] = {}
        seat, token, role = room.join(player_name)
        return room, seat, token, role

    def get_room(self, room_id: str) -> DominoRoom:
        rid = room_id.strip().upper()
        room = self.rooms.get(rid)
        if room is None:
            raise HTTPException(status_code=404, detail="Sala não encontrada")
        return room

    async def broadcast(self, room_id: str):
        room = self.rooms.get(room_id)
        if room is None:
            return
        conns = list(self.connections.get(room_id, {}).items())
        dead = []
        for ws, token in conns:
            seat = room.seat_for_token(token)
            try:
                await ws.send_json({"type": "state", "payload": room.serialize_for(seat)})
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.connections.get(room_id, {}).pop(ws, None)

    def schedule_ai(self, room_id: str):
        existing = self.ai_tasks.get(room_id)
        if existing is not None and not existing.done():
            return
        self.ai_tasks[room_id] = asyncio.create_task(self._run_ai_loop(room_id))

    async def _run_ai_loop(self, room_id: str):
        room = self.rooms.get(room_id)
        lock = self.locks.get(room_id)
        if room is None or lock is None:
            return
        while True:
            async with lock:
                if not room.is_ai_turn():
                    break
                pause = HAND_END_PAUSE if room.just_ended_hand else AI_THINK_DELAY
            await asyncio.sleep(pause)
            async with lock:
                if not room.is_ai_turn():
                    break
                seat = room.game.actor
                action = await asyncio.to_thread(room.compute_ai_action)
                room.apply_action(seat, action)
                await self.broadcast(room_id)


manager = RoomManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pré-carrega o modelo campeão em memória na inicialização para zero latência na 1ª jogada.
    try:
        await asyncio.to_thread(get_shared_model)
    except Exception as exc:
        print(f"[warn] Falha ao pré-carregar modelo: {exc}", flush=True)
    yield


app = FastAPI(title="Dominó Pernambucano 2v2 — IA PPO-256", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "rooms": len(manager.rooms)}


@app.post("/api/rooms")
async def create_room(req: CreateRoomRequest):
    room, seat, token, role = manager.create_room(req.player_name, req.mode, req.ai_level)
    if room.is_ai_turn():
        manager.schedule_ai(room.room_id)
    return {
        "room_id": room.room_id,
        "seat": seat,
        "token": token,
        "role": role,
        "state": room.serialize_for(seat),
    }


@app.get("/api/rooms/{room_id}")
async def get_room_info(room_id: str):
    room = manager.get_room(room_id)
    return {
        "room_id": room.room_id,
        "mode": room.mode,
        "ai_level": room.ai_level,
        "started": room.started,
        "players": [
            {"seat": s.seat, "name": s.name, "is_human": s.is_human, "joined": (not s.is_human) or (s.token is not None)}
            for s in room.slots
        ],
    }


@app.post("/api/rooms/{room_id}/join")
async def join_room(room_id: str, req: JoinRoomRequest):
    room = manager.get_room(room_id)
    async with manager.locks[room.room_id]:
        seat, token, role = room.join(req.player_name, req.token)
        await manager.broadcast(room.room_id)
        if room.is_ai_turn():
            manager.schedule_ai(room.room_id)
        return {
            "room_id": room.room_id,
            "seat": seat,
            "token": token,
            "role": role,
            "state": room.serialize_for(seat),
        }


@app.websocket("/ws/{room_id}")
async def room_ws(websocket: WebSocket, room_id: str, token: str | None = Query(default=None)):
    rid = room_id.strip().upper()
    room = manager.rooms.get(rid)
    if room is None:
        await websocket.close(code=4004, reason="Sala não encontrada")
        return
    await websocket.accept()
    manager.connections[rid][websocket] = token
    room.set_connected(token, True)
    try:
        async with manager.locks[rid]:
            await manager.broadcast(rid)
            if room.is_ai_turn():
                manager.schedule_ai(rid)

        while True:
            msg: dict[str, Any] = await websocket.receive_json()
            mtype = msg.get("type")
            if mtype == "ping":
                await websocket.send_json({"type": "pong"})
                continue
            async with manager.locks[rid]:
                seat = room.seat_for_token(token)
                if mtype == "action":
                    if seat is None:
                        await websocket.send_json({"type": "error", "message": "Espectadores não podem jogar"})
                        continue
                    try:
                        turn = msg.get("turn")
                        vside = msg.get("visual_side")
                        room.apply_action(
                            seat,
                            int(msg["action"]),
                            turn=str(turn) if turn else None,
                            visual_side=int(vside) if vside is not None else None,
                        )
                    except Exception as exc:
                        await websocket.send_json({"type": "error", "message": str(exc)})
                        continue
                    await manager.broadcast(rid)
                    if room.is_ai_turn():
                        manager.schedule_ai(rid)
                elif mtype == "new_match":
                    if seat is not None:
                        room.start_new_match()
                        await manager.broadcast(rid)
                        if room.is_ai_turn():
                            manager.schedule_ai(rid)
                elif mtype == "start_with_bot":
                    if seat == 0:
                        room.fill_partner_with_ai()
                        await manager.broadcast(rid)
                        if room.is_ai_turn():
                            manager.schedule_ai(rid)
                elif mtype == "change_ai":
                    if seat is not None:
                        try:
                            room.set_ai_level(str(msg.get("ai_level", "ppo256")))
                        except ValueError as exc:
                            await websocket.send_json({"type": "error", "message": str(exc)})
                            continue
                        await manager.broadcast(rid)
    except WebSocketDisconnect:
        pass
    finally:
        manager.connections.get(rid, {}).pop(websocket, None)
        room.set_connected(token, False)
        await manager.broadcast(rid)
