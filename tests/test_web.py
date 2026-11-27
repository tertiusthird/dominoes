"""Testes do servidor web 2v2: salas, privacidade sem vazamento, IA PPO-256 e WebSockets."""
from __future__ import annotations

from fastapi.testclient import TestClient

from web.room import DominoRoom
from web.server import app


def test_room_duo_join_zero_leakage_and_full_match():
    room = DominoRoom(room_id="TEST1", mode="duo_vs_ai", ai_level="ppo256")
    assert not room.started

    s0, t0, r0 = room.join("Alice")
    assert s0 == 0 and r0 == "player" and not room.started

    s2, t2, r2 = room.join("Bob")
    assert s2 == 2 and r2 == "player" and room.started

    # 3º usuário vira espectador sem receber nenhuma mão.
    s_spec, _, r_spec = room.join("Curioso")
    assert s_spec is None and r_spec == "spectator"

    st0 = room.serialize_for(0)
    st2 = room.serialize_for(2)
    st_spec = room.serialize_for(None)

    assert len(st0["my_hand"]) == 6
    assert len(st2["my_hand"]) == 6
    assert st_spec["my_hand"] == []
    # Mãos de Alice e Bob não se sobrepõem e espectador não vê ações legais.
    ids0 = {t["id"] for t in st0["my_hand"]}
    ids2 = {t["id"] for t in st2["my_hand"]}
    assert ids0.isdisjoint(ids2)
    assert st_spec["legal_actions"] == []

    # Perspectiva relativa: ambos se veem em "bottom" e o parceiro em "top".
    assert st0["seats"][0]["position"] == "bottom" and st0["seats"][0]["seat"] == 0
    assert st0["seats"][2]["position"] == "top" and st0["seats"][2]["seat"] == 2
    assert st2["seats"][0]["position"] == "bottom" and st2["seats"][0]["seat"] == 2
    assert st2["seats"][2]["position"] == "top" and st2["seats"][2]["seat"] == 0

    # Joga uma partida inteira (humanos escolhendo 1ª ação legal + IA PPO-256).
    steps = 0
    while not room.game.finished and steps < 500:
        actor = room.game.actor
        if room.is_ai_turn():
            act = room.compute_ai_action()
        else:
            act = room.game.legal_actions()[0]
        room.apply_action(actor, act)
        steps += 1
    assert room.game.finished
    assert room.session_stats["human_matches"] + room.session_stats["ai_matches"] == 1
    assert room.last_hand_summary is not None


def test_fastapi_http_and_websocket_duo_flow():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200

        res_c = client.post("/api/rooms", json={
            "player_name": "Tertius", "mode": "duo_vs_ai", "ai_level": "tactical"
        })
        assert res_c.status_code == 200
        c_data = res_c.json()
        rid = c_data["room_id"]
        t0 = c_data["token"]
        assert c_data["seat"] == 0 and c_data["state"]["started"] is False

        res_j = client.post(f"/api/rooms/{rid}/join", json={"player_name": "Amigo"})
        assert res_j.status_code == 200
        j_data = res_j.json()
        t2 = j_data["token"]
        assert j_data["seat"] == 2 and j_data["state"]["started"] is True

        with client.websocket_connect(f"/ws/{rid}?token={t0}") as ws0, \
             client.websocket_connect(f"/ws/{rid}?token={t2}") as ws2:
            msg0 = ws0.receive_json()
            msg2 = ws2.receive_json()
            assert msg0["type"] == "state" and msg2["type"] == "state"
            assert msg0["payload"]["viewer_seat"] == 0
            assert msg2["payload"]["viewer_seat"] == 2
            ws0.send_json({"type": "ping"})
            # Pode receber um broadcast de conexão antes do pong.
            got_pong = False
            for _ in range(4):
                m = ws0.receive_json()
                if m["type"] == "pong":
                    got_pong = True
                    break
            assert got_pong
