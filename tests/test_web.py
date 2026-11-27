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


def test_board2d_turns_zero_overlaps_and_pip_alignment():
    from domino.game import Game, TILES, tile_id
    from web.board2d import Board2D

    # Testa abertura, prolongamento reto e curvas para cima/baixo sem sobreposição.
    b = Board2D()
    t0 = b.place_tile(tile_id(6, 6), side=0, seat=0)
    assert t0["orient"] == "V" and t0["x"] == 0 and t0["y"] == 0

    t1 = b.place_tile(tile_id(6, 3), side=1, seat=1, turn="straight")
    assert t1["orient"] == "H" and t1["p0"] == 6 and t1["p1"] == 3

    # Curva para cima ("metade para cima") na ponta direita (3).
    t2 = b.place_tile(tile_id(3, 5), side=1, seat=2, turn="up")
    assert t2["orient"] == "V" and t2["p1"] == 3 and t2["p0"] == 5 and t2["y"] < t1["y"]

    # Curva para baixo na ponta esquerda (6).
    t3 = b.place_tile(tile_id(6, 1), side=0, seat=3, turn="straight")
    t4 = b.place_tile(tile_id(1, 4), side=0, seat=0, turn="down")
    assert t4["orient"] == "V" and t4["p0"] == 1 and t4["p1"] == 4 and t4["y"] > t3["y"]

    # Verifica zero sobreposição estrita entre todas as pedras em 25 mãos reais completas.
    for seed in range(25):
        g = Game(seed=500 + seed)
        b2 = Board2D()
        start_round = g.round_number
        while not g.finished and g.round_number == start_round:
            act = g.legal_actions()[0]
            if act < 56:
                slots = b2.candidate_slots_for_action(act)
                assert len(slots) >= 1
                tid, sd = divmod(act, 2)
                b2.place_tile(tid, sd, seat=g.actor, turn=slots[0]["turn"])
                # Confirma sincronismo das pontas com g.heads após g.act!
                g.act(act)
                if not g.finished and g.round_number == start_round:
                    assert b2.ends[0].pip == g.heads[0]
                    assert b2.ends[1].pip == g.heads[1]
            else:
                g.act(act)
        # Nenhuma dupla de pedras na mesa pode se sobrepor!
        placed = b2.snapshot()
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                a, c = placed[i]["bbox"], placed[j]["bbox"]
                overlap = a[0] < c[2] and a[2] > c[0] and a[1] < c[3] and a[3] > c[1]
                assert not overlap, f"Sobreposição na seed {seed}: {placed[i]} vs {placed[j]}"


def test_equal_heads_allows_both_visual_sides_and_preserves_sync():
    from domino.game import tile_id

    room = DominoRoom(room_id="EQ1", mode="duo_vs_ai", ai_level="tactical")
    room.join("A")
    room.join("B")
    # Força abertura com carro 6-6 no assento 1 e turno seguinte no assento 2 com 6-3.
    g = room.game
    t66 = tile_id(6, 6)
    t63 = tile_id(6, 3)
    t31 = tile_id(3, 1)
    g.hands[1] = {t66, tile_id(0, 0)}
    g.hands[2] = {t63, tile_id(0, 1)}
    g.hands[3] = {t31, tile_id(0, 2)}
    g.hands[0] = {tile_id(6, 2), tile_id(0, 3)}
    g.phase = "forced"
    g.forced_tile = t66
    g.actor = 1
    g.heads = None
    room.board2d.reset()

    room.apply_action(1, 2 * t66)
    assert g.heads == (6, 6) and g.actor == 2

    # Serialização para o jogador 2 deve oferecer encaixe nos DOIS lados (visual_side 0 e 1)!
    st2 = room.serialize_for(2)
    vsides = {s["visual_side"] for s in st2["drop_slots"] if s["tile"] == t63}
    assert vsides == {0, 1}

    # Jogador 2 escolhe fisicamente o lado direito (visual_side=1)!
    room.apply_action(2, 2 * t63, turn="straight", visual_side=1)
    assert room.board2d.tiles[-1]["x"] > 0  # colocado na direita!
    assert room.board2d.ends[0].pip == g.heads[0]
    assert room.board2d.ends[1].pip == g.heads[1]

    # Próximo jogador joga 3-1 encaixando no 3 (que agora está na direita) — deve continuar na direita!
    act3 = [a for a in g.legal_actions() if a // 2 == t31][0]
    room.apply_action(3, act3)
    assert room.board2d.tiles[-1]["x"] > room.board2d.tiles[-2]["x"]
    assert room.board2d.ends[0].pip == g.heads[0]
    assert room.board2d.ends[1].pip == g.heads[1]
