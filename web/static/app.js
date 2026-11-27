const PASS = 56, KEEP = 57, REDEAL = 58, CEDE = 59;

// Posições (0..8 numa grade 3x3) para cada valor 0..6 de dominó.
const PIP_LAYOUTS = {
  0: [],
  1: [4],
  2: [0, 8],
  3: [0, 4, 8],
  4: [0, 2, 6, 8],
  5: [0, 2, 4, 6, 8],
  6: [0, 2, 3, 5, 6, 8],
};

const appState = {
  roomId: null,
  token: null,
  seat: null,
  ws: null,
  gameState: null,
  selectedTileId: null,
  dismissedSummaryRound: null,
  reconnectTimer: null,
  pingTimer: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 2400) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), ms);
}

function buildHalf(val) {
  const half = document.createElement("div");
  half.className = "domino-half";
  const active = new Set(PIP_LAYOUTS[val] || []);
  for (let i = 0; i < 9; i++) {
    const cell = document.createElement("span");
    if (active.has(i)) cell.className = "pip";
    half.appendChild(cell);
  }
  return half;
}

function createDominoEl(a, b, variant = "horizontal") {
  const tile = document.createElement("div");
  tile.className = `domino-tile ${variant}`;
  tile.appendChild(buildHalf(a));
  tile.appendChild(buildHalf(b));
  return tile;
}

function saveSession(roomId, token, name) {
  localStorage.setItem("domino_name", name);
  localStorage.setItem(`domino_token_${roomId}`, token);
}

function getSavedToken(roomId) {
  return localStorage.getItem(`domino_token_${roomId}`);
}

function inviteUrl(roomId) {
  const u = new URL(window.location.href);
  u.search = `?room=${encodeURIComponent(roomId)}`;
  return u.toString();
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    showToast("Link copiado! Envie para seu amigo.");
  } catch {
    showToast("Copie o código: " + appState.roomId);
  }
}

async function createRoom() {
  const player_name = $("player-name").value.trim() || "Jogador 1";
  const mode = $("game-mode").value;
  const ai_level = $("ai-level").value;
  $("lobby-error").classList.add("hidden");
  try {
    const res = await fetch("/api/rooms", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ player_name, mode, ai_level }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Erro ao criar sala");
    enterRoom(data.room_id, data.token, data.seat, player_name, data.state);
  } catch (err) {
    $("lobby-error").textContent = err.message;
    $("lobby-error").classList.remove("hidden");
  }
}

async function joinRoom(roomCode) {
  const rid = (roomCode || "").trim().toUpperCase();
  if (!rid) {
    $("lobby-error").textContent = "Digite o código da sala.";
    $("lobby-error").classList.remove("hidden");
    return;
  }
  const player_name = $("player-name").value.trim() || "Jogador 2";
  const token = getSavedToken(rid);
  $("lobby-error").classList.add("hidden");
  try {
    const res = await fetch(`/api/rooms/${encodeURIComponent(rid)}/join`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ player_name, token }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Sala não encontrada");
    enterRoom(data.room_id, data.token, data.seat, player_name, data.state);
  } catch (err) {
    $("lobby-error").textContent = err.message;
    $("lobby-error").classList.remove("hidden");
  }
}

function enterRoom(roomId, token, seat, name, initialState) {
  appState.roomId = roomId;
  appState.token = token;
  appState.seat = seat;
  appState.selectedTileId = null;
  saveSession(roomId, token, name);
  const newUrl = `?room=${encodeURIComponent(roomId)}`;
  window.history.replaceState({}, "", newUrl);

  $("lobby-screen").classList.add("hidden");
  $("game-screen").classList.remove("hidden");
  if (initialState) renderState(initialState);
  connectWebSocket();
}

function connectWebSocket() {
  if (appState.ws) {
    appState.ws.onclose = null;
    appState.ws.close();
  }
  clearTimeout(appState.reconnectTimer);
  clearInterval(appState.pingTimer);

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${window.location.host}/ws/${encodeURIComponent(appState.roomId)}?token=${encodeURIComponent(appState.token || "")}`;
  const ws = new WebSocket(url);
  appState.ws = ws;

  ws.onopen = () => {
    $("conn-dot").className = "conn-dot online";
    appState.pingTimer = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "ping" }));
    }, 25000);
  };

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "state") {
      renderState(msg.payload);
    } else if (msg.type === "error") {
      showToast(msg.message);
    }
  };

  ws.onclose = () => {
    $("conn-dot").className = "conn-dot offline";
    clearInterval(appState.pingTimer);
    if (appState.roomId) {
      appState.reconnectTimer = setTimeout(connectWebSocket, 1800);
    }
  };
}

function sendWS(payload) {
  if (appState.ws && appState.ws.readyState === WebSocket.OPEN) {
    appState.ws.send(JSON.stringify(payload));
  }
}

function playAction(actionId) {
  appState.selectedTileId = null;
  sendWS({ type: "action", action: actionId });
}

function renderSeatCard(elId, seatInfo, isViewer) {
  const el = $(elId);
  el.className = `player-card ${isViewer ? "player-self" : ""} ${seatInfo.is_turn ? "active-turn" : ""}`;
  const teamLabel = seatInfo.team === 0 ? "Humanos" : "IA";
  const statusDot = !seatInfo.joined ? "⏳" : seatInfo.connected ? "" : " (offline)";
  const backs = !isViewer ? `<div class="tile-backs">${"<span class='tile-back'></span>".repeat(seatInfo.hand_count)}</div>` : "";
  const absent = seatInfo.absent && seatInfo.absent.length
    ? `<div class="absent-row">Passou em: ${seatInfo.absent.join(", ")}</div>`
    : "";
  el.innerHTML = `
    <div class="player-name">
      <span>${escapeHtml(seatInfo.name)}${statusDot}</span>
      <span class="team-tag t${seatInfo.team}">${teamLabel}</span>
    </div>
    <div class="player-meta">
      <span>${seatInfo.hand_count} pedra${seatInfo.hand_count === 1 ? "" : "s"}</span>
      <span>${seatInfo.is_turn ? "● Sua vez" : ""}</span>
    </div>
    ${backs}
    ${absent}
  `;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderState(st) {
  appState.gameState = st;
  $("hdr-room-code").textContent = st.room_id;
  $("score-0").textContent = st.scores[0];
  $("score-1").textContent = st.scores[1];
  $("round-label").textContent = st.started ? `Mão ${st.round_number}` : "Sala";
  $("session-pill").textContent = `Sessão ${st.session_stats.human_matches}–${st.session_stats.ai_matches}`;
  $("ingame-ai-level").value = st.ai_level;

  if (st.multiplier > 1) {
    $("mult-badge").textContent = `×${st.multiplier}`;
    $("mult-badge").classList.remove("hidden");
  } else {
    $("mult-badge").classList.add("hidden");
  }

  // Render 4 assentos relativos.
  for (const seatInfo of st.seats) {
    const id = `seat-${seatInfo.position}-card`;
    renderSeatCard(id, seatInfo, seatInfo.position === "bottom" && st.viewer_seat !== null);
  }

  // Waiting overlay.
  if (!st.started) {
    $("waiting-box").classList.remove("hidden");
    $("wait-code").textContent = st.room_id;
    $("invite-url-input").value = inviteUrl(st.room_id);
    $("btn-start-with-bot").classList.toggle("hidden", !st.can_fill_partner_with_ai);
  } else {
    $("waiting-box").classList.add("hidden");
  }

  // Match over overlay.
  if (st.finished) {
    $("match-over-box").classList.remove("hidden");
    const won = st.winner === 0;
    $("match-over-title").textContent = won ? "Vitória da Dupla Humana! 🏆" : "Vitória da IA PPO-256 🤖";
    $("match-over-sub").textContent = `Placar final: Humanos ${st.scores[0]} × ${st.scores[1]} IA  •  Sessão: ${st.session_stats.human_matches}–${st.session_stats.ai_matches}`;
  } else {
    $("match-over-box").classList.add("hidden");
  }

  // Phase banner.
  const turnSeat = st.seats.find((s) => s.is_turn);
  const isMyTurn = st.viewer_seat !== null && st.legal_actions.length > 0;
  const banner = $("phase-banner");
  banner.className = `phase-banner ${isMyTurn ? "your-turn" : ""}`;
  if (!st.started) {
    banner.textContent = "Aguardando jogadores...";
  } else if (st.finished) {
    banner.textContent = "Partida encerrada";
  } else if (isMyTurn) {
    if (st.phase === "five") banner.textContent = "Você tem 5 carros! Escolha manter ou redistribuir.";
    else if (st.phase === "forced") banner.textContent = "Sua vez: abra com o maior carro obrigatório.";
    else if (st.phase === "open") banner.textContent = "Sua vez de abrir a mão (ou ceder ao parceiro).";
    else if (st.legal_actions.includes(PASS)) banner.textContent = "Sem encaixe — passe a vez (toque).";
    else banner.textContent = "Sua vez! Clique em uma pedra destacada.";
  } else if (turnSeat) {
    banner.textContent = `Vez de ${turnSeat.name}...`;
  }

  // Public sleep (carros no dorme anunciados).
  if (st.public_sleep && st.public_sleep.length > 0) {
    $("public-sleep-badge").textContent = `Dorme anunciado: ${st.public_sleep.map((p) => `${p[0]}-${p[1]}`).join(", ")}`;
    $("public-sleep-badge").classList.remove("hidden");
  } else {
    $("public-sleep-badge").classList.add("hidden");
  }

  // Board chain.
  const chainEl = $("board-chain");
  chainEl.innerHTML = "";
  if (!st.board_chain || st.board_chain.length === 0) {
    const hint = document.createElement("span");
    hint.className = "empty-board-hint";
    hint.textContent = st.started ? "Mesa vazia — aguardando saída" : "";
    chainEl.appendChild(hint);
  } else {
    for (const item of st.board_chain) {
      const variant = item.double ? "vertical" : "horizontal";
      chainEl.appendChild(createDominoEl(item.left, item.right, variant));
    }
  }

  // Hand summary (fim da mão anterior).
  const hs = st.last_hand_summary;
  if (hs && appState.dismissedSummaryRound !== hs.round) {
    $("hand-summary").classList.remove("hidden");
    $("hs-title").textContent = `Mão ${hs.round}: ${hs.title}`;
    const teamText = hs.team === 0 ? "Humanos" : hs.team === 1 ? "IA" : "";
    const ptsText = hs.points > 0 ? `${teamText} ganharam +${hs.points} ponto(s)` : (hs.player_name ? `${hs.player_name}` : "Empate — próxima mão dobrada!");
    const pipsText = hs.pips ? ` | Pontos nas mãos: [${hs.pips.join(", ")}]` : "";
    $("hs-detail").textContent = ptsText + pipsText;
    const hsHands = $("hs-hands");
    hsHands.innerHTML = "";
    if (hs.remaining_hands) {
      for (const rh of hs.remaining_hands) {
        const div = document.createElement("div");
        div.className = "hs-player";
        div.innerHTML = `<span>${escapeHtml(rh.name)}:</span>`;
        if (rh.tiles.length === 0) {
          div.innerHTML += "<strong>Bateu!</strong>";
        } else {
          for (const [a, b] of rh.tiles) div.appendChild(createDominoEl(a, b, "mini-tile"));
        }
        hsHands.appendChild(div);
      }
    }
  } else {
    $("hand-summary").classList.add("hidden");
  }

  // Render my hand & legal buttons.
  renderHandAndActions(st);

  // Action log.
  const logEl = $("action-log");
  logEl.innerHTML = "";
  for (const item of (st.action_log || []).slice().reverse()) {
    const span = document.createElement("span");
    span.className = "log-item";
    span.innerHTML = `<strong>${escapeHtml(item.player)}</strong> ${escapeHtml(item.text)}`;
    logEl.appendChild(span);
  }
}

function renderHandAndActions(st) {
  const legal = new Set(st.legal_actions || []);
  const handEl = $("my-hand");
  const barEl = $("action-bar");
  handEl.innerHTML = "";
  barEl.innerHTML = "";

  // Drop buttons esquerda/direita (visíveis se uma pedra com 2 encaixes estiver selecionada).
  const sel = appState.selectedTileId;
  const bothSidesSelected = sel !== null && legal.has(2 * sel) && legal.has(2 * sel + 1);
  if (bothSidesSelected && st.heads) {
    $("head-left-val").textContent = st.heads[0];
    $("head-right-val").textContent = st.heads[1];
    $("drop-left").classList.remove("hidden");
    $("drop-right").classList.remove("hidden");
    $("drop-left").onclick = () => playAction(2 * sel);
    $("drop-right").onclick = () => playAction(2 * sel + 1);
  } else {
    $("drop-left").classList.add("hidden");
    $("drop-right").classList.add("hidden");
  }

  // Botões especiais de fase.
  if (legal.has(PASS)) {
    const b = document.createElement("button");
    b.className = "btn btn-primary";
    b.textContent = "Passar a Vez (Toque)";
    b.onclick = () => playAction(PASS);
    barEl.appendChild(b);
  }
  if (legal.has(CEDE)) {
    const b = document.createElement("button");
    b.className = "btn btn-secondary";
    b.textContent = "Passar Saída ao Parceiro";
    b.onclick = () => playAction(CEDE);
    barEl.appendChild(b);
  }
  if (legal.has(KEEP) && legal.has(REDEAL)) {
    const bKeep = document.createElement("button");
    bKeep.className = "btn btn-primary";
    bKeep.textContent = "Manter Mão (5 Carros)";
    bKeep.onclick = () => playAction(KEEP);
    const bRedeal = document.createElement("button");
    bRedeal.className = "btn btn-danger";
    bRedeal.textContent = "Pedir Nova Mão";
    bRedeal.onclick = () => playAction(REDEAL);
    barEl.appendChild(bKeep);
    barEl.appendChild(bRedeal);
  }
  if (bothSidesSelected && st.heads) {
    const bL = document.createElement("button");
    bL.className = "btn btn-primary btn-sm";
    bL.textContent = `← Jogar na Esquerda (${st.heads[0]})`;
    bL.onclick = () => playAction(2 * sel);
    const bR = document.createElement("button");
    bR.className = "btn btn-primary btn-sm";
    bR.textContent = `Jogar na Direita (${st.heads[1]}) →`;
    bR.onclick = () => playAction(2 * sel + 1);
    barEl.appendChild(bL);
    barEl.appendChild(bR);
  }

  if (st.viewer_seat === null) {
    handEl.innerHTML = `<span class="empty-board-hint">Modo espectador (mãos ocultas)</span>`;
    return;
  }

  for (const tile of st.my_hand || []) {
    const canLeft = legal.has(2 * tile.id);
    const canRight = legal.has(2 * tile.id + 1);
    const canPlay = canLeft || canRight;
    const isSelected = appState.selectedTileId === tile.id && canLeft && canRight;
    const el = createDominoEl(tile.a, tile.b, `hand-tile ${canPlay ? "playable" : "disabled"} ${isSelected ? "selected" : ""}`);
    if (canPlay) {
      el.onclick = () => {
        if (canLeft && canRight) {
          appState.selectedTileId = (appState.selectedTileId === tile.id) ? null : tile.id;
          renderHandAndActions(appState.gameState);
        } else {
          playAction(canLeft ? 2 * tile.id : 2 * tile.id + 1);
        }
      };
    }
    handEl.appendChild(el);
  }
}

// Event listeners
window.addEventListener("DOMContentLoaded", () => {
  const savedName = localStorage.getItem("domino_name");
  if (savedName) $("player-name").value = savedName;

  const params = new URLSearchParams(window.location.search);
  const inviteRoom = params.get("room");
  if (inviteRoom) {
    const code = inviteRoom.trim().toUpperCase();
    $("room-code-input").value = code;
    $("invite-code-label").textContent = code;
    $("join-banner").classList.remove("hidden");
    $("lobby-tabs").classList.add("hidden");
    $("btn-join-invite").onclick = () => joinRoom(code);
    $("btn-cancel-invite").onclick = () => {
      $("join-banner").classList.add("hidden");
      $("lobby-tabs").classList.remove("hidden");
      window.history.replaceState({}, "", "/");
    };
  }

  $("btn-create").onclick = createRoom;
  $("btn-join").onclick = () => joinRoom($("room-code-input").value);
  $("room-code-input").addEventListener("keydown", (e) => { if (e.key === "Enter") joinRoom($("room-code-input").value); });

  $("btn-copy-link").onclick = () => copyText(inviteUrl(appState.roomId));
  $("btn-copy-invite2").onclick = () => copyText(inviteUrl(appState.roomId));
  $("btn-start-with-bot").onclick = () => sendWS({ type: "start_with_bot" });
  $("btn-new-match").onclick = () => sendWS({ type: "new_match" });
  $("ingame-ai-level").onchange = (e) => sendWS({ type: "change_ai", ai_level: e.target.value });
  $("btn-close-hs").onclick = () => {
    if (appState.gameState && appState.gameState.last_hand_summary) {
      appState.dismissedSummaryRound = appState.gameState.last_hand_summary.round;
      $("hand-summary").classList.add("hidden");
    }
  };
  $("btn-rules").onclick = () => $("rules-modal").classList.remove("hidden");
  $("btn-close-rules").onclick = () => $("rules-modal").classList.add("hidden");
  $("rules-modal").onclick = (e) => { if (e.target === $("rules-modal")) $("rules-modal").classList.add("hidden"); };
  $("btn-leave").onclick = () => {
    if (appState.ws) { appState.ws.onclose = null; appState.ws.close(); }
    appState.roomId = null;
    window.location.href = "/";
  };
});
