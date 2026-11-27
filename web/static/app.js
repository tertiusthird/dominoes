const PASS = 56, KEEP = 57, REDEAL = 58, CEDE = 59;
const UNIT = 17; // 1 unidade da grade = 17px (meia-pedra = 34x34, pedra = 68x34 ou 34x68).
const DRAG_THRESHOLD = 7;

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

const TURN_LABELS = {
  straight: "Reto",
  up: "Para cima ↑",
  down: "Para baixo ↓",
  left: "Esquerda ←",
  right: "Direita →",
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
  cam: { midX: 0, midY: 0, scale: 1 },
  drag: null, // { tileId, a, b, pointerId, startX, startY, active, sourceEl, activeSlot }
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
  cancelDrag();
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

function playAction(actionId, turn = null, visualSide = null) {
  appState.selectedTileId = null;
  cancelDrag();
  const payload = { type: "action", action: actionId };
  if (turn) payload.turn = turn;
  if (visualSide !== null && visualSide !== undefined) payload.visual_side = visualSide;
  sendWS(payload);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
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

// =========================================================================
// MESA 2D LIVRE + ENCAIXES FANTASMAS + ARRASTAR/SOLTAR FLUTUANTE
// =========================================================================
function slotsForTile(tileId) {
  const st = appState.gameState;
  if (!st || !st.drop_slots || tileId === null || tileId === undefined) return [];
  return st.drop_slots.filter((s) => s.tile === tileId);
}

function activeTileForSlots() {
  if (appState.drag && appState.drag.active) return appState.drag.tileId;
  return appState.selectedTileId;
}

function renderBoard2D() {
  const st = appState.gameState;
  const wrap = $("board-wrap");
  const canvas = $("board-canvas");
  const emptyHint = $("empty-board-hint");
  if (!st || !wrap || !canvas) return;

  canvas.innerHTML = "";
  const tiles = st.board_chain || [];
  const activeTile = activeTileForSlots();
  const visibleSlots = slotsForTile(activeTile);

  emptyHint.classList.toggle("hidden", !(st.started && tiles.length === 0 && visibleSlots.length === 0));

  // Calcula bounding box de todas as pedras + slots visíveis para auto-enquadramento suave.
  let minX = -6, maxX = 6, minY = -4, maxY = 4;
  if (tiles.length > 0 || visibleSlots.length > 0) {
    minX = Infinity; maxX = -Infinity; minY = Infinity; maxY = -Infinity;
    const consider = (b) => {
      if (b[0] < minX) minX = b[0];
      if (b[1] < minY) minY = b[1];
      if (b[2] > maxX) maxX = b[2];
      if (b[3] > maxY) maxY = b[3];
    };
    for (const t of tiles) consider(t.bbox);
    for (const s of visibleSlots) consider(s.bbox);
    // Margem confortável de 2.5 unidades em cada borda.
    minX -= 2.5; maxX += 2.5; minY -= 2.5; maxY += 2.5;
  }

  const availW = Math.max(220, wrap.clientWidth - 20);
  const availH = Math.max(200, wrap.clientHeight - 20);
  const contentW = Math.max(8, maxX - minX) * UNIT;
  const contentH = Math.max(6, maxY - minY) * UNIT;
  const scale = Math.min(1.08, Math.max(0.42, Math.min(availW / contentW, availH / contentH)));
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;

  appState.cam = { midX, midY, scale };
  canvas.classList.toggle("dragging", Boolean(appState.drag && appState.drag.active));
  canvas.style.transform = `translate(${-midX * UNIT * scale}px, ${-midY * UNIT * scale}px) scale(${scale})`;

  // Renderiza pedras colocadas na mesa.
  tiles.forEach((t, idx) => {
    const isH = t.orient === "H";
    const el = createDominoEl(t.p0, t.p1, `${isH ? "horizontal" : "vertical"} board-tile${idx === tiles.length - 1 ? " last-played" : ""}`);
    const w = (isH ? 4 : 2) * UNIT;
    const h = (isH ? 2 : 4) * UNIT;
    el.style.width = `${w}px`;
    el.style.height = `${h}px`;
    el.style.left = `${t.bbox[0] * UNIT}px`;
    el.style.top = `${t.bbox[1] * UNIT}px`;
    canvas.appendChild(el);
  });

  // Renderiza encaixes fantasmas 2D (reto, para cima, para baixo, esquerda, direita).
  const snappedSlot = appState.drag && appState.drag.active ? appState.drag.activeSlot : null;
  for (const slot of visibleSlots) {
    const isH = slot.orient === "H";
    const w = (isH ? 4 : 2) * UNIT;
    const h = (isH ? 2 : 4) * UNIT;
    const vside = slot.visual_side ?? slot.side;
    const slotEl = document.createElement("div");
    const isSnapped = snappedSlot && snappedSlot.action === slot.action && (snappedSlot.visual_side ?? snappedSlot.side) === vside && snappedSlot.turn === slot.turn;
    slotEl.className = `drop-slot${isSnapped ? " snap-active" : ""}`;
    slotEl.dataset.action = String(slot.action);
    slotEl.dataset.vside = String(vside);
    slotEl.dataset.turn = slot.turn;
    slotEl.style.width = `${w}px`;
    slotEl.style.height = `${h}px`;
    slotEl.style.left = `${slot.bbox[0] * UNIT}px`;
    slotEl.style.top = `${slot.bbox[1] * UNIT}px`;

    const preview = createDominoEl(slot.p0, slot.p1, `${isH ? "horizontal" : "vertical"} slot-preview`);
    slotEl.appendChild(preview);

    const badge = document.createElement("span");
    badge.className = "slot-badge";
    badge.textContent = tiles.length === 0 ? "Abrir aqui" : (TURN_LABELS[slot.turn] || slot.turn);
    slotEl.appendChild(badge);

    slotEl.onclick = (e) => {
      e.stopPropagation();
      playAction(slot.action, slot.turn, vside);
    };
    canvas.appendChild(slotEl);
  }
}

function screenToGrid(clientX, clientY) {
  const wrap = $("board-wrap");
  const rect = wrap.getBoundingClientRect();
  const { midX, midY, scale } = appState.cam;
  return {
    gx: (clientX - (rect.left + rect.width / 2)) / (UNIT * scale) + midX,
    gy: (clientY - (rect.top + rect.height / 2)) / (UNIT * scale) + midY,
    insideBoard: clientX >= rect.left - 35 && clientX <= rect.right + 35 && clientY >= rect.top - 35 && clientY <= rect.bottom + 35,
  };
}

function findNearestSlot(tileId, clientX, clientY) {
  const slots = slotsForTile(tileId);
  if (!slots.length) return null;
  const { gx, gy, insideBoard } = screenToGrid(clientX, clientY);
  if (!insideBoard) return null;
  const isEmpty = !appState.gameState || !(appState.gameState.board_chain || []).length;
  const maxDist = isEmpty ? 12.0 : 5.2;
  let best = null;
  let bestDist = maxDist;
  for (const s of slots) {
    const d = Math.hypot(gx - s.x, gy - s.y);
    if (d < bestDist) {
      bestDist = d;
      best = s;
    }
  }
  return best;
}

function positionGhost(clientX, clientY, snapped) {
  const ghost = $("drag-ghost");
  ghost.style.left = `${clientX}px`;
  ghost.style.top = `${clientY}px`;
  ghost.classList.toggle("snapped", Boolean(snapped));
}

function cancelDrag() {
  if (appState.drag && appState.drag.sourceEl) {
    appState.drag.sourceEl.classList.remove("dragging-source");
  }
  appState.drag = null;
  const ghost = $("drag-ghost");
  if (ghost) {
    ghost.classList.add("hidden");
    ghost.innerHTML = "";
  }
}

function updateSlotHighlightDOM(snappedSlot) {
  const canvas = $("board-canvas");
  if (!canvas) return;
  const snapSide = snappedSlot ? String(snappedSlot.visual_side ?? snappedSlot.side) : null;
  for (const el of canvas.querySelectorAll(".drop-slot")) {
    const match = Boolean(
      snappedSlot &&
      Number(el.dataset.action) === snappedSlot.action &&
      el.dataset.vside === snapSide &&
      el.dataset.turn === snappedSlot.turn
    );
    el.classList.toggle("snap-active", match);
  }
}

function handleTilePointerDown(e, tile, el) {
  if (e.button !== undefined && e.button !== 0) return;
  e.preventDefault();
  el.setPointerCapture(e.pointerId);
  appState.drag = {
    tileId: tile.id,
    a: tile.a,
    b: tile.b,
    pointerId: e.pointerId,
    startX: e.clientX,
    startY: e.clientY,
    active: false,
    sourceEl: el,
    activeSlot: null,
  };
}

function handleTilePointerMove(e) {
  const d = appState.drag;
  if (!d || e.pointerId !== d.pointerId) return;
  const moved = Math.hypot(e.clientX - d.startX, e.clientY - d.startY);
  if (!d.active && moved >= DRAG_THRESHOLD) {
    d.active = true;
    d.sourceEl.classList.add("dragging-source");
    const ghost = $("drag-ghost");
    ghost.innerHTML = "";
    ghost.appendChild(createDominoEl(d.a, d.b, "hand-tile playable"));
    ghost.classList.remove("hidden");
    // Desenha os encaixes 2D para esta pedra na mesa.
    renderBoard2D();
  }
  if (d.active) {
    const nearest = findNearestSlot(d.tileId, e.clientX, e.clientY);
    d.activeSlot = nearest;
    positionGhost(e.clientX, e.clientY, nearest);
    updateSlotHighlightDOM(nearest);
  }
}

function handleTilePointerUp(e) {
  const d = appState.drag;
  if (!d || e.pointerId !== d.pointerId) return;
  const wasActive = d.active;
  const snapped = d.activeSlot;
  const tileId = d.tileId;
  cancelDrag();

  if (wasActive) {
    if (snapped) {
      playAction(snapped.action, snapped.turn, snapped.visual_side ?? snapped.side);
    } else {
      // Soltou fora de um encaixe: cancela suavemente e redesenha a mesa.
      renderBoard2D();
    }
    return;
  }

  // Clique rápido (sem arrastar):
  const slots = slotsForTile(tileId);
  const uniqueEnds = [...new Set(slots.map((s) => `${s.action}:${s.visual_side ?? s.side}`))];
  if (uniqueEnds.length === 1) {
    // Só 1 ponta encaixa: clique simples joga instantaneamente (use arrastar para escolher cima/baixo!).
    const def = slots.find((s) => s.default) || slots[0];
    playAction(def.action, def.turn, def.visual_side ?? def.side);
  } else if (uniqueEnds.length > 1) {
    // Encaixa nas 2 pontas (inclusive pontas iguais!): ilumina todos os encaixes 2D na mesa!
    appState.selectedTileId = (appState.selectedTileId === tileId) ? null : tileId;
    renderHandAndActions(appState.gameState);
    renderBoard2D();
  }
}

// =========================================================================
// RENDERIZAÇÃO GERAL DO ESTADO
// =========================================================================
function renderState(st) {
  appState.gameState = st;
  // Se não é mais minha vez, limpa seleção/drag.
  if (!st.legal_actions || st.legal_actions.length === 0) {
    appState.selectedTileId = null;
    cancelDrag();
  }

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

  for (const seatInfo of st.seats) {
    const id = `seat-${seatInfo.position}-card`;
    renderSeatCard(id, seatInfo, seatInfo.position === "bottom" && st.viewer_seat !== null);
  }

  if (!st.started) {
    $("waiting-box").classList.remove("hidden");
    $("wait-code").textContent = st.room_id;
    $("invite-url-input").value = inviteUrl(st.room_id);
    $("btn-start-with-bot").classList.toggle("hidden", !st.can_fill_partner_with_ai);
  } else {
    $("waiting-box").classList.add("hidden");
  }

  if (st.finished) {
    $("match-over-box").classList.remove("hidden");
    const won = st.winner === 0;
    $("match-over-title").textContent = won ? "Vitória da Dupla Humana! 🏆" : "Vitória da IA PPO-256 🤖";
    $("match-over-sub").textContent = `Placar final: Humanos ${st.scores[0]} × ${st.scores[1]} IA  •  Sessão: ${st.session_stats.human_matches}–${st.session_stats.ai_matches}`;
  } else {
    $("match-over-box").classList.add("hidden");
  }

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
    else if (st.phase === "forced") banner.textContent = "Sua vez: arraste ou clique no maior carro para abrir.";
    else if (st.phase === "open") banner.textContent = "Sua vez de abrir (ou ceder ao parceiro).";
    else if (st.legal_actions.includes(PASS)) banner.textContent = "Sem encaixe — passe a vez (toque).";
    else banner.textContent = "Sua vez! Segure e arraste a pedra até a ponta desejada (ou clique).";
  } else if (turnSeat) {
    banner.textContent = `Vez de ${turnSeat.name}...`;
  }

  if (st.public_sleep && st.public_sleep.length > 0) {
    $("public-sleep-badge").textContent = `Dorme anunciado: ${st.public_sleep.map((p) => `${p[0]}-${p[1]}`).join(", ")}`;
    $("public-sleep-badge").classList.remove("hidden");
  } else {
    $("public-sleep-badge").classList.add("hidden");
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

  renderHandAndActions(st);
  renderBoard2D();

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

  const sel = appState.selectedTileId;
  if (sel !== null && slotsForTile(sel).length > 0) {
    const hint = document.createElement("span");
    hint.className = "phase-banner your-turn";
    hint.textContent = "Clique em um encaixe destacado na mesa (ou arraste a pedra)";
    barEl.appendChild(hint);
  }

  if (st.viewer_seat === null) {
    handEl.innerHTML = `<span class="empty-board-hint">Modo espectador (mãos ocultas)</span>`;
    return;
  }

  for (const tile of st.my_hand || []) {
    const canLeft = legal.has(2 * tile.id);
    const canRight = legal.has(2 * tile.id + 1);
    const canPlay = canLeft || canRight;
    const isSelected = appState.selectedTileId === tile.id && canPlay;
    const el = createDominoEl(tile.a, tile.b, `hand-tile ${canPlay ? "playable" : "disabled"} ${isSelected ? "selected" : ""}`);
    if (canPlay) {
      el.addEventListener("pointerdown", (e) => handleTilePointerDown(e, tile, el));
      el.addEventListener("pointermove", handleTilePointerMove);
      el.addEventListener("pointerup", handleTilePointerUp);
      el.addEventListener("pointercancel", () => { cancelDrag(); renderBoard2D(); });
    }
    handEl.appendChild(el);
  }
}

window.addEventListener("resize", () => {
  if (appState.gameState) renderBoard2D();
});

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
