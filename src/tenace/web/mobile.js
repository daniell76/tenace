"use strict";

(() => {
  /* ==========================================================================
     Constants & Pure Bridge Helpers
     ========================================================================== */
  const STORAGE_MATCH_KEY = "tenace_mobile_match_v1";
  const STORAGE_PREFS_KEY = "tenace_mobile_prefs_v1";

  const SYSTEM_OPTIONS = [
    { id: "ccba", label: "CCBA (2/1 Game Forcing)", enabled: true },
    { id: "21gf_gib", label: "2/1 GF — GIB / BBO (Coming soon)", enabled: false },
    { id: "sayc", label: "SAYC Standard American (Coming soon)", enabled: false },
    { id: "precision", label: "Precision Club (Coming soon)", enabled: false },
  ];

  const SEATS = ["NORTH", "EAST", "SOUTH", "WEST"];
  const AUCTION_COLS = ["WEST", "NORTH", "EAST", "SOUTH"];
  const SEAT_SHORT = { NORTH: "N", EAST: "E", SOUTH: "S", WEST: "W" };
  const RANK_ORDER = {
    A: 14, K: 13, Q: 12, J: 11, T: 10,
    9: 9, 8: 8, 7: 7, 6: 6, 5: 5, 4: 4, 3: 3, 2: 2,
  };
  const SUIT_META = {
    S: { symbol: "♠", name: "Spades", cls: "suit-S" },
    H: { symbol: "♥", name: "Hearts", cls: "suit-H" },
    D: { symbol: "♦", name: "Diamonds", cls: "suit-D" },
    C: { symbol: "♣", name: "Clubs", cls: "suit-C" },
    NT: { symbol: "NT", name: "No Trump", cls: "suit-NT" },
  };
  const BID_DENOMS = ["C", "D", "H", "S", "NT"];

  const WBF_IMP_THRESHOLDS = [
    10, 40, 80, 120, 160, 210, 260, 310, 360, 420, 490, 590,
    740, 890, 1090, 1290, 1490, 1740, 1990, 2240, 2490, 2990, 3490, 3990,
  ];

  function escapeHtml(raw) {
    return String(raw ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function randomMatchSeed() {
    return Math.floor(100000 + Math.random() * 900000);
  }

  function parseSeed(raw) {
    const cleaned = String(raw ?? "").replace(/[^0-9]/g, "");
    const n = Number.parseInt(cleaned, 10);
    if (!Number.isFinite(n) || n <= 0) return randomMatchSeed();
    return Math.min(2147483647, n);
  }

  function scoreDiffToImps(diff) {
    if (!diff) return 0;
    const abs = Math.abs(diff);
    for (let i = 0; i < WBF_IMP_THRESHOLDS.length; i += 1) {
      if (abs <= WBF_IMP_THRESHOLDS[i]) return Math.sign(diff) * i;
    }
    return Math.sign(diff) * 24;
  }

  function scoreDiffToEstMpPct(diff) {
    if (!diff) return 50;
    const z = Math.sign(diff) * (0.55 + Math.log1p(Math.abs(diff) / 30) * 0.95);
    const pct = 100 / (1 + Math.exp(-z));
    return Math.max(0, Math.min(100, Math.round(pct)));
  }

  function formatSigned(n) {
    if (n > 0) return `+${n}`;
    return String(n);
  }

  function parseCard(label) {
    const raw = String(label || "").trim().toUpperCase();
    const [suit = "S", rank = "?"] = raw.split(":");
    const meta = SUIT_META[suit] || SUIT_META.S;
    return {
      raw,
      suit,
      rank,
      displayRank: rank === "T" ? "10" : rank,
      symbol: meta.symbol,
      cls: meta.cls,
      weight: RANK_ORDER[rank] || 0,
    };
  }

  function sortHandCards(cards, fourColor) {
    const suitOrder = fourColor
      ? { S: 0, H: 1, D: 2, C: 3 }
      : { S: 0, H: 1, C: 2, D: 3 };
    return [...cards].sort((a, b) => {
      const pa = parseCard(a);
      const pb = parseCard(b);
      if (suitOrder[pa.suit] !== suitOrder[pb.suit]) {
        return suitOrder[pa.suit] - suitOrder[pb.suit];
      }
      return pb.weight - pa.weight;
    });
  }

  function formatCallHtml(callLabel) {
    const raw = String(callLabel || "").trim();
    if (raw === "Pass") return "Pass";
    if (raw === "Dbl") return "X";
    if (raw === "RDbl") return "XX";
    const level = raw.slice(0, 1);
    const denom = raw.slice(1).toUpperCase();
    const meta = SUIT_META[denom];
    if (!meta) return escapeHtml(raw);
    return `<span class="${meta.cls}">${escapeHtml(level)}${meta.symbol}</span>`;
  }

  function formatCallPlain(callLabel) {
    const raw = String(callLabel || "").trim();
    if (raw === "Dbl") return "X";
    if (raw === "RDbl") return "XX";
    const level = raw.slice(0, 1);
    const denom = raw.slice(1).toUpperCase();
    const meta = SUIT_META[denom];
    return meta ? `${level}${meta.symbol}` : raw;
  }

  function formatContractShort(contract) {
    if (!contract) return "";
    if (!contract.level || !contract.trump) return "Passed Out";
    const meta = SUIT_META[contract.trump] || SUIT_META.NT;
    const dec = SEAT_SHORT[contract.declarer] || "";
    return `${contract.level}${meta.symbol}${contract.doubled || ""} ${dec}`;
  }

  function formatContractHtml(contract) {
    if (!contract) return "";
    if (!contract.level || !contract.trump) return "Passed Out";
    const meta = SUIT_META[contract.trump] || SUIT_META.NT;
    const dec = SEAT_SHORT[contract.declarer] || "";
    return `<span class="${meta.cls}">${contract.level}${meta.symbol}</span>${escapeHtml(contract.doubled || "")} ${dec}`;
  }

  function formatVulText(nsVul, ewVul) {
    if (nsVul && ewVul) return "Both";
    if (nsVul) return "NS";
    if (ewVul) return "EW";
    return "None";
  }

  function formatContractOutcome(contract, nsTricks, ewTricks) {
    if (!contract || !contract.level) return "Passed Out";
    const isNsDeclarer = contract.declarer === "NORTH" || contract.declarer === "SOUTH";
    const decTricks = isNsDeclarer ? nsTricks : ewTricks;
    const target = 6 + contract.level;
    const diff = decTricks - target;
    const suffix = diff === 0 ? "Made =" : diff > 0 ? `Made +${diff}` : `Down ${Math.abs(diff)}`;
    return `${formatContractShort(contract)} · ${suffix}`;
  }

  function groupCardsBySuit(cards) {
    const groups = { S: [], H: [], D: [], C: [] };
    for (const c of cards || []) {
      const parsed = parseCard(c);
      if (groups[parsed.suit]) groups[parsed.suit].push(parsed);
    }
    for (const s of Object.keys(groups)) {
      groups[s].sort((a, b) => b.weight - a.weight);
    }
    return groups;
  }

  /* ==========================================================================
     App State & Persistence
     ========================================================================== */
  let prefs = {
    fourColor: true,
    twoTapConfirm: true,
    autoPlaySingleton: true,
  };

  let lobbyConfig = {
    boards: 8,
    scoring: "IMP",
    system: "ccba",
    seed: randomMatchSeed(),
  };

  let match = null; // { seed, totalBoards, scoring, system, currentBoard, actionHistory, results, seatStrategies, boardNotes }
  let tableState = null;
  let pendingSelection = null; // { kind: "card"|"bid", value: string, actionId: number, label: string }
  let trickPauseTimer = null;
  let autoPlayTimer = null;
  let autoPlayingCardLabel = null;
  let displayedCompletedTrick = null; // shown briefly for 950ms right when trick 4 finishes
  let activeRunToken = 0;
  let activeAbort = null;
  let botThinkingSeat = null;
  let lastErrorRetry = false;
  let toastTimer = null;

  function loadPrefs() {
    try {
      const raw = localStorage.getItem(STORAGE_PREFS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        prefs.fourColor = parsed.fourColor !== false;
        prefs.twoTapConfirm = parsed.twoTapConfirm !== false;
        prefs.autoPlaySingleton = parsed.autoPlaySingleton !== false;
      }
    } catch (_) {
      /* ignore storage errors */
    }
    applyPrefsToDom();
  }

  function savePrefs() {
    try {
      localStorage.setItem(STORAGE_PREFS_KEY, JSON.stringify(prefs));
    } catch (_) {
      /* ignore */
    }
    applyPrefsToDom();
  }

  function applyPrefsToDom() {
    document.body.classList.toggle("four-color", prefs.fourColor);
    document.body.classList.toggle("two-color", !prefs.fourColor);
    const fcEl = document.getElementById("pref-four-color");
    const ttEl = document.getElementById("pref-two-tap");
    const asEl = document.getElementById("pref-auto-singleton");
    if (fcEl) fcEl.checked = prefs.fourColor;
    if (ttEl) ttEl.checked = prefs.twoTapConfirm;
    if (asEl) asEl.checked = prefs.autoPlaySingleton;
  }

  function loadSavedMatch() {
    try {
      const raw = localStorage.getItem(STORAGE_MATCH_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || !parsed.seed || !parsed.totalBoards) return null;
      return parsed;
    } catch (_) {
      return null;
    }
  }

  function saveMatch() {
    if (!match) return;
    try {
      localStorage.setItem(
        STORAGE_MATCH_KEY,
        JSON.stringify({
          ...match,
          updatedAt: Date.now(),
        })
      );
    } catch (_) {
      /* ignore */
    }
  }

  function clearSavedMatch() {
    try {
      localStorage.removeItem(STORAGE_MATCH_KEY);
    } catch (_) {
      /* ignore */
    }
  }

  /* ==========================================================================
     API Helpers
     ========================================================================== */
  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    });
    if (res.status === 401) {
      showGateScreen();
      throw new Error("Passcode required");
    }
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_) {
      data = { detail: text };
    }
    if (!res.ok) {
      const msg = data.detail || data.error || `HTTP ${res.status}`;
      const err = new Error(msg);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  /* ==========================================================================
     DOM Utilities & Toasts
     ========================================================================== */
  const $ = (id) => document.getElementById(id);

  function showToast(msg, ms = 2200) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), ms);
  }

  function haptic(ms = 10) {
    try {
      if (navigator.vibrate) navigator.vibrate(ms);
    } catch (_) {
      /* ignore */
    }
  }

  async function copyText(text, okMsg = "Copied!") {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        showToast(okMsg);
        return;
      }
    } catch (_) {
      /* fallback below */
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try {
      document.execCommand("copy");
      showToast(okMsg);
    } catch (_) {
      showToast("Copy unavailable — select manually");
    }
    document.body.removeChild(ta);
  }

  function showScreen(name) {
    $("gate-screen").classList.toggle("hidden", name !== "gate");
    $("lobby-screen").classList.toggle("hidden", name !== "lobby");
    $("table-screen").classList.toggle("hidden", name !== "table");
  }

  function showGateScreen() {
    abortInFlight();
    showScreen("gate");
    setTimeout(() => $("gate-code-input")?.focus(), 80);
  }

  function showLobbyScreen() {
    abortInFlight();
    closeAllModals();
    const saved = loadSavedMatch();
    const resumeBox = $("resume-box");
    if (saved && saved.results && saved.results.length < saved.totalBoards) {
      $("resume-desc").textContent = `Board ${saved.currentBoard} / ${saved.totalBoards} · ${saved.scoring} · #${saved.seed}`;
      resumeBox.classList.remove("hidden");
    } else {
      resumeBox.classList.add("hidden");
    }

    // Show iOS install hint only when not already standalone
    const isStandalone =
      window.matchMedia("(display-mode: standalone)").matches ||
      window.navigator.standalone === true;
    $("install-hint").classList.toggle("hidden", isStandalone);

    showScreen("lobby");
  }

  function closeAllModals() {
    for (const id of [
      "board-result-modal",
      "scorecard-modal",
      "auction-modal",
      "last-trick-modal",
      "menu-modal",
    ]) {
      $(id).classList.add("hidden");
    }
  }

  function abortInFlight() {
    activeRunToken += 1;
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }
    if (trickPauseTimer) {
      clearTimeout(trickPauseTimer);
      trickPauseTimer = null;
    }
    if (autoPlayTimer) {
      clearTimeout(autoPlayTimer);
      autoPlayTimer = null;
    }
    autoPlayingCardLabel = null;
    displayedCompletedTrick = null;
    botThinkingSeat = null;
    pendingSelection = null;
  }

  /* ==========================================================================
     Bidding Pad Static Build
     ========================================================================== */
  function initBiddingPad() {
    const grid = $("bidding-levels-grid");
    grid.innerHTML = "";
    for (let level = 1; level <= 7; level += 1) {
      for (const denom of BID_DENOMS) {
        const call = `${level}${denom}`;
        const meta = SUIT_META[denom];
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "bid-chip";
        btn.dataset.call = call;
        btn.innerHTML = `<span class="${meta.cls}">${level}${meta.symbol}</span>`;
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          onBidChipTap(call);
        });
        grid.appendChild(btn);
      }
    }
    document.querySelectorAll("#bidding-pad .bidding-specials .bid-chip").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        onBidChipTap(btn.dataset.call);
      });
    });
  }

  function initSystemSelector() {
    const sel = $("system-select");
    sel.innerHTML = "";
    for (const opt of SYSTEM_OPTIONS) {
      const o = document.createElement("option");
      o.value = opt.id;
      o.textContent = opt.label;
      o.disabled = !opt.enabled;
      if (opt.id === lobbyConfig.system) o.selected = true;
      sel.appendChild(o);
    }
  }

  /* ==========================================================================
     Match Lifecycle & Core Game Loop
     ========================================================================== */
  function startNewMatch() {
    const seed = parseSeed($("seed-input").value);
    $("seed-input").value = String(seed);
    match = {
      seed,
      totalBoards: lobbyConfig.boards,
      scoring: lobbyConfig.scoring,
      system: lobbyConfig.system,
      currentBoard: 1,
      actionHistory: [],
      results: [],
      seatStrategies: {},
      boardNotes: [],
    };
    saveMatch();
    closeAllModals();
    showScreen("table");
    loadCurrentBoardState();
  }

  function resumeSavedMatch() {
    const saved = loadSavedMatch();
    if (!saved) {
      showLobbyScreen();
      return;
    }
    match = {
      seatStrategies: {},
      boardNotes: [],
      ...saved,
    };
    closeAllModals();
    showScreen("table");
    loadCurrentBoardState();
  }

  function advanceToNextBoard() {
    if (!match) return;
    closeAllModals();
    if (match.currentBoard >= match.totalBoards) {
      openScorecardModal(true);
      return;
    }
    match.currentBoard += 1;
    match.actionHistory = [];
    match.seatStrategies = {};
    match.boardNotes = [];
    saveMatch();
    loadCurrentBoardState();
  }

  function restartCurrentBoard() {
    if (!match) return;
    closeAllModals();
    match.actionHistory = [];
    match.seatStrategies = {};
    match.boardNotes = [];
    match.results = match.results.filter((r) => r.boardNumber !== match.currentBoard);
    saveMatch();
    loadCurrentBoardState();
  }

  async function loadCurrentBoardState({ prevCompletedCount = null } = {}) {
    if (!match) return;
    abortInFlight();
    const myToken = activeRunToken;
    lastErrorRetry = false;
    renderTable();

    try {
      const state = await apiJson("/v1/table/state", {
        method: "POST",
        body: JSON.stringify({
          tournament_seed: match.seed,
          board_number: match.currentBoard,
          action_history: match.actionHistory,
          viewer_seat: "SOUTH",
          reveal_all: false,
        }),
      });
      if (myToken !== activeRunToken) return;
      await onTableStateUpdated(state, myToken, prevCompletedCount);
    } catch (err) {
      if (myToken !== activeRunToken) return;
      showToast(err.message || "Could not load table");
    }
  }

  async function onTableStateUpdated(nextState, myToken, prevCompletedCount) {
    tableState = nextState;
    pendingSelection = null;

    // Detect newly completed 4-card trick so player clearly sees trick 4 & winner!
    const completedLen = nextState.completed_tricks ? nextState.completed_tricks.length : 0;
    if (
      prevCompletedCount !== null &&
      completedLen > prevCompletedCount &&
      nextState.phase !== "auction"
    ) {
      displayedCompletedTrick = nextState.completed_tricks[completedLen - 1];
      renderTable();
      await new Promise((resolve) => {
        trickPauseTimer = setTimeout(() => {
          trickPauseTimer = null;
          displayedCompletedTrick = null;
          resolve();
        }, 950);
      });
      if (myToken !== activeRunToken) return;
    }

    renderTable();

    if (nextState.phase === "terminal") {
      await handleBoardTerminal(myToken);
      return;
    }

    // Human turn when current_player === "SOUTH" (includes playing Dummy NORTH when South declares!)
    if (nextState.current_player === "SOUTH") {
      botThinkingSeat = null;
      // Xinrui-style Auto-Play Singleton: when only 1 legal card can be played in this trick
      // (either from South's hand or Dummy North under South's control), play automatically!
      if (
        prefs.autoPlaySingleton &&
        nextState.phase === "play" &&
        Array.isArray(nextState.legal_actions) &&
        nextState.legal_actions.length === 1
      ) {
        const soleLabel = nextState.legal_actions[0].label;
        autoPlayingCardLabel = soleLabel;
        renderTable();
        autoPlayTimer = setTimeout(() => {
          autoPlayTimer = null;
          autoPlayingCardLabel = null;
          if (myToken !== activeRunToken) return;
          commitHumanAction(soleLabel);
        }, 260);
        return;
      }
      renderTable();
      return;
    }

    // Otherwise Bot acts automatically
    await runBotTurn(nextState.current_player, myToken);
  }

  async function runBotTurn(seat, myToken) {
    if (!match || !tableState) return;
    botThinkingSeat = seat;
    lastErrorRetry = false;
    renderTable();

    const controller = new AbortController();
    activeAbort = controller;

    // Brief organic pacing on forced moves so table feels natural (not jarring)
    const seatIdx = Math.max(0, SEATS.indexOf(seat));
    const stepSeed = (match.seed * 31 + match.currentBoard * 7 + seatIdx) & 0x7fffffff;

    try {
      const resp = await apiJson("/v1/step", {
        method: "POST",
        signal: controller.signal,
        body: JSON.stringify({
          seat,
          board_number: match.currentBoard,
          tournament_seed: match.seed,
          action_history: match.actionHistory,
          prior_strategy: match.seatStrategies[seat] || null,
          bidding_system: match.system,
          scoring_mode: match.scoring,
          seed: stepSeed,
          bot: "tenace",
        }),
      });
      if (myToken !== activeRunToken) return;
      activeAbort = null;
      botThinkingSeat = null;

      if (resp.strategy) {
        match.seatStrategies[seat] = resp.strategy;
        if (resp.strategy.plan_summary) {
          match.boardNotes.push({
            seat,
            phase: resp.phase,
            action: resp.action_label,
            summary: resp.strategy.plan_summary,
          });
        }
      }

      const prevCompleted = tableState.completed_tricks ? tableState.completed_tricks.length : 0;
      match.actionHistory.push(resp.action_label);
      saveMatch();

      const nextState = await apiJson("/v1/table/state", {
        method: "POST",
        body: JSON.stringify({
          tournament_seed: match.seed,
          board_number: match.currentBoard,
          action_history: match.actionHistory,
          viewer_seat: "SOUTH",
          reveal_all: false,
        }),
      });
      if (myToken !== activeRunToken) return;
      await onTableStateUpdated(nextState, myToken, prevCompleted);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (myToken !== activeRunToken) return;
      activeAbort = null;
      botThinkingSeat = null;
      lastErrorRetry = true;
      renderTable();
      showToast(`Bot error (${seat}): ${err.message || "Retry"}`, 3200);
    }
  }

  async function commitHumanAction(actionLabel) {
    if (!match || !tableState || tableState.current_player !== "SOUTH") return;
    if (displayedCompletedTrick || autoPlayingCardLabel) return;
    haptic(14);

    const prevCompleted = tableState.completed_tricks ? tableState.completed_tricks.length : 0;
    pendingSelection = null;
    match.actionHistory.push(actionLabel);
    saveMatch();

    activeRunToken += 1;
    const myToken = activeRunToken;
    renderTable();

    try {
      const nextState = await apiJson("/v1/table/state", {
        method: "POST",
        body: JSON.stringify({
          tournament_seed: match.seed,
          board_number: match.currentBoard,
          action_history: match.actionHistory,
          viewer_seat: "SOUTH",
          reveal_all: false,
        }),
      });
      if (myToken !== activeRunToken) return;
      await onTableStateUpdated(nextState, myToken, prevCompleted);
    } catch (err) {
      if (myToken !== activeRunToken) return;
      // Roll back if rejected
      match.actionHistory.pop();
      saveMatch();
      showToast(err.message || "Illegal move");
      loadCurrentBoardState();
    }
  }

  /* ==========================================================================
     Xinrui 2-Tap Interaction Handlers (Cards & Bids)
     ========================================================================== */
  function isActionLegal(label) {
    if (!tableState || tableState.current_player !== "SOUTH") return false;
    return (tableState.legal_actions || []).some((a) => a.label === label);
  }

  function onCardTap(cardLabel) {
    if (!tableState || tableState.phase !== "play" || tableState.current_player !== "SOUTH") {
      return;
    }
    if (displayedCompletedTrick) {
      dismissTrickPauseNow();
      return;
    }
    if (autoPlayingCardLabel) return;
    if (!isActionLegal(cardLabel)) return;

    if (!prefs.twoTapConfirm) {
      commitHumanAction(cardLabel);
      return;
    }

    if (pendingSelection && pendingSelection.kind === "card" && pendingSelection.value === cardLabel) {
      commitHumanAction(cardLabel);
      return;
    }

    haptic(8);
    const parsed = parseCard(cardLabel);
    pendingSelection = {
      kind: "card",
      value: cardLabel,
      display: `${parsed.symbol}${parsed.displayRank}`,
    };
    renderTable();
  }

  function onBidChipTap(callLabel) {
    if (!tableState || tableState.phase !== "auction" || tableState.current_player !== "SOUTH") {
      return;
    }
    if (!isActionLegal(callLabel)) return;

    if (!prefs.twoTapConfirm) {
      commitHumanAction(callLabel);
      return;
    }

    if (pendingSelection && pendingSelection.kind === "bid" && pendingSelection.value === callLabel) {
      commitHumanAction(callLabel);
      return;
    }

    haptic(8);
    pendingSelection = {
      kind: "bid",
      value: callLabel,
      display: formatCallPlain(callLabel),
    };
    renderTable();
  }

  function dismissTrickPauseNow() {
    if (!trickPauseTimer) return;
    clearTimeout(trickPauseTimer);
    trickPauseTimer = null;
    displayedCompletedTrick = null;
    renderTable();
  }

  /* ==========================================================================
     Board Terminal + Fair-Play Post-Board Double-Dummy Par Computation
     ========================================================================== */
  async function handleBoardTerminal(myToken) {
    if (!match || !tableState || !tableState.terminal_result) return;
    const term = tableState.terminal_result;

    // Fetch full 4-hand reveal AND exact DD Par (ONLY after terminal!)
    let revealedState = tableState;
    try {
      revealedState = await apiJson("/v1/table/state", {
        method: "POST",
        body: JSON.stringify({
          tournament_seed: match.seed,
          board_number: match.currentBoard,
          action_history: match.actionHistory,
          viewer_seat: "SOUTH",
          reveal_all: true,
        }),
      });
    } catch (_) {
      /* fallback to current state */
    }
    if (myToken !== activeRunToken) return;

    // Record provisional result immediately so modal pops open cleanly
    const existingIdx = match.results.findIndex((r) => r.boardNumber === match.currentBoard);
    const record = {
      boardNumber: match.currentBoard,
      nsVul: tableState.ns_vulnerable,
      ewVul: tableState.ew_vulnerable,
      contractShort: formatContractShort(tableState.contract),
      outcomeText: formatContractOutcome(tableState.contract, term.ns_tricks, term.ew_tricks),
      nsScore: term.ns_score,
      ewScore: term.ew_score,
      parNsScore: null,
      parContract: null,
      ddTricks: null,
      vsParImp: null,
      estMpPct: null,
      initialHands: revealedState.initial_hands || null,
    };
    if (existingIdx >= 0) match.results[existingIdx] = record;
    else match.results.push(record);
    saveMatch();

    openBoardResultModal(record);

    // Compute exact WBF Double-Dummy Par in background (~250ms) and update modal + scorecard live
    try {
      const par = await apiJson("/v1/table/par", {
        method: "POST",
        body: JSON.stringify({
          tournament_seed: match.seed,
          board_number: match.currentBoard,
        }),
      });
      if (myToken !== activeRunToken) return;
      const diff = record.nsScore - par.par_ns_score;
      record.parNsScore = par.par_ns_score;
      record.parContract = par.par_contract;
      record.ddTricks = par.dd_tricks;
      record.vsParImp = scoreDiffToImps(diff);
      record.estMpPct = scoreDiffToEstMpPct(diff);
      saveMatch();
      updateBoardResultModalPar(record);
    } catch (_) {
      $("res-par-score").textContent = "—";
      $("res-par-contract").textContent = "Unavailable";
      $("res-metric-value").textContent = "—";
    }
  }

  /* ==========================================================================
     Rendering — Table, Cards, Bidding Box, Trick Compass
     ========================================================================== */
  function computeFanMetrics(count, isDummy) {
    const containerWidth = Math.min(window.innerWidth || 390, 540) - 24;
    const baseW = isDummy
      ? count >= 11 ? 50 : count >= 8 ? 54 : 58
      : count >= 11 ? 58 : count >= 8 ? 64 : 68;
    const baseH = Math.round(baseW * (isDummy ? 1.42 : 1.48));
    if (count <= 1) {
      return { w: baseW, h: baseH, overlap: 0 };
    }
    const maxStep = Math.floor((containerWidth - baseW) / (count - 1));
    const minStep = isDummy ? 20 : 23;
    const step = Math.min(baseW + 6, Math.max(minStep, maxStep));
    return { w: baseW, h: baseH, overlap: step - baseW };
  }

  function renderCardFan(container, cards, { interactive, legalSet, isDummy }) {
    const sorted = sortHandCards(cards || [], prefs.fourColor);
    const { w, h, overlap } = computeFanMetrics(sorted.length, isDummy);
    container.innerHTML = "";

    sorted.forEach((cardLabel, idx) => {
      const parsed = parseCard(cardLabel);
      const isLegal = interactive && legalSet.has(cardLabel);
      const isSelected =
        interactive &&
        pendingSelection &&
        pendingSelection.kind === "card" &&
        pendingSelection.value === cardLabel;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "play-card";
      if (isDummy) btn.classList.add("is-dummy-card");
      if (!interactive) btn.classList.add("is-passive");
      else if (!isLegal) btn.classList.add("is-disabled");
      if (isSelected) btn.classList.add("is-selected");

      btn.style.setProperty(isDummy ? "--dummy-w" : "--card-w", `${w}px`);
      btn.style.setProperty(isDummy ? "--dummy-h" : "--card-h", `${h}px`);
      btn.style.setProperty(
        isDummy ? "--dummy-overlap" : "--card-overlap",
        `${idx === 0 ? 0 : overlap}px`
      );
      btn.style.zIndex = String(isSelected ? 42 : idx + 2);
      btn.setAttribute("aria-label", `${parsed.displayRank} of ${SUIT_META[parsed.suit]?.name || parsed.suit}`);
      btn.disabled = interactive && !isLegal;

      btn.innerHTML = `
        ${isSelected ? '<span class="card-pop-tag">PLAY</span>' : ""}
        <span class="card-corner ${parsed.cls}">
          <span class="card-rank">${escapeHtml(parsed.displayRank)}</span>
          <span class="card-suit-sm">${parsed.symbol}</span>
        </span>
        <span class="card-suit-lg ${parsed.cls}">${parsed.symbol}</span>
      `;

      if (interactive && isLegal) {
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          onCardTap(cardLabel);
        });
      }
      container.appendChild(btn);
    });
  }

  function renderSideDummyColumn(seatName, cards, hcp) {
    const prefix = seatName === "WEST" ? "west" : "east";
    $(`${prefix}-dummy-hcp`).textContent = hcp != null ? `${hcp} HCP` : "";
    const container = $(`${prefix}-dummy-cards`);
    const sorted = sortHandCards(cards || [], prefs.fourColor);
    const overlapPx = sorted.length >= 12 ? -3 : sorted.length >= 9 ? -1 : 2;
    container.innerHTML = "";

    let prevSuit = null;
    sorted.forEach((cardLabel, idx) => {
      const p = parseCard(cardLabel);
      const tile = document.createElement("div");
      const groupCls = idx === 0 ? "" : p.suit === prevSuit ? " is-same-suit" : " is-new-suit";
      tile.className = `side-dummy-tile ${p.cls}${groupCls}`;
      tile.style.setProperty("--sd-overlap", `${overlapPx}px`);
      tile.style.zIndex = String(idx + 2);
      tile.setAttribute("aria-label", `${p.displayRank} of ${SUIT_META[p.suit]?.name || p.suit}`);
      tile.innerHTML = `<span class="sd-suit">${p.symbol}</span><span class="sd-rank">${escapeHtml(p.displayRank)}</span>`;
      container.appendChild(tile);
      prevSuit = p.suit;
    });
  }

  function renderAuctionCells(container, dealer, calls) {
    container.innerHTML = "";
    const dealerIdx = AUCTION_COLS.indexOf(dealer);
    const pad = dealerIdx >= 0 ? dealerIdx : 0;
    for (let i = 0; i < pad; i += 1) {
      const empty = document.createElement("div");
      empty.className = "auc-cell is-empty";
      empty.textContent = "·";
      container.appendChild(empty);
    }
    calls.forEach((c, idx) => {
      const cell = document.createElement("div");
      cell.className = "auc-cell";
      if (c.label === "Pass") cell.classList.add("is-pass");
      else if (c.label === "Dbl") cell.classList.add("is-dbl");
      else if (c.label === "RDbl") cell.classList.add("is-rdbl");
      if (idx === calls.length - 1) cell.classList.add("is-latest");
      cell.innerHTML = formatCallHtml(c.label);
      container.appendChild(cell);
    });
    container.scrollTop = container.scrollHeight;
  }

  function renderTrickCard(cardLabel, isWinner) {
    const p = parseCard(cardLabel);
    const div = document.createElement("div");
    div.className = `trick-card${isWinner ? " is-winner" : ""}`;
    div.innerHTML = `
      <span class="card-corner ${p.cls}">
        <span class="card-rank">${escapeHtml(p.displayRank)}</span>
        <span class="card-suit-sm">${p.symbol}</span>
      </span>
      <span class="card-suit-lg ${p.cls}">${p.symbol}</span>
    `;
    return div;
  }

  function renderTable() {
    if (!match) return;

    // Top HUD
    $("hud-board-text").textContent = `B${match.currentBoard}/${match.totalBoards}`;
    $("hud-scoring-pill").textContent = match.scoring;
    $("menu-match-code").textContent = `Match #${match.seed} · ${match.system.toUpperCase()}`;

    if (!tableState) {
      $("hud-contract-text").textContent = `Loading B${match.currentBoard}…`;
      $("hud-tricks-text").classList.add("hidden");
      return;
    }

    // Vulnerability badge & compass indicators
    const vulEl = $("hud-vul-badge");
    vulEl.classList.toggle("ns-vul", tableState.ns_vulnerable);
    vulEl.classList.toggle("ew-vul", tableState.ew_vulnerable);
    $("south-compass-badge").classList.toggle("is-vul", tableState.ns_vulnerable);
    $("north-compass-badge").classList.toggle("is-vul", tableState.ns_vulnerable);
    $("west-compass-badge").classList.toggle("is-vul", tableState.ew_vulnerable);
    $("east-compass-badge").classList.toggle("is-vul", tableState.ew_vulnerable);

    // Contract & Tricks HUD
    if (tableState.phase === "auction") {
      $("hud-contract-text").textContent = `Dlr ${SEAT_SHORT[tableState.dealer]} · ${match.system.toUpperCase()}`;
      $("hud-tricks-text").classList.add("hidden");
    } else {
      $("hud-contract-text").innerHTML = formatContractHtml(tableState.contract);
      $("hud-tricks-text").textContent = `NS ${tableState.ns_tricks} · EW ${tableState.ew_tricks}`;
      $("hud-tricks-text").classList.remove("hidden");
    }

    // Remaining counts & side seat thinking highlight
    $("north-card-count").textContent = String(tableState.remaining_counts?.NORTH ?? 13);
    $("west-card-count").textContent = String(tableState.remaining_counts?.WEST ?? 13);
    $("east-card-count").textContent = String(tableState.remaining_counts?.EAST ?? 13);

    $("north-pill-bar").classList.toggle("is-thinking", botThinkingSeat === "NORTH");
    $("west-seat-box").querySelector(".seat-pill").classList.toggle("is-thinking", botThinkingSeat === "WEST");
    $("east-seat-box").querySelector(".seat-pill").classList.toggle("is-thinking", botThinkingSeat === "EAST");

    // Latest auction bid bubbles for N, W, E during auction
    const latestBidBySeat = {};
    for (const c of tableState.auction_calls || []) {
      latestBidBySeat[c.seat] = c.label;
    }
    const isAuction = tableState.phase === "auction";
    for (const [seat, elId] of [
      ["WEST", "west-bid-bubble"],
      ["EAST", "east-bid-bubble"],
    ]) {
      const bubble = $(elId);
      const lbl = isAuction ? latestBidBySeat[seat] : null;
      if (lbl) {
        bubble.className = "bid-bubble";
        if (lbl === "Pass") bubble.classList.add("is-pass");
        else if (lbl === "Dbl") bubble.classList.add("is-dbl");
        else if (lbl === "RDbl") bubble.classList.add("is-rdbl");
        bubble.innerHTML = formatCallHtml(lbl);
      } else {
        bubble.classList.add("hidden");
      }
    }

    const northChip = $("north-status-chip");
    if (isAuction && latestBidBySeat.NORTH) {
      northChip.classList.remove("hidden");
      northChip.innerHTML = formatCallHtml(latestBidBySeat.NORTH);
    } else {
      northChip.classList.add("hidden");
    }

    // Legal actions set (only active on South's turn!)
    const isHumanTurn =
      tableState.current_player === "SOUTH" &&
      tableState.phase !== "terminal" &&
      !displayedCompletedTrick;
    const legalSet = new Set((tableState.legal_actions || []).map((a) => a.label));

    // True Compass-Positioned Dummy Display (handles all 4 declarer cases naturally!)
    // - North Dummy (South declares) -> Top interactive jumbo card fan
    // - West Dummy (East declares)   -> Left (West) Xinrui vertical card column
    // - East Dummy (West declares)   -> Right (East) Xinrui vertical card column
    // - South Dummy (North declares) -> Bottom South hand (marked Dummy)
    const contract = tableState.contract;
    const dummySeat = contract?.dummy || null;
    const dummyCards = dummySeat && tableState.hands ? tableState.hands[dummySeat] : null;
    const dummyVisible = tableState.phase === "play" && Array.isArray(dummyCards);

    const northPill = $("north-pill-bar");
    const northDummyRack = $("north-dummy-rack");
    const westBox = $("west-seat-box");
    const eastBox = $("east-seat-box");
    const westPill = $("west-pill");
    const eastPill = $("east-pill");
    const westDummyCol = $("west-dummy-col");
    const eastDummyCol = $("east-dummy-col");
    const centerArena = $("center-arena");

    const showNorthDummy = dummyVisible && dummySeat === "NORTH";
    const showWestDummy = dummyVisible && dummySeat === "WEST";
    const showEastDummy = dummyVisible && dummySeat === "EAST";

    // North Zone: ONLY shows North's pill or North's own Dummy rack
    northPill.classList.toggle("hidden", showNorthDummy);
    northDummyRack.classList.toggle("hidden", !showNorthDummy);
    if (showNorthDummy) {
      const humanPlaysDummy = isHumanTurn && tableState.acting_hand === "NORTH";
      $("dummy-rack-title").textContent = "N · Dummy";
      $("dummy-rack-hcp").textContent =
        tableState.hand_hcp?.NORTH != null ? `${tableState.hand_hcp.NORTH} HCP` : "";
      $("dummy-turn-tag").classList.toggle("hidden", !humanPlaysDummy);

      renderCardFan($("north-dummy-cards"), dummyCards, {
        interactive: humanPlaysDummy,
        legalSet,
        isDummy: true,
      });
    } else {
      $("north-role-label").textContent =
        contract?.declarer === "NORTH"
          ? "Declarer"
          : dummySeat === "NORTH"
          ? "Dummy"
          : "Partner";
    }

    // West Zone (Left): expands to West Dummy column ONLY when West is Dummy
    westBox.classList.toggle("is-dummy-active", showWestDummy);
    westPill.classList.toggle("hidden", showWestDummy);
    westDummyCol.classList.toggle("hidden", !showWestDummy);
    $("west-decl-tag").classList.toggle(
      "hidden",
      !(tableState.phase === "play" && contract?.declarer === "WEST")
    );
    if (showWestDummy) {
      renderSideDummyColumn("WEST", dummyCards, tableState.hand_hcp?.WEST);
    }

    // East Zone (Right): expands to East Dummy column ONLY when East is Dummy
    eastBox.classList.toggle("is-dummy-active", showEastDummy);
    eastPill.classList.toggle("hidden", showEastDummy);
    eastDummyCol.classList.toggle("hidden", !showEastDummy);
    $("east-decl-tag").classList.toggle(
      "hidden",
      !(tableState.phase === "play" && contract?.declarer === "EAST")
    );
    if (showEastDummy) {
      renderSideDummyColumn("EAST", dummyCards, tableState.hand_hcp?.EAST);
    }

    westDummyCol.classList.toggle(
      "is-thinking",
      showWestDummy && Boolean(botThinkingSeat) && tableState.acting_hand === "WEST"
    );
    eastDummyCol.classList.toggle(
      "is-thinking",
      showEastDummy && Boolean(botThinkingSeat) && tableState.acting_hand === "EAST"
    );
    centerArena.classList.toggle("has-side-dummy", showWestDummy || showEastDummy);

    // Center Stage: Auction vs Play
    $("auction-stage").classList.toggle("hidden", !isAuction);
    $("play-stage").classList.toggle("hidden", isAuction);

    if (isAuction) {
      renderAuctionCells($("auction-grid-body"), tableState.dealer, tableState.auction_calls || []);
      const aucStatus = $("auction-status-line");
      if (lastErrorRetry) {
        aucStatus.innerHTML = `<button type="button" class="link-btn" id="retry-bot-btn">Bot paused — Tap to Retry ↻</button>`;
        $("retry-bot-btn")?.addEventListener("click", () => runBotTurn(tableState.current_player, activeRunToken));
      } else if (botThinkingSeat) {
        aucStatus.textContent = `${botThinkingSeat.charAt(0) + botThinkingSeat.slice(1).toLowerCase()} is thinking…`;
      } else if (isHumanTurn) {
        aucStatus.textContent = "Your turn to bid (South)";
      } else {
        aucStatus.textContent = "";
      }
    } else {
      // Render Trick Compass (either pause-displayed completed trick OR live current_trick)
      const trickObj = displayedCompletedTrick;
      const trickCards = trickObj ? trickObj.cards : tableState.current_trick || [];
      const winnerSeat = trickObj ? trickObj.winner : null;
      const trickNum = trickObj
        ? trickObj.trick_number
        : Math.min(13, (tableState.completed_tricks?.length || 0) + 1);

      const trumpMeta = SUIT_META[contract?.trump || "NT"] || SUIT_META.NT;
      const glyphEl = $("trick-trump-glyph");
      glyphEl.className = `trump-glyph ${trumpMeta.cls}`;
      glyphEl.textContent = trumpMeta.symbol;
      $("trick-number-label").textContent = `T${trickNum}`;

      for (const s of SEATS) {
        const slot = $(`trick-slot-${s}`);
        slot.innerHTML = "";
      }
      for (const play of trickCards) {
        const slot = $(`trick-slot-${play.seat}`);
        if (slot) slot.appendChild(renderTrickCard(play.card, winnerSeat === play.seat));
      }

      const playStatus = $("play-status-line");
      if (lastErrorRetry) {
        playStatus.innerHTML = `<button type="button" class="link-btn" id="retry-bot-play-btn">Bot paused — Tap to Retry ↻</button>`;
        $("retry-bot-play-btn")?.addEventListener("click", () => runBotTurn(tableState.current_player, activeRunToken));
      } else if (trickObj) {
        playStatus.textContent = `${trickObj.winner.charAt(0) + trickObj.winner.slice(1).toLowerCase()} wins Trick ${trickObj.trick_number}`;
      } else if (botThinkingSeat) {
        playStatus.textContent = `${botThinkingSeat.charAt(0) + botThinkingSeat.slice(1).toLowerCase()} thinking…`;
      } else if (autoPlayingCardLabel) {
        const p = parseCard(autoPlayingCardLabel);
        playStatus.textContent = `Auto-playing ${p.symbol}${p.displayRank}…`;
      } else if (isHumanTurn) {
        playStatus.textContent =
          tableState.acting_hand === "NORTH"
            ? "Play a card from Dummy (North)"
            : "Your turn — Play a card (South)";
      } else if (tableState.phase === "terminal") {
        playStatus.textContent = "Board Complete";
      } else {
        playStatus.textContent = "";
      }
    }

    // Xinrui Bidding Pad (shown during Auction when South acts)
    const showPad = isAuction && isHumanTurn;
    $("bidding-pad").classList.toggle("hidden", !showPad);
    if (showPad) {
      document.querySelectorAll("#bidding-pad .bid-chip").forEach((chip) => {
        const call = chip.dataset.call;
        const legal = legalSet.has(call);
        chip.disabled = !legal;
        const selected =
          pendingSelection &&
          pendingSelection.kind === "bid" &&
          pendingSelection.value === call;
        chip.classList.toggle("is-selected", Boolean(selected));
      });
    }

    // Floating Xinrui 2-Tap Confirmation Chip
    const confirmBar = $("confirm-bar");
    if (pendingSelection && isHumanTurn) {
      confirmBar.classList.remove("hidden");
      $("confirm-action-btn").textContent =
        pendingSelection.kind === "bid"
          ? `Tap again to bid ${pendingSelection.display}`
          : `Tap again to play ${pendingSelection.display}`;
    } else {
      confirmBar.classList.add("hidden");
    }

    // Persistent Terminal Action Bar (so closing Board Result modal never traps player!)
    const termBar = $("terminal-action-bar");
    if (tableState.phase === "terminal") {
      termBar.classList.remove("hidden");
      const isLast = match.currentBoard >= match.totalBoards;
      $("term-next-board-btn").textContent = isLast
        ? "Final Scorecard"
        : `Next Board (B${match.currentBoard + 1}/${match.totalBoards}) →`;
    } else {
      termBar.classList.add("hidden");
    }

    // South Zone (Always-visible Big Xinrui Card Fan)
    const southCards = tableState.hands?.SOUTH || [];
    const southHcp = tableState.hand_hcp?.SOUTH;
    $("south-hcp-pill").textContent = southHcp != null ? `${southHcp} HCP` : "";
    $("south-role-label").textContent =
      contract?.declarer === "SOUTH"
        ? "Declarer"
        : dummySeat === "SOUTH"
        ? "Dummy (North Playing)"
        : "You";

    const humanPlaysSouth =
      tableState.phase === "play" &&
      isHumanTurn &&
      tableState.acting_hand === "SOUTH";

    const turnEl = $("south-turn-indicator");
    if (isAuction && isHumanTurn) turnEl.textContent = "Your Bid";
    else if (humanPlaysSouth) turnEl.textContent = "Your Lead / Play";
    else if (tableState.phase === "play" && isHumanTurn && tableState.acting_hand === "NORTH")
      turnEl.textContent = "Playing Dummy ↑";
    else turnEl.textContent = "";

    renderCardFan($("south-hand-fan"), southCards, {
      interactive: humanPlaysSouth,
      legalSet,
      isDummy: false,
    });
  }

  /* ==========================================================================
     Modals: Board Result, Match Scorecard, Auction, Last Trick, Settings
     ========================================================================== */
  function openBoardResultModal(record) {
    $("res-board-tag").textContent = `Board ${record.boardNumber} of ${match.totalBoards} · ${formatVulText(record.nsVul, record.ewVul)} Vul`;
    $("res-contract-title").textContent = record.outcomeText;

    const nsEl = $("res-ns-score");
    nsEl.textContent = formatSigned(record.nsScore);
    nsEl.className = `tile-value ${record.nsScore > 0 ? "is-pos" : record.nsScore < 0 ? "is-neg" : ""}`;

    $("res-par-score").textContent = record.parNsScore != null ? formatSigned(record.parNsScore) : "…";
    $("res-par-contract").textContent = record.parContract || "Solving DD Par…";

    $("res-metric-label").textContent = match.scoring === "IMP" ? "vs Par IMP" : "Est. MP%";
    $("res-metric-value").textContent = "…";
    $("res-running-total").textContent = "";

    renderResultHandsTab(record.initialHands);
    renderResultDdTab(record.ddTricks);
    renderResultNotesTab(match.boardNotes || []);

    const isLast = match.currentBoard >= match.totalBoards;
    $("res-next-btn").textContent = isLast
      ? "View Final Scorecard"
      : `Next Board (B${match.currentBoard + 1}/${match.totalBoards}) →`;

    // Default to All 4 Hands tab
    switchResultTab("hands");
    $("board-result-modal").classList.remove("hidden");

    if (record.parNsScore != null) {
      updateBoardResultModalPar(record);
    }
  }

  function updateBoardResultModalPar(record) {
    $("res-par-score").textContent = formatSigned(record.parNsScore);
    $("res-par-contract").textContent = record.parContract || "";

    const metEl = $("res-metric-value");
    if (match.scoring === "IMP") {
      const imp = record.vsParImp ?? 0;
      metEl.textContent = `${formatSigned(imp)}`;
      metEl.className = `tile-value ${imp > 0 ? "is-pos" : imp < 0 ? "is-neg" : ""}`;
      const sumImp = match.results.reduce((acc, r) => acc + (r.vsParImp || 0), 0);
      $("res-running-total").textContent = `Match: ${formatSigned(sumImp)} IMP`;
    } else {
      const mp = record.estMpPct ?? 50;
      metEl.textContent = `${mp}%`;
      metEl.className = `tile-value ${mp > 50 ? "is-pos" : mp < 50 ? "is-neg" : ""}`;
      const scored = match.results.filter((r) => r.estMpPct != null);
      const avg = scored.length
        ? (scored.reduce((a, r) => a + r.estMpPct, 0) / scored.length).toFixed(1)
        : "50.0";
      $("res-running-total").textContent = `Avg: ${avg}%`;
    }

    renderResultDdTab(record.ddTricks);
  }

  function renderResultHandsTab(initialHands) {
    const panel = $("res-tab-hands");
    if (!initialHands) {
      panel.innerHTML = `<p class="field-note">Deal summary unavailable.</p>`;
      return;
    }
    const grid = document.createElement("div");
    grid.className = "four-hands-grid";
    for (const seat of ["NORTH", "SOUTH", "WEST", "EAST"]) {
      const cards = initialHands[seat] || [];
      const groups = groupCardsBySuit(cards);
      const hcp = cards.reduce((acc, c) => {
        const r = parseCard(c).rank;
        return acc + (r === "A" ? 4 : r === "K" ? 3 : r === "Q" ? 2 : r === "J" ? 1 : 0);
      }, 0);
      const box = document.createElement("div");
      box.className = "hand-review-box";
      box.innerHTML = `
        <div class="hand-review-head">
          <span>${seat === "SOUTH" ? "SOUTH (You)" : seat}</span>
          <span>${hcp} HCP</span>
        </div>
        ${["S", "H", "D", "C"]
          .map((s) => {
            const ranks = groups[s].length ? groups[s].map((c) => c.displayRank).join("") : "—";
            return `<div class="hand-review-line"><span class="${SUIT_META[s].cls}">${SUIT_META[s].symbol}</span><span>${escapeHtml(ranks)}</span></div>`;
          })
          .join("")}
      `;
      grid.appendChild(box);
    }
    panel.innerHTML = "";
    panel.appendChild(grid);
  }

  function renderResultDdTab(ddTricks) {
    const panel = $("res-tab-dd");
    if (!ddTricks) {
      panel.innerHTML = `<p class="field-note">Calculating Double-Dummy tricks…</p>`;
      return;
    }
    const rows = SEATS.map((seat) => {
      const m = ddTricks[seat] || {};
      const cells = ["C", "D", "H", "S", "NT"]
        .map((d) => {
          const t = m[d] ?? "-";
          const gameT = d === "NT" ? 9 : d === "H" || d === "S" ? 10 : 11;
          const cls = typeof t === "number" && t >= gameT ? "dd-make-game" : "";
          return `<td class="${cls}">${t}</td>`;
        })
        .join("");
      return `<tr><th>${SEAT_SHORT[seat]}</th>${cells}</tr>`;
    }).join("");
    panel.innerHTML = `
      <table class="dd-table">
        <thead>
          <tr>
            <th>Seat</th>
            <th class="suit-C">♣</th>
            <th class="suit-D">♦</th>
            <th class="suit-H">♥</th>
            <th class="suit-S">♠</th>
            <th>NT</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  function renderResultNotesTab(notes) {
    const panel = $("res-tab-notes");
    if (!notes || !notes.length) {
      panel.innerHTML = `<p class="field-note">No AI strategist notes recorded on this board.</p>`;
      return;
    }
    // Deduplicate consecutive identical plan summaries per seat
    const seen = new Set();
    const unique = [];
    for (const n of notes) {
      const key = `${n.seat}:${n.summary}`;
      if (seen.has(key)) continue;
      seen.add(key);
      unique.push(n);
    }
    panel.innerHTML = unique
      .map(
        (n) => `
        <div class="bot-note-item">
          <strong>${escapeHtml(n.seat)} (${escapeHtml(n.phase)} · ${escapeHtml(formatCallPlain(n.action))})</strong><br/>
          ${escapeHtml(n.summary)}
        </div>`
      )
      .join("");
  }

  function switchResultTab(tabName) {
    document.querySelectorAll("[data-res-tab]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.resTab === tabName);
    });
    $("res-tab-hands").classList.toggle("hidden", tabName !== "hands");
    $("res-tab-dd").classList.toggle("hidden", tabName !== "dd");
    $("res-tab-notes").classList.toggle("hidden", tabName !== "notes");
  }

  function openScorecardModal(isFinal = false) {
    if (!match) return;
    closeAllModals();
    $("sc-title").textContent = isFinal ? "Match Complete" : "Match Scorecard";
    $("sc-subtitle").textContent = `Match #${match.seed} · ${match.totalBoards} Boards · ${match.scoring} · ${match.system.toUpperCase()}`;
    $("sc-col-metric").textContent = match.scoring === "IMP" ? "IMP" : "MP%";

    const completed = [...(match.results || [])].sort((a, b) => a.boardNumber - b.boardNumber);
    const totalImps = completed.reduce((a, r) => a + (r.vsParImp || 0), 0);
    const scoredMp = completed.filter((r) => r.estMpPct != null);
    const avgMp = scoredMp.length
      ? (scoredMp.reduce((a, r) => a + r.estMpPct, 0) / scoredMp.length).toFixed(1)
      : "—";

    $("sc-summary-strip").innerHTML =
      match.scoring === "IMP"
        ? `<span>Completed: ${completed.length}/${match.totalBoards}</span><span class="${totalImps > 0 ? "sc-pos" : totalImps < 0 ? "sc-neg" : ""}">Total: ${formatSigned(totalImps)} IMP</span>`
        : `<span>Completed: ${completed.length}/${match.totalBoards}</span><span>Avg Est. MP: ${avgMp}%</span>`;

    const tbody = $("sc-tbody");
    tbody.innerHTML = "";
    for (let b = 1; b <= match.totalBoards; b += 1) {
      const r = completed.find((x) => x.boardNumber === b);
      const tr = document.createElement("tr");
      if (!r) {
        tr.innerHTML = `<td>${b}</td><td>—</td><td class="col-contract">—</td><td>—</td><td>—</td><td>—</td>`;
      } else {
        const metricVal =
          match.scoring === "IMP"
            ? r.vsParImp != null
              ? formatSigned(r.vsParImp)
              : "…"
            : r.estMpPct != null
            ? `${r.estMpPct}%`
            : "…";
        const metricCls =
          match.scoring === "IMP"
            ? (r.vsParImp || 0) > 0
              ? "sc-pos"
              : (r.vsParImp || 0) < 0
              ? "sc-neg"
              : ""
            : (r.estMpPct ?? 50) > 50
            ? "sc-pos"
            : (r.estMpPct ?? 50) < 50
            ? "sc-neg"
            : "";
        tr.innerHTML = `
          <td>${r.boardNumber}</td>
          <td>${formatVulText(r.nsVul, r.ewVul)}</td>
          <td class="col-contract">${escapeHtml(r.contractShort)}</td>
          <td>${formatSigned(r.nsScore)}</td>
          <td>${r.parNsScore != null ? formatSigned(r.parNsScore) : "…"}</td>
          <td class="${metricCls}">${metricVal}</td>
        `;
      }
      tbody.appendChild(tr);
    }
    const scNextBtn = $("sc-next-board-btn");
    const canAdvance =
      tableState &&
      tableState.phase === "terminal" &&
      match.currentBoard < match.totalBoards;
    scNextBtn.classList.toggle("hidden", !canAdvance);
    if (canAdvance) {
      scNextBtn.textContent = `Next Board (B${match.currentBoard + 1}/${match.totalBoards}) →`;
    }
    $("scorecard-modal").classList.remove("hidden");
  }

  function buildWeChatSummary() {
    if (!match) return "";
    const completed = [...(match.results || [])].sort((a, b) => a.boardNumber - b.boardNumber);
    const lines = [
      `Tenace Bridge | Match #${match.seed}`,
      `${match.totalBoards} Boards · ${match.scoring} · ${match.system.toUpperCase()}`,
      "------------------------",
    ];
    for (const r of completed) {
      const mStr =
        match.scoring === "IMP"
          ? `${formatSigned(r.vsParImp ?? 0)} IMP`
          : `${r.estMpPct ?? 50}%`;
      const parStr = r.parNsScore != null ? ` (Par ${formatSigned(r.parNsScore)})` : "";
      lines.push(`B${r.boardNumber}: ${r.outcomeText} | NS ${formatSigned(r.nsScore)}${parStr} | ${mStr}`);
    }
    lines.push("------------------------");
    if (match.scoring === "IMP") {
      const sum = completed.reduce((a, r) => a + (r.vsParImp || 0), 0);
      lines.push(`Total vs Par: ${formatSigned(sum)} IMP (${completed.length}/${match.totalBoards} bds)`);
    } else {
      const scored = completed.filter((r) => r.estMpPct != null);
      const avg = scored.length
        ? (scored.reduce((a, r) => a + r.estMpPct, 0) / scored.length).toFixed(1)
        : "50.0";
      lines.push(`Avg Est. MP: ${avg}% (${completed.length}/${match.totalBoards} bds)`);
    }
    lines.push(`Play the same deals with Match Code: #${match.seed}`);
    return lines.join("\n");
  }

  function openAuctionModal() {
    if (!tableState) return;
    closeAllModals();
    renderAuctionCells($("auction-modal-body"), tableState.dealer, tableState.auction_calls || []);
    $("auction-modal").classList.remove("hidden");
  }

  function openLastTrickModal() {
    if (!tableState) return;
    closeAllModals();
    const tricks = tableState.completed_tricks || [];
    const body = $("lt-body");
    if (!tricks.length) {
      $("lt-kicker").textContent = "No completed tricks yet";
      $("lt-title").textContent = "Last Trick";
      body.innerHTML = `<p class="field-note">The previous trick will appear here after Trick 1 completes.</p>`;
    } else {
      const last = tricks[tricks.length - 1];
      $("lt-kicker").textContent = `Led by ${last.leader} · Won by ${last.winner}`;
      $("lt-title").textContent = `Trick ${last.trick_number}`;
      const compass = document.createElement("div");
      compass.className = "trick-compass";
      for (const [seat, cls] of [
        ["NORTH", "slot-n"],
        ["WEST", "slot-w"],
        ["EAST", "slot-e"],
        ["SOUTH", "slot-s"],
      ]) {
        const slot = document.createElement("div");
        slot.className = `trick-slot ${cls}`;
        const play = last.cards.find((c) => c.seat === seat);
        if (play) slot.appendChild(renderTrickCard(play.card, last.winner === seat));
        compass.appendChild(slot);
      }
      body.innerHTML = "";
      body.appendChild(compass);
    }
    $("last-trick-modal").classList.remove("hidden");
  }

  /* ==========================================================================
     Event Listeners & Boot
     ========================================================================== */
  function bindEvents() {
    // Passcode Gate Submit
    $("gate-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const input = $("gate-code-input");
      const errEl = $("gate-error");
      const btn = $("gate-submit-btn");
      errEl.classList.add("hidden");
      btn.disabled = true;
      btn.textContent = "Checking…";
      try {
        await apiJson("/v1/auth/invite", {
          method: "POST",
          body: JSON.stringify({ code: input.value.trim() }),
        });
        input.value = "";
        showLobbyScreen();
      } catch (err) {
        errEl.textContent =
          err.status === 403 ? "Incorrect passcode — please try again." : err.message;
        errEl.classList.remove("hidden");
      } finally {
        btn.disabled = false;
        btn.textContent = "Unlock Table";
      }
    });

    // Lobby controls
    $("boards-picker").addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-boards]");
      if (!btn) return;
      lobbyConfig.boards = Number(btn.dataset.boards);
      $("boards-picker").querySelectorAll(".seg-btn").forEach((b) =>
        b.classList.toggle("is-active", b === btn)
      );
    });

    $("scoring-picker").addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-scoring]");
      if (!btn) return;
      lobbyConfig.scoring = btn.dataset.scoring;
      $("scoring-picker").querySelectorAll(".seg-btn").forEach((b) =>
        b.classList.toggle("is-active", b === btn)
      );
    });

    $("system-select").addEventListener("change", (ev) => {
      lobbyConfig.system = ev.target.value || "ccba";
    });

    $("random-seed-btn").addEventListener("click", () => {
      lobbyConfig.seed = randomMatchSeed();
      $("seed-input").value = String(lobbyConfig.seed);
    });

    $("copy-seed-lobby-btn").addEventListener("click", () => {
      const code = parseSeed($("seed-input").value);
      $("seed-input").value = String(code);
      copyText(String(code), `Match Code #${code} copied`);
    });

    $("start-match-btn").addEventListener("click", startNewMatch);
    $("resume-match-btn").addEventListener("click", resumeSavedMatch);

    // Table HUD actions
    $("hud-board-btn").addEventListener("click", () => openScorecardModal(false));
    $("btn-scorecard").addEventListener("click", () => openScorecardModal(false));
    $("btn-auction-sheet").addEventListener("click", openAuctionModal);
    $("btn-last-trick").addEventListener("click", openLastTrickModal);
    $("btn-menu").addEventListener("click", () => {
      closeAllModals();
      $("menu-modal").classList.remove("hidden");
    });

    // Floating Confirm Bar (alternative 2nd tap target)
    $("confirm-action-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (pendingSelection) commitHumanAction(pendingSelection.value);
    });
    $("cancel-select-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      pendingSelection = null;
      renderTable();
    });

    // Tap blank felt to clear card/bid highlight or skip trick pause
    $("center-arena").addEventListener("click", () => {
      if (displayedCompletedTrick) {
        dismissTrickPauseNow();
        return;
      }
      if (pendingSelection) {
        pendingSelection = null;
        renderTable();
      }
    });

    // Board Result Modal & Persistent Terminal Bar controls
    $("res-close-btn").addEventListener("click", closeAllModals);
    $("res-next-btn").addEventListener("click", advanceToNextBoard);
    $("term-next-board-btn").addEventListener("click", advanceToNextBoard);
    $("term-reopen-result-btn").addEventListener("click", () => {
      if (!match) return;
      const existing = (match.results || []).find(
        (r) => r.boardNumber === match.currentBoard
      );
      if (existing) {
        openBoardResultModal(existing);
      } else if (tableState && tableState.phase === "terminal") {
        handleBoardTerminal(activeRunToken);
      }
    });
    $("sc-next-board-btn").addEventListener("click", advanceToNextBoard);
    document.querySelectorAll("[data-res-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchResultTab(btn.dataset.resTab));
    });

    // Scorecard Modal controls
    $("sc-close-btn").addEventListener("click", closeAllModals);
    $("sc-copy-wechat-btn").addEventListener("click", () => {
      copyText(buildWeChatSummary(), "Summary copied for WeChat!");
    });
    $("sc-new-match-btn").addEventListener("click", () => {
      closeAllModals();
      showLobbyScreen();
    });

    // Auction & Last Trick Modal controls
    $("auction-close-btn").addEventListener("click", closeAllModals);
    $("lt-close-btn").addEventListener("click", closeAllModals);

    // Settings Menu controls
    $("menu-close-btn").addEventListener("click", closeAllModals);
    $("pref-four-color").addEventListener("change", (ev) => {
      prefs.fourColor = ev.target.checked;
      savePrefs();
      renderTable();
    });
    $("pref-two-tap").addEventListener("change", (ev) => {
      prefs.twoTapConfirm = ev.target.checked;
      pendingSelection = null;
      savePrefs();
      renderTable();
    });
    $("pref-auto-singleton").addEventListener("change", (ev) => {
      prefs.autoPlaySingleton = ev.target.checked;
      savePrefs();
    });
    $("menu-copy-code-btn").addEventListener("click", () => {
      if (match) copyText(String(match.seed), `Match Code #${match.seed} copied`);
    });
    $("menu-restart-board-btn").addEventListener("click", restartCurrentBoard);
    $("menu-new-match-btn").addEventListener("click", () => {
      closeAllModals();
      showLobbyScreen();
    });

    // Backdrop tap closes modals
    document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
      backdrop.addEventListener("click", (ev) => {
        if (ev.target === backdrop) closeAllModals();
      });
    });

    // Recompute card fan overlap on viewport resize
    window.addEventListener("resize", () => {
      if (tableState && !$("table-screen").classList.contains("hidden")) {
        renderTable();
      }
    });
  }

  async function boot() {
    loadPrefs();
    initSystemSelector();
    initBiddingPad();
    $("seed-input").value = String(lobbyConfig.seed);
    bindEvents();

    // Register minimal PWA Service Worker
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => undefined);
    }

    try {
      const auth = await apiJson("/v1/auth/status", { method: "GET" });
      if (auth.invite_required && !auth.authenticated) {
        showGateScreen();
      } else {
        showLobbyScreen();
      }
    } catch (_) {
      showLobbyScreen();
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
