"use strict";

(() => {
  /* ==========================================================================
     Constants & Pure Bridge / Xinrui v2 Helpers (Exported for Node TDD!)
     ========================================================================== */
  const STORAGE_MATCH_KEY = "tenace_mobile_match_v1";
  const STORAGE_PREFS_KEY = "tenace_mobile_prefs_v2";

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

  /**
   * Compass orientation mapping:
   * - Default ("SOUTH"): bottom=S, top=N, left=W, right=E
   * - Rotated ("NORTH", 北家做庄): bottom=N, top=S, left=E, right=W
   */
  function getCompassMapping(viewerSeat) {
    if (viewerSeat === "NORTH") {
      return { bottom: "NORTH", top: "SOUTH", left: "EAST", right: "WEST" };
    }
    return { bottom: "SOUTH", top: "NORTH", left: "WEST", right: "EAST" };
  }

  /**
   * Xinrui-style suit ordering: trump leftmost with alternating red/black colors.
   */
  function getSuitOrderArray(fourColor, trump = null) {
    if (trump === "D") return ["D", "S", "H", "C"];
    if (trump === "H") return ["H", "S", "D", "C"];
    if (trump === "C") return ["C", "D", "S", "H"];
    if (trump === "S") return ["S", "H", "C", "D"];
    return fourColor ? ["S", "H", "D", "C"] : ["S", "H", "C", "D"];
  }

  function sortHandCards(cards, fourColor, trump = null) {
    const arr = getSuitOrderArray(fourColor, trump);
    const suitOrder = { [arr[0]]: 0, [arr[1]]: 1, [arr[2]]: 2, [arr[3]]: 3 };
    return [...(cards || [])].sort((a, b) => {
      const pa = parseCard(a);
      const pb = parseCard(b);
      if (suitOrder[pa.suit] !== suitOrder[pb.suit]) {
        return suitOrder[pa.suit] - suitOrder[pb.suit];
      }
      return pb.weight - pa.weight;
    });
  }

  /**
   * Hide illegal lower contract levels (just like Xinrui's expanded bidding overlay).
   */
  function visibleBidLevels(legalActions) {
    let minLevel = 8;
    for (const act of legalActions || []) {
      const lbl = typeof act === "string" ? act : act?.label || "";
      if (/^[1-7](C|D|H|S|NT)$/i.test(lbl)) {
        const lvl = Number.parseInt(lbl[0], 10);
        if (lvl < minLevel) minLevel = lvl;
      }
    }
    if (minLevel > 7) return [];
    const levels = [];
    for (let l = minLevel; l <= 7; l += 1) levels.push(l);
    return levels;
  }

  /**
   * Contextual CCBA / 2/1 GF bid meaning hint for 1st-tap tooltip (提示).
   */
  function getBidMeaningHint(callLabel, auctionCalls = [], systemId = "ccba") {
    const call = String(callLabel || "").trim();
    const sysTag = String(systemId || "ccba").toUpperCase();
    if (call === "Pass") return `${sysTag} · Pass — no further call`;
    if (call === "Dbl") return `${sysTag} · Double — takeout / negative / penalty depending on auction`;
    if (call === "RDbl") return `${sysTag} · Redouble — SOS / strength showing 10+ HCP`;

    const nonPass = (auctionCalls || []).filter((c) => c.label !== "Pass");
    const lastNonPass = nonPass.length > 0 ? nonPass[nonPass.length - 1] : null;
    const isOpening = nonPass.length === 0;
    const partnerOpened1NT =
      nonPass.length === 1 &&
      lastNonPass.label === "1NT" &&
      (lastNonPass.seat === "NORTH" || !lastNonPass.seat);

    if (isOpening) {
      const openingHints = {
        "1C": "1♣ · 3+ clubs, 12–21 HCP (natural)",
        "1D": "1♦ · 3+ diamonds (usually 4+), 12–21 HCP",
        "1H": "1♥ · 5+ hearts, 12–21 HCP",
        "1S": "1♠ · 5+ spades, 12–21 HCP",
        "1NT": "1NT · 15–17 HCP balanced (may hold 5M)",
        "2C": "2♣ · Strong artificial forcing (22+ HCP or 9+ tricks)",
        "2D": "2♦ · Weak Two (6♦, 5–10 HCP)",
        "2H": "2♥ · Weak Two (6♥, 5–10 HCP)",
        "2S": "2♠ · Weak Two (6♠, 5–10 HCP)",
        "2NT": "2NT · 20–21 HCP balanced",
        "3NT": "3NT · Gambling / solid minor suit",
      };
      if (openingHints[call]) return `${sysTag} · ${openingHints[call]}`;
      if (/^3[CDHS]$/.test(call)) return `${sysTag} · ${formatCallPlain(call)} Preempt (7-card suit, 5–10 HCP)`;
      if (/^4[HS]$/.test(call)) return `${sysTag} · ${formatCallPlain(call)} Preemptive game (8-card major)`;
    }

    if (partnerOpened1NT) {
      const ntResp = {
        "2C": "2♣ · Stayman — asks partner for a 4-card major (8+ HCP)",
        "2D": "2♦ · Jacoby Transfer → shows 5+ ♥",
        "2H": "2♥ · Jacoby Transfer → shows 5+ ♠",
        "2S": "2♠ · Minor-suit transfer / club relay",
        "2NT": "2NT · Invitational (8–9 HCP balanced)",
        "3NT": "3NT · To play (10–15 HCP balanced)",
        "4D": "4♦ · Texas Transfer → 4♥",
        "4H": "4♥ · Texas Transfer → 4♠",
        "4NT": "4NT · Quantitative slam invite (16–17 HCP)",
      };
      if (ntResp[call]) return `${sysTag} · ${ntResp[call]}`;
    }

    if (call === "4NT") return `${sysTag} · 4NT RKCB 1430 (keycard ask) or quantitative`;
    const lvl = call.slice(0, 1);
    const denom = call.slice(1).toUpperCase();
    const meta = SUIT_META[denom];
    if (meta) {
      return `${sysTag} · ${lvl}${meta.symbol} (${meta.name}) — tap again to confirm`;
    }
    return `${sysTag} · ${call}`;
  }

  /**
   * Build Xinrui-style SVG cumulative IMP or MP% sparkline across boards 1..totalBoards.
   */
  function buildSparklineSvg(results, totalBoards, scoring = "IMP") {
    const n = Math.max(2, totalBoards || 8);
    const w = 320;
    const h = 76;
    const padX = 18;
    const padY = 12;
    const sorted = [...(results || [])].sort((a, b) => a.boardNumber - b.boardNumber);

    const pts = [];
    if (scoring === "IMP") {
      let cum = 0;
      pts.push({ xIdx: 0, val: 0, label: "Start" });
      for (const r of sorted) {
        if (r.vsParImp == null) continue;
        cum += r.vsParImp;
        pts.push({ xIdx: r.boardNumber, val: cum, label: `B${r.boardNumber}` });
      }
    } else {
      for (const r of sorted) {
        if (r.estMpPct == null) continue;
        pts.push({ xIdx: r.boardNumber, val: r.estMpPct, label: `B${r.boardNumber}` });
      }
    }

    const baseVal = scoring === "IMP" ? 0 : 50;
    const vals = pts.map((p) => p.val).concat([baseVal]);
    const minV = scoring === "IMP" ? Math.min(-4, ...vals) : 0;
    const maxV = scoring === "IMP" ? Math.max(4, ...vals) : 100;
    const span = Math.max(1, maxV - minV);

    const mapX = (xIdx) => padX + (xIdx / n) * (w - padX * 2);
    const mapY = (v) => padY + ((maxV - v) / span) * (h - padY * 2);
    const zeroY = mapY(baseVal).toFixed(1);

    const polyPoints = pts.map((p) => `${mapX(p.xIdx).toFixed(1)},${mapY(p.val).toFixed(1)}`).join(" ");
    const latestVal = pts.length ? pts[pts.length - 1].val : baseVal;
    const strokeCol = latestVal >= baseVal ? "#7ae5a6" : "#ff9a9a";

    const circles = pts
      .filter((p) => p.xIdx > 0)
      .map((p) => {
        const cx = mapX(p.xIdx).toFixed(1);
        const cy = mapY(p.val).toFixed(1);
        const fill = p.val >= baseVal ? "#7ae5a6" : "#ff9a9a";
        return `<circle cx="${cx}" cy="${cy}" r="3.4" fill="${fill}" stroke="#0b261c" stroke-width="1.2" />`;
      })
      .join("");

    // Unplayed board guide dots along baseline
    const playedSet = new Set(pts.map((p) => p.xIdx));
    const guideDots = [];
    for (let b = 1; b <= n; b += 1) {
      if (!playedSet.has(b)) {
        guideDots.push(`<circle cx="${mapX(b).toFixed(1)}" cy="${zeroY}" r="2" fill="rgba(235,214,168,0.28)" />`);
      }
    }

    const topLbl = scoring === "IMP" ? `+${Math.round(maxV)}` : "100%";
    const midLbl = scoring === "IMP" ? "0" : "50%";
    const botLbl = scoring === "IMP" ? `${Math.round(minV)}` : "0%";

    return `
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" role="img" aria-label="Match trend chart">
        <line x1="${padX}" y1="${zeroY}" x2="${w - padX}" y2="${zeroY}" stroke="rgba(235,214,168,0.28)" stroke-dasharray="3,3" stroke-width="1" />
        <text x="2" y="13" fill="rgba(183,203,189,0.72)" font-size="8.5" font-family="monospace">${topLbl}</text>
        <text x="2" y="${Number(zeroY) + 3}" fill="rgba(183,203,189,0.58)" font-size="8.5" font-family="monospace">${midLbl}</text>
        <text x="2" y="${h - 4}" fill="rgba(183,203,189,0.72)" font-size="8.5" font-family="monospace">${botLbl}</text>
        ${guideDots.join("")}
        ${pts.length >= 2 ? `<polyline fill="none" stroke="${strokeCol}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" points="${polyPoints}" />` : ""}
        ${circles}
      </svg>
    `;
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

  function formatContractBadgeHtml(contract) {
    if (!contract || !contract.level || !contract.trump) return "PASS";
    const meta = SUIT_META[contract.trump] || SUIT_META.NT;
    return `<span class="${meta.cls}">${contract.level}${meta.symbol}</span>${escapeHtml(contract.doubled || "")}`;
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

  function computeShapeText(cards) {
    const g = groupCardsBySuit(cards);
    return `${g.S.length}-${g.H.length}-${g.D.length}-${g.C.length}`;
  }

  const exportedHelpers = {
    escapeHtml,
    scoreDiffToImps,
    scoreDiffToEstMpPct,
    parseCard,
    getCompassMapping,
    getSuitOrderArray,
    sortHandCards,
    visibleBidLevels,
    getBidMeaningHint,
    buildSparklineSvg,
    formatCallPlain,
    formatContractShort,
    formatContractOutcome,
    computeShapeText,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportedHelpers;
  }

  if (typeof document === "undefined" || typeof window === "undefined") {
    return;
  }

  /* ==========================================================================
     App State & Persistence
     ========================================================================== */
  let prefs = {
    declareForNorth: true,
    suitZoomPicker: true,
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

  let match = null;
  let tableState = null;
  let viewerSeat = "SOUTH"; // flips to "NORTH" when North declares & prefs.declareForNorth
  let rotationPromptedForBoard = null; // boardNumber once 北家做庄 dialog confirmed
  let pendingSelection = null; // { kind: "card"|"bid", value, display }
  let openBottomZoomSuit = null; // "S"|"H"|"D"|"C" when bottom suit-zoom picker open
  let openDummySpreadSuit = null; // "S"|"H"|"D"|"C" when top dummy suit spread open
  let peekingAuctionTable = false; // user tapped "Peek Table" during bid overlay
  let autoClaimOffer = null; // { remainingTricks, maxClaimable } when all remaining guaranteed
  let selectedClaimTricks = 0;
  let claimTerminalRecord = null; // when board ended via accepted Claim
  let awaitingTapContinue = false; // end-of-board table reveal before Board Result modal
  let skillCache = {};

  let trickPauseTimer = null;
  let autoPlayTimer = null;
  let autoPlayingCardLabel = null;
  let displayedCompletedTrick = null;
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
        prefs.declareForNorth = parsed.declareForNorth !== false;
        prefs.suitZoomPicker = parsed.suitZoomPicker !== false;
        prefs.fourColor = parsed.fourColor !== false;
        prefs.twoTapConfirm = parsed.twoTapConfirm !== false;
        prefs.autoPlaySingleton = parsed.autoPlaySingleton !== false;
      }
    } catch (_) {
      /* ignore */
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
    const map = [
      ["pref-declare-north", prefs.declareForNorth],
      ["pref-suit-zoom", prefs.suitZoomPicker],
      ["pref-four-color", prefs.fourColor],
      ["pref-two-tap", prefs.twoTapConfirm],
      ["pref-auto-singleton", prefs.autoPlaySingleton],
    ];
    for (const [id, val] of map) {
      const el = document.getElementById(id);
      if (el) el.checked = val;
    }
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
      localStorage.setItem(STORAGE_MATCH_KEY, JSON.stringify({ ...match, updatedAt: Date.now() }));
    } catch (_) {
      /* ignore */
    }
  }

  /* ==========================================================================
     API & DOM Utilities
     ========================================================================== */
  const $ = (id) => document.getElementById(id);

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
      const err = new Error(data.detail || data.error || `HTTP ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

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
      /* fallback */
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
    closeDrawer();
    const saved = loadSavedMatch();
    const resumeBox = $("resume-box");
    if (saved && saved.results && saved.results.length < saved.totalBoards) {
      $("resume-desc").textContent = `Board ${saved.currentBoard} / ${saved.totalBoards} · ${saved.scoring} · #${saved.seed}`;
      resumeBox.classList.remove("hidden");
    } else {
      resumeBox.classList.add("hidden");
    }
    const isStandalone =
      window.matchMedia("(display-mode: standalone)").matches ||
      window.navigator.standalone === true;
    $("install-hint").classList.toggle("hidden", isStandalone);
    showScreen("lobby");
  }

  function closeAllModals() {
    for (const id of [
      "rotate-modal",
      "claim-modal",
      "ccba-modal",
      "board-result-modal",
      "scorecard-modal",
      "menu-modal",
    ]) {
      $(id)?.classList.add("hidden");
    }
  }

  function openDrawer() {
    if (!tableState) return;
    closeSuitPickers();
    renderDrawerContents();
    $("xinrui-drawer-backdrop").classList.remove("hidden");
    $("xinrui-drawer").classList.remove("hidden");
  }

  function closeDrawer() {
    $("xinrui-drawer-backdrop")?.classList.add("hidden");
    $("xinrui-drawer")?.classList.add("hidden");
  }

  function closeSuitPickers() {
    openBottomZoomSuit = null;
    openDummySpreadSuit = null;
    $("suit-zoom-sheet")?.classList.add("hidden");
    $("dummy-spread-bar")?.classList.add("hidden");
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
    closeSuitPickers();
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
  function resetBoardUiFlags() {
    viewerSeat = "SOUTH";
    rotationPromptedForBoard = null;
    peekingAuctionTable = false;
    autoClaimOffer = null;
    claimTerminalRecord = null;
    awaitingTapContinue = false;
    closeSuitPickers();
    closeDrawer();
  }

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
    resetBoardUiFlags();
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
    match = { seatStrategies: {}, boardNotes: [], ...saved };
    resetBoardUiFlags();
    closeAllModals();
    showScreen("table");
    loadCurrentBoardState();
  }

  function advanceToNextBoard() {
    if (!match) return;
    closeAllModals();
    closeDrawer();
    if (match.currentBoard >= match.totalBoards) {
      openScorecardModal(true);
      return;
    }
    match.currentBoard += 1;
    match.actionHistory = [];
    match.seatStrategies = {};
    match.boardNotes = [];
    resetBoardUiFlags();
    saveMatch();
    loadCurrentBoardState();
  }

  function restartCurrentBoard() {
    if (!match) return;
    closeAllModals();
    closeDrawer();
    match.actionHistory = [];
    match.seatStrategies = {};
    match.boardNotes = [];
    match.results = match.results.filter((r) => r.boardNumber !== match.currentBoard);
    resetBoardUiFlags();
    saveMatch();
    loadCurrentBoardState();
  }

  function isHumanControlTurn(state) {
    if (!state || state.phase === "terminal") return false;
    return state.current_player === viewerSeat;
  }

  function canHumanClaim(state) {
    if (!state || state.phase !== "play" || !state.contract || claimTerminalRecord) return false;
    if (state.contract.declarer !== viewerSeat) return false;
    const rem = 13 - (state.completed_tricks?.length || 0);
    return rem >= 1;
  }

  async function fetchStateForViewer(revealAll = false) {
    return apiJson("/v1/table/state", {
      method: "POST",
      body: JSON.stringify({
        tournament_seed: match.seed,
        board_number: match.currentBoard,
        action_history: match.actionHistory,
        viewer_seat: viewerSeat,
        reveal_all: revealAll,
      }),
    });
  }

  async function loadCurrentBoardState({ prevCompletedCount = null } = {}) {
    if (!match) return;
    abortInFlight();
    const myToken = activeRunToken;
    lastErrorRetry = false;
    renderTable();

    try {
      const state = await fetchStateForViewer(false);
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
    closeSuitPickers();

    // Check for 北家做庄 — North Declares rotation!
    if (
      prefs.declareForNorth &&
      nextState.phase === "play" &&
      nextState.contract &&
      nextState.contract.declarer === "NORTH" &&
      viewerSeat !== "NORTH"
    ) {
      viewerSeat = "NORTH";
      const rotatedState = await fetchStateForViewer(false);
      if (myToken !== activeRunToken) return;
      tableState = rotatedState;

      if (rotationPromptedForBoard !== match.currentBoard) {
        rotationPromptedForBoard = match.currentBoard;
        renderTable();
        openRotateModal(rotatedState.contract, myToken);
        return; // resumes play loop when user taps "Continue & Declare"
      }
      nextState = rotatedState;
    }

    // Detect newly completed 4-card trick so player sees card 4 & winner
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
        }, 900);
      });
      if (myToken !== activeRunToken) return;
    }

    await continuePlayLoop(nextState, myToken);
  }

  async function continuePlayLoop(nextState, myToken) {
    if (myToken !== activeRunToken) return;
    tableState = nextState;
    renderTable();

    if (nextState.phase === "terminal") {
      autoClaimOffer = null;
      await handleBoardTerminal(myToken, null);
      return;
    }

    if (isHumanControlTurn(nextState)) {
      botThinkingSeat = null;
      if (nextState.phase === "auction") {
        peekingAuctionTable = false;
      }

      // Xinrui Auto-Play Singletons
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
        }, 250);
        return;
      }

      // Auto-check if all remaining tricks are guaranteed in endgame (<= 6 tricks left, trick start)
      if (
        canHumanClaim(nextState) &&
        (nextState.current_trick?.length || 0) === 0 &&
        13 - (nextState.completed_tricks?.length || 0) <= 6
      ) {
        checkEndgameAutoClaim(myToken);
      } else {
        autoClaimOffer = null;
      }

      renderTable();
      return;
    }

    autoClaimOffer = null;
    await runBotTurn(nextState.current_player, myToken);
  }

  async function checkEndgameAutoClaim(myToken) {
    if (!match || !tableState) return;
    try {
      const resp = await apiJson("/v1/table/claim", {
        method: "POST",
        body: JSON.stringify({
          tournament_seed: match.seed,
          board_number: match.currentBoard,
          action_history: match.actionHistory,
          claimer_seat: viewerSeat,
          claimed_tricks: null,
        }),
      });
      if (myToken !== activeRunToken) return;
      if (resp.all_remaining_guaranteed && resp.remaining_tricks >= 2) {
        autoClaimOffer = {
          remainingTricks: resp.remaining_tricks,
          maxClaimable: resp.max_claimable_remaining,
        };
      } else {
        autoClaimOffer = null;
      }
      renderTable();
    } catch (_) {
      /* non-fatal */
    }
  }

  function openRotateModal(contract, resumeToken) {
    $("rotate-contract-badge").innerHTML = formatContractBadgeHtml(contract);
    $("rotate-modal").classList.remove("hidden");
    const btn = $("rotate-confirm-btn");
    btn.onclick = () => {
      $("rotate-modal").classList.add("hidden");
      if (resumeToken === activeRunToken && tableState) {
        continuePlayLoop(tableState, resumeToken);
      }
    };
  }

  async function runBotTurn(seat, myToken) {
    if (!match || !tableState) return;
    botThinkingSeat = seat;
    lastErrorRetry = false;
    renderTable();

    const controller = new AbortController();
    activeAbort = controller;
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

      const nextState = await fetchStateForViewer(false);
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
    if (!match || !tableState || !isHumanControlTurn(tableState)) return;
    if (displayedCompletedTrick || autoPlayingCardLabel) return;
    haptic(14);

    const prevCompleted = tableState.completed_tricks ? tableState.completed_tricks.length : 0;
    pendingSelection = null;
    closeSuitPickers();
    match.actionHistory.push(actionLabel);
    saveMatch();

    activeRunToken += 1;
    const myToken = activeRunToken;
    renderTable();

    try {
      const nextState = await fetchStateForViewer(false);
      if (myToken !== activeRunToken) return;
      await onTableStateUpdated(nextState, myToken, prevCompleted);
    } catch (err) {
      if (myToken !== activeRunToken) return;
      match.actionHistory.pop();
      saveMatch();
      showToast(err.message || "Illegal move");
      loadCurrentBoardState();
    }
  }

  /* ==========================================================================
     Xinrui Suit-First Zoom Picker & Bidding Handlers
     ========================================================================== */
  function isActionLegal(label) {
    if (!tableState || !isHumanControlTurn(tableState)) return false;
    return (tableState.legal_actions || []).some((a) => a.label === label);
  }

  function onBottomCardTap(cardLabel) {
    if (!tableState || tableState.phase !== "play" || !isHumanControlTurn(tableState)) return;
    if (displayedCompletedTrick) {
      dismissTrickPauseNow();
      return;
    }
    if (autoPlayingCardLabel) return;

    const suit = parseCard(cardLabel).suit;
    if (prefs.suitZoomPicker) {
      const myCards = tableState.hands?.[viewerSeat] || [];
      const legalInSuit = myCards.filter((c) => parseCard(c).suit === suit && isActionLegal(c));
      if (legalInSuit.length === 0) return;
      if (legalInSuit.length === 1 && !prefs.twoTapConfirm) {
        commitHumanAction(legalInSuit[0]);
        return;
      }
      haptic(8);
      openBottomZoomSuit = suit;
      openDummySpreadSuit = null;
      renderSuitZoomSheet();
      return;
    }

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
    const p = parseCard(cardLabel);
    pendingSelection = { kind: "card", value: cardLabel, display: `${p.symbol}${p.displayRank}` };
    renderTable();
  }

  function onDummySuitColTap(suit) {
    if (!tableState || tableState.phase !== "play" || !isHumanControlTurn(tableState)) return;
    const dummySeat = tableState.contract?.dummy;
    if (!dummySeat || tableState.acting_hand !== dummySeat) return;
    const dummyCards = tableState.hands?.[dummySeat] || [];
    const legalInSuit = dummyCards.filter((c) => parseCard(c).suit === suit && isActionLegal(c));
    if (legalInSuit.length === 0) return;

    if (legalInSuit.length === 1 && !prefs.twoTapConfirm) {
      commitHumanAction(legalInSuit[0]);
      return;
    }
    haptic(8);
    openDummySpreadSuit = suit;
    openBottomZoomSuit = null;
    renderDummySpreadBar();
  }

  function onBidChipTap(callLabel) {
    if (!tableState || tableState.phase !== "auction" || !isHumanControlTurn(tableState)) return;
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
    pendingSelection = { kind: "bid", value: callLabel, display: formatCallPlain(callLabel) };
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
     Verified Double-Dummy Claim (摊牌)
     ========================================================================== */
  function openClaimModal(preselectRemaining = null) {
    if (!tableState || !canHumanClaim(tableState)) {
      showToast("Claim is available when you are declaring.");
      return;
    }
    closeDrawer();
    closeSuitPickers();
    const rem = 13 - (tableState.completed_tricks?.length || 0);
    selectedClaimTricks = preselectRemaining != null ? Math.min(rem, preselectRemaining) : rem;
    $("claim-kicker").textContent = `${formatContractShort(tableState.contract)} · ${rem} tricks left`;
    $("claim-desc").textContent = `Choose how many of the remaining ${rem} trick${rem === 1 ? "" : "s"} you claim. Verified instantly by double-dummy solver.`;
    $("claim-feedback").classList.add("hidden");
    renderClaimPicker(rem);
    $("claim-modal").classList.remove("hidden");
  }

  function renderClaimPicker(rem) {
    const picker = $("claim-picker");
    picker.innerHTML = "";
    for (let k = rem; k >= 0; k -= 1) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `claim-num-btn${k === selectedClaimTricks ? " is-selected" : ""}`;
      btn.textContent = k === rem ? `All (${k})` : String(k);
      btn.addEventListener("click", () => {
        selectedClaimTricks = k;
        $("claim-feedback").classList.add("hidden");
        renderClaimPicker(rem);
      });
      picker.appendChild(btn);
    }
  }

  async function submitClaim() {
    if (!match || !tableState) return;
    const btn = $("claim-submit-btn");
    const fb = $("claim-feedback");
    btn.disabled = true;
    btn.textContent = "Verifying…";
    fb.classList.add("hidden");
    try {
      const resp = await apiJson("/v1/table/claim", {
        method: "POST",
        body: JSON.stringify({
          tournament_seed: match.seed,
          board_number: match.currentBoard,
          action_history: match.actionHistory,
          claimer_seat: viewerSeat,
          claimed_tricks: selectedClaimTricks,
        }),
      });
      if (!resp.accepted) {
        fb.textContent = resp.reason || "Claim rejected by double-dummy defense.";
        fb.classList.remove("hidden");
        if (typeof resp.max_claimable_remaining === "number") {
          selectedClaimTricks = resp.max_claimable_remaining;
          renderClaimPicker(resp.remaining_tricks);
        }
        return;
      }

      // Claim accepted! Transition smoothly to terminal + tap-anywhere reveal!
      $("claim-modal").classList.add("hidden");
      autoClaimOffer = null;
      activeRunToken += 1;
      const myToken = activeRunToken;
      tableState = {
        ...tableState,
        phase: "terminal",
        current_player: null,
        acting_hand: null,
        ns_tricks: resp.terminal_result.ns_tricks,
        ew_tricks: resp.terminal_result.ew_tricks,
        hands: resp.remaining_hands || tableState.hands,
        initial_hands: resp.initial_hands,
        legal_actions: [],
        terminal_result: resp.terminal_result,
      };
      showToast(resp.reason, 2200);
      await handleBoardTerminal(myToken, resp);
    } catch (err) {
      fb.textContent = err.message || "Could not verify claim.";
      fb.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "Submit Claim";
    }
  }

  /* ==========================================================================
     Board Terminal + Tap-to-Continue Reveal + Exact DD Par
     ========================================================================== */
  async function handleBoardTerminal(myToken, claimResp) {
    if (!match || !tableState || !tableState.terminal_result) return;
    const term = tableState.terminal_result;

    let initialHands = claimResp?.initial_hands || tableState.initial_hands || null;
    if (!initialHands) {
      try {
        const revealed = await fetchStateForViewer(true);
        if (myToken !== activeRunToken) return;
        initialHands = revealed.initial_hands || null;
      } catch (_) {
        /* fallback */
      }
    }

    const existingIdx = match.results.findIndex((r) => r.boardNumber === match.currentBoard);
    const record = {
      boardNumber: match.currentBoard,
      nsVul: tableState.ns_vulnerable,
      ewVul: tableState.ew_vulnerable,
      contract: tableState.contract,
      contractShort: formatContractShort(tableState.contract),
      declarerShort: SEAT_SHORT[tableState.contract?.declarer] || "—",
      outcomeText: formatContractOutcome(tableState.contract, term.ns_tricks, term.ew_tricks),
      nsScore: term.ns_score,
      ewScore: term.ew_score,
      parNsScore: null,
      parContract: null,
      ddTricks: null,
      vsParImp: null,
      estMpPct: null,
      initialHands,
    };
    if (existingIdx >= 0) match.results[existingIdx] = record;
    else match.results.push(record);
    claimTerminalRecord = record;
    saveMatch();

    // Xinrui-style gentle end-of-board reveal ("Tap anywhere for Result")
    awaitingTapContinue = true;
    renderTable();

    // Compute DD Par immediately in background so it's ready the instant user taps!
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
      if (!$("board-result-modal").classList.contains("hidden")) {
        updateBoardResultModalPar(record);
      }
    } catch (_) {
      /* ignore */
    }
  }

  function handleTapContinueToResult() {
    if (!awaitingTapContinue) return;
    awaitingTapContinue = false;
    renderTable();
    const rec =
      claimTerminalRecord ||
      (match?.results || []).find((r) => r.boardNumber === match?.currentBoard);
    if (rec) openBoardResultModal(rec);
  }

  /* ==========================================================================
     Rendering — Compass, 4-Column Dummy, Suit-Zoom, Bidding Overlay, Drawer
     ========================================================================== */
  function computeFanMetrics(count, isDummy) {
    const containerWidth = Math.min(window.innerWidth || 390, 540) - 24;
    const baseW = isDummy
      ? count >= 11 ? 50 : count >= 8 ? 54 : 58
      : count >= 11 ? 58 : count >= 8 ? 64 : 68;
    const baseH = Math.round(baseW * (isDummy ? 1.42 : 1.48));
    if (count <= 1) return { w: baseW, h: baseH, overlap: 0 };
    const maxStep = Math.floor((containerWidth - baseW) / (count - 1));
    const minStep = isDummy ? 20 : 23;
    const step = Math.min(baseW + 6, Math.max(minStep, maxStep));
    return { w: baseW, h: baseH, overlap: step - baseW };
  }

  function renderCardFan(container, cards, { interactive, legalSet, isDummy, trump }) {
    const sorted = sortHandCards(cards || [], prefs.fourColor, trump);
    const { w, h, overlap } = computeFanMetrics(sorted.length, isDummy);
    container.innerHTML = "";
    const n = sorted.length;

    sorted.forEach((cardLabel, idx) => {
      const parsed = parseCard(cardLabel);
      const isLegal = interactive && legalSet.has(cardLabel);
      const isSelected =
        interactive &&
        !prefs.suitZoomPicker &&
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

      // Graceful Xinrui arch on bottom fan!
      if (!isDummy && n > 2) {
        const norm = (idx / (n - 1)) * 2 - 1; // -1 .. +1
        const rotDeg = norm * Math.min(11, n * 0.9);
        const arcY = norm * norm * Math.min(11, n * 0.85);
        btn.style.setProperty("--arc-rot", `${rotDeg.toFixed(1)}deg`);
        btn.style.setProperty("--arc-y", `${arcY.toFixed(1)}px`);
      }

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
          if (isDummy) {
            onDummySuitColTap(parsed.suit);
          } else {
            onBottomCardTap(cardLabel);
          }
        });
      }
      container.appendChild(btn);
    });
  }

  function renderTopDummyColumns(container, cards, { interactive, legalSet, trump }) {
    const order = getSuitOrderArray(prefs.fourColor, trump);
    const groups = groupCardsBySuit(cards || []);
    container.innerHTML = "";

    for (const suit of order) {
      const list = groups[suit];
      if (!list || list.length === 0) continue;
      const hasLegal = interactive && list.some((c) => legalSet.has(c.raw));
      const colBtn = document.createElement("button");
      colBtn.type = "button";
      colBtn.className = "dummy-suit-col";
      if (!interactive) colBtn.classList.add("is-passive-col");
      else if (hasLegal) colBtn.classList.add("is-legal-col");
      else colBtn.classList.add("is-dim-col");
      colBtn.disabled = interactive && !hasLegal;
      colBtn.setAttribute("aria-label", `${SUIT_META[suit].name} (${list.length} cards)`);

      list.forEach((c, idx) => {
        const isLast = idx === list.length - 1;
        const cardEl = document.createElement("div");
        cardEl.className = `dummy-col-card ${c.cls}${isLast ? " is-bottom-card" : ""}`;
        if (isLast) {
          cardEl.innerHTML = `
            <div class="dcc-top-row">
              <span class="dcc-rank">${escapeHtml(c.displayRank)}</span>
              <span class="dcc-pip">${c.symbol}</span>
            </div>
            <span class="dcc-big-pip">${c.symbol}</span>
          `;
        } else {
          cardEl.innerHTML = `
            <span class="dcc-rank">${escapeHtml(c.displayRank)}</span>
            <span class="dcc-pip">${c.symbol}</span>
          `;
        }
        colBtn.appendChild(cardEl);
      });

      if (interactive && hasLegal) {
        colBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          onDummySuitColTap(suit);
        });
      }
      container.appendChild(colBtn);
    }
  }

  function renderSuitZoomSheet() {
    if (!openBottomZoomSuit || !tableState) {
      $("suit-zoom-sheet").classList.add("hidden");
      return;
    }
    const myCards = tableState.hands?.[viewerSeat] || [];
    const groups = groupCardsBySuit(myCards);
    const list = groups[openBottomZoomSuit] || [];
    const legalSet = new Set((tableState.legal_actions || []).map((a) => a.label));
    const meta = SUIT_META[openBottomZoomSuit];

    $("suit-zoom-title").innerHTML = `<span class="${meta.cls}">${meta.symbol}</span> ${meta.name}`;
    const grid = $("suit-zoom-grid");
    grid.innerHTML = "";

    for (const c of list) {
      const legal = legalSet.has(c.raw);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `zoom-card-btn ${c.cls}`;
      btn.disabled = !legal;
      btn.innerHTML = `
        <span class="zc-rank">${escapeHtml(c.displayRank)}</span>
        <span class="zc-pip-sm">${c.symbol}</span>
        <span class="zc-pip-lg">${c.symbol}</span>
      `;
      if (legal) {
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          commitHumanAction(c.raw);
        });
      }
      grid.appendChild(btn);
    }
    $("suit-zoom-sheet").classList.remove("hidden");
  }

  function renderDummySpreadBar() {
    if (!openDummySpreadSuit || !tableState || !tableState.contract?.dummy) {
      $("dummy-spread-bar").classList.add("hidden");
      return;
    }
    const dummySeat = tableState.contract.dummy;
    const dummyCards = tableState.hands?.[dummySeat] || [];
    const groups = groupCardsBySuit(dummyCards);
    const list = groups[openDummySpreadSuit] || [];
    const legalSet = new Set((tableState.legal_actions || []).map((a) => a.label));
    const meta = SUIT_META[openDummySpreadSuit];

    $("dummy-spread-title").innerHTML = `Dummy ${SEAT_SHORT[dummySeat]} · <span class="${meta.cls}">${meta.symbol}</span> ${meta.name}`;
    const row = $("dummy-spread-cards");
    row.innerHTML = "";

    for (const c of list) {
      const legal = legalSet.has(c.raw);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `zoom-card-btn ${c.cls}`;
      btn.disabled = !legal;
      btn.innerHTML = `
        <span class="zc-rank">${escapeHtml(c.displayRank)}</span>
        <span class="zc-pip-sm">${c.symbol}</span>
        <span class="zc-pip-lg">${c.symbol}</span>
      `;
      if (legal) {
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          commitHumanAction(c.raw);
        });
      }
      row.appendChild(btn);
    }
    $("dummy-spread-bar").classList.remove("hidden");
  }

  function renderCardBacks(container, count) {
    container.innerHTML = "";
    const n = Math.min(13, Math.max(0, count || 0));
    const show = Math.min(8, Math.ceil(n * 0.65));
    for (let i = 0; i < show; i += 1) {
      const div = document.createElement("div");
      div.className = "opp-back-card";
      container.appendChild(div);
    }
  }

  function renderSideDummyColumn(sidePrefix, seatName, cards, hcp, trump) {
    $(`${sidePrefix}-dummy-seat`).textContent = `${SEAT_SHORT[seatName]}·Dum`;
    $(`${sidePrefix}-dummy-hcp`).textContent = hcp != null ? `${hcp} HCP` : "";
    const container = $(`${sidePrefix}-dummy-cards`);
    const sorted = sortHandCards(cards || [], prefs.fourColor, trump);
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

  function renderBidOverlay(legalSet) {
    const showOverlay =
      tableState.phase === "auction" &&
      isHumanControlTurn(tableState) &&
      !peekingAuctionTable;
    $("bid-overlay").classList.toggle("hidden", !showOverlay);
    if (!showOverlay) return;

    const calls = tableState.auction_calls || [];
    $("bid-overlay-board").textContent = `B${match.currentBoard}/${match.totalBoards} · ${formatVulText(tableState.ns_vulnerable, tableState.ew_vulnerable)} Vul · ${match.system.toUpperCase()}`;
    const recent = calls.slice(-5).map((c) => `${SEAT_SHORT[c.seat]}:${formatCallPlain(c.label)}`).join("  ");
    $("bid-overlay-recent").textContent = recent || `Dealer ${SEAT_SHORT[tableState.dealer]} · Opening Bid`;

    // Rebuild only legal levels so buttons stay huge!
    const levels = visibleBidLevels(tableState.legal_actions);
    const grid = $("bidding-levels-grid");
    grid.innerHTML = "";
    for (const lvl of levels) {
      for (const denom of BID_DENOMS) {
        const call = `${lvl}${denom}`;
        const meta = SUIT_META[denom];
        const legal = legalSet.has(call);
        const selected = pendingSelection && pendingSelection.kind === "bid" && pendingSelection.value === call;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `bid-chip bid-denom-${denom}${selected ? " is-selected" : ""}`;
        btn.dataset.call = call;
        btn.disabled = !legal;
        btn.innerHTML = `<span class="${meta.cls}">${lvl}${meta.symbol}</span>`;
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          onBidChipTap(call);
        });
        grid.appendChild(btn);
      }
    }

    document.querySelectorAll("#bidding-pad .bidding-specials .bid-chip").forEach((chip) => {
      const call = chip.dataset.call;
      chip.disabled = !legalSet.has(call);
      const sel = pendingSelection && pendingSelection.kind === "bid" && pendingSelection.value === call;
      chip.classList.toggle("is-selected", Boolean(sel));
    });

    // Contextual CCBA Bid Meaning Hint Bar
    const meanBar = $("bid-meaning-bar");
    const meanTxt = $("bid-meaning-text");
    const confBtn = $("bid-confirm-inline-btn");
    if (pendingSelection && pendingSelection.kind === "bid") {
      meanBar.classList.add("has-selection");
      meanTxt.textContent = getBidMeaningHint(pendingSelection.value, calls, match.system);
      confBtn.textContent = `Bid ${pendingSelection.display}`;
      confBtn.classList.remove("hidden");
    } else {
      meanBar.classList.remove("has-selection");
      meanTxt.textContent = "Tap any bid for its CCBA meaning, tap again to submit";
      confBtn.classList.add("hidden");
    }

    // Flat Upright 13-Card Strip Pinned at Bottom!
    const southCards = sortHandCards(tableState.hands?.SOUTH || [], prefs.fourColor, null);
    $("bid-flat-hcp").textContent = `${tableState.hand_hcp?.SOUTH ?? 0} HCP`;
    $("bid-flat-shape").textContent = computeShapeText(southCards);
    const flatEl = $("bid-flat-hand");
    flatEl.innerHTML = "";
    for (const cardLabel of southCards) {
      const p = parseCard(cardLabel);
      const slot = document.createElement("div");
      slot.className = `flat-card-slot ${p.cls}`;
      slot.innerHTML = `<span class="fc-rank">${escapeHtml(p.displayRank)}</span><span class="fc-pip">${p.symbol}</span>`;
      flatEl.appendChild(slot);
    }
  }

  function renderDrawerContents() {
    if (!match || !tableState) return;
    $("drawer-kicker").textContent = `Board ${match.currentBoard}/${match.totalBoards} · ${match.scoring} · ${match.system.toUpperCase()}`;
    renderAuctionCells($("drawer-auction-body"), tableState.dealer, tableState.auction_calls || []);

    const tricks = tableState.completed_tricks || [];
    const ltEl = $("drawer-last-trick");
    if (!tricks.length) {
      $("drawer-lt-meta").textContent = "No completed trick yet";
      ltEl.innerHTML = `<p class="field-note">Last completed trick appears here.</p>`;
    } else {
      const last = tricks[tricks.length - 1];
      const map = getCompassMapping(viewerSeat);
      $("drawer-lt-meta").textContent = `T${last.trick_number} · Won by ${SEAT_SHORT[last.winner]}`;
      const compass = document.createElement("div");
      compass.className = "trick-compass";
      for (const [visKey, cssCls] of [
        ["top", "slot-n"],
        ["left", "slot-w"],
        ["right", "slot-e"],
        ["bottom", "slot-s"],
      ]) {
        const logicalSeat = map[visKey];
        const slot = document.createElement("div");
        slot.className = `trick-slot ${cssCls}`;
        const play = last.cards.find((c) => c.seat === logicalSeat);
        if (play) slot.appendChild(renderTrickCard(play.card, last.winner === logicalSeat));
        compass.appendChild(slot);
      }
      ltEl.innerHTML = "";
      ltEl.appendChild(compass);
    }

    $("drawer-claim-btn").disabled = !canHumanClaim(tableState);
  }

  function renderTable() {
    if (!match) return;
    $("hud-board-text").textContent = `B${match.currentBoard}/${match.totalBoards}`;
    $("hud-scoring-pill").textContent = match.scoring;
    $("menu-match-code").textContent = `Match #${match.seed} · ${match.system.toUpperCase()}`;

    if (!tableState) {
      $("hud-contract-text").textContent = `Loading B${match.currentBoard}…`;
      $("hud-tricks-text").classList.add("hidden");
      return;
    }

    const cmap = getCompassMapping(viewerSeat);
    const seatIsVul = (seat) =>
      seat === "NORTH" || seat === "SOUTH" ? tableState.ns_vulnerable : tableState.ew_vulnerable;

    // Vulnerability badge & compass letters (reflecting rotation!)
    const vulEl = $("hud-vul-badge");
    vulEl.classList.toggle("ns-vul", tableState.ns_vulnerable);
    vulEl.classList.toggle("ew-vul", tableState.ew_vulnerable);

    $("north-compass-badge").textContent = SEAT_SHORT[cmap.top];
    $("west-compass-badge").textContent = SEAT_SHORT[cmap.left];
    $("east-compass-badge").textContent = SEAT_SHORT[cmap.right];
    $("south-compass-badge").textContent = SEAT_SHORT[cmap.bottom];

    $("north-compass-badge").classList.toggle("is-vul", seatIsVul(cmap.top));
    $("west-compass-badge").classList.toggle("is-vul", seatIsVul(cmap.left));
    $("east-compass-badge").classList.toggle("is-vul", seatIsVul(cmap.right));
    $("south-compass-badge").classList.toggle("is-vul", seatIsVul(cmap.bottom));

    // Contract & Tricks HUD
    const isAuction = tableState.phase === "auction";
    const contract = tableState.contract;
    const trump = !isAuction && contract?.trump && contract.trump !== "NT" ? contract.trump : null;

    if (isAuction) {
      $("hud-contract-text").textContent = `Dlr ${SEAT_SHORT[tableState.dealer]} · ${match.system.toUpperCase()}`;
      $("hud-tricks-text").classList.add("hidden");
    } else {
      $("hud-contract-text").innerHTML = formatContractHtml(contract);
      $("hud-tricks-text").textContent = `NS ${tableState.ns_tricks} · EW ${tableState.ew_tricks}`;
      $("hud-tricks-text").classList.remove("hidden");
    }

    // Card counts & thinking highlights
    const topRem = tableState.remaining_counts?.[cmap.top] ?? 13;
    const leftRem = tableState.remaining_counts?.[cmap.left] ?? 13;
    const rightRem = tableState.remaining_counts?.[cmap.right] ?? 13;
    $("north-card-count").textContent = String(topRem);
    $("west-card-count").textContent = String(leftRem);
    $("east-card-count").textContent = String(rightRem);

    $("north-pill-bar").classList.toggle("is-thinking", botThinkingSeat === cmap.top);
    $("west-pill").classList.toggle("is-thinking", botThinkingSeat === cmap.left);
    $("east-pill").classList.toggle("is-thinking", botThinkingSeat === cmap.right);

    // Auction bid bubbles
    const latestBidBySeat = {};
    for (const c of tableState.auction_calls || []) latestBidBySeat[c.seat] = c.label;
    for (const [seat, elId] of [
      [cmap.left, "west-bid-bubble"],
      [cmap.right, "east-bid-bubble"],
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
    if (isAuction && latestBidBySeat[cmap.top]) {
      northChip.classList.remove("hidden");
      northChip.innerHTML = formatCallHtml(latestBidBySeat[cmap.top]);
    } else {
      northChip.classList.add("hidden");
    }

    const isHumanTurn =
      isHumanControlTurn(tableState) &&
      !displayedCompletedTrick &&
      !awaitingTapContinue;
    const legalSet = new Set((tableState.legal_actions || []).map((a) => a.label));

    // True Compass Dummy Placement (supports BOTH normal South AND rotated North declarer!)
    const dummySeat = contract?.dummy || null;
    const dummyCards = dummySeat && tableState.hands ? tableState.hands[dummySeat] : null;
    const dummyVisible =
      (tableState.phase === "play" || tableState.phase === "terminal") && Array.isArray(dummyCards);

    const showTopDummy = dummyVisible && dummySeat === cmap.top;
    const showLeftDummy = dummyVisible && dummySeat === cmap.left;
    const showRightDummy = dummyVisible && dummySeat === cmap.right;

    // Top Zone (Partner or Top Dummy)
    $("north-pill-bar").classList.toggle("hidden", showTopDummy);
    $("north-dummy-rack").classList.toggle("hidden", !showTopDummy);
    if (showTopDummy) {
      const humanPlaysTopDummy = isHumanTurn && tableState.acting_hand === cmap.top;
      $("dummy-rack-title").textContent = `${SEAT_SHORT[cmap.top]} · Dummy`;
      $("dummy-rack-hcp").textContent =
        tableState.hand_hcp?.[cmap.top] != null ? `${tableState.hand_hcp[cmap.top]} HCP` : "";
      $("dummy-turn-tag").classList.toggle("hidden", !humanPlaysTopDummy);

      if (prefs.suitZoomPicker) {
        $("north-dummy-cols").classList.remove("hidden");
        $("north-dummy-cards").classList.add("hidden");
        renderTopDummyColumns($("north-dummy-cols"), dummyCards, {
          interactive: humanPlaysTopDummy,
          legalSet,
          trump,
        });
      } else {
        $("north-dummy-cols").classList.add("hidden");
        $("north-dummy-cards").classList.remove("hidden");
        renderCardFan($("north-dummy-cards"), dummyCards, {
          interactive: humanPlaysTopDummy,
          legalSet,
          isDummy: true,
          trump,
        });
      }
    } else {
      $("north-role-label").textContent =
        contract?.declarer === cmap.top ? "Declarer" : dummySeat === cmap.top ? "Dummy" : "Partner";
    }

    // Left Zone (West or rotated East)
    $("west-seat-box").classList.toggle("is-dummy-active", showLeftDummy);
    $("west-pill").classList.toggle("hidden", showLeftDummy);
    $("west-dummy-col").classList.toggle("hidden", !showLeftDummy);
    $("west-card-backs").classList.toggle("hidden", showLeftDummy || isAuction);
    if (!showLeftDummy && !isAuction) renderCardBacks($("west-card-backs"), leftRem);
    $("west-decl-tag").classList.toggle(
      "hidden",
      !(tableState.phase === "play" && contract?.declarer === cmap.left)
    );
    if (showLeftDummy) {
      renderSideDummyColumn("west", cmap.left, dummyCards, tableState.hand_hcp?.[cmap.left], trump);
    }

    // Right Zone (East or rotated West)
    $("east-seat-box").classList.toggle("is-dummy-active", showRightDummy);
    $("east-pill").classList.toggle("hidden", showRightDummy);
    $("east-dummy-col").classList.toggle("hidden", !showRightDummy);
    $("east-card-backs").classList.toggle("hidden", showRightDummy || isAuction);
    if (!showRightDummy && !isAuction) renderCardBacks($("east-card-backs"), rightRem);
    $("east-decl-tag").classList.toggle(
      "hidden",
      !(tableState.phase === "play" && contract?.declarer === cmap.right)
    );
    if (showRightDummy) {
      renderSideDummyColumn("east", cmap.right, dummyCards, tableState.hand_hcp?.[cmap.right], trump);
    }

    $("west-dummy-col").classList.toggle(
      "is-thinking",
      showLeftDummy && Boolean(botThinkingSeat) && tableState.acting_hand === cmap.left
    );
    $("east-dummy-col").classList.toggle(
      "is-thinking",
      showRightDummy && Boolean(botThinkingSeat) && tableState.acting_hand === cmap.right
    );
    $("center-arena").classList.toggle("has-side-dummy", showLeftDummy || showRightDummy);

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
      $("reopen-bid-overlay-btn").classList.toggle("hidden", !(isHumanTurn && peekingAuctionTable));
    } else {
      // Felt edge compass labels + animated turn pointers + declarer-edge contract badge!
      const activeHand = !displayedCompletedTrick && tableState.phase === "play" ? tableState.acting_hand : null;
      for (const [posKey, edgeId, ptrId] of [
        ["top", "edge-lbl-top", "ptr-top"],
        ["left", "edge-lbl-left", "ptr-left"],
        ["right", "edge-lbl-right", "ptr-right"],
        ["bottom", "edge-lbl-bottom", "ptr-bottom"],
      ]) {
        const seat = cmap[posKey];
        const lblEl = $(edgeId);
        lblEl.textContent = seat;
        lblEl.parentElement.classList.toggle("is-vul", seatIsVul(seat));
        lblEl.parentElement.classList.toggle("is-active", activeHand === seat);
        $(ptrId).classList.toggle("hidden", activeHand !== seat);
      }

      const cBadge = $("trick-contract-badge");
      if (contract && contract.level && contract.declarer) {
        const decPos = Object.keys(cmap).find((k) => cmap[k] === contract.declarer) || "bottom";
        cBadge.className = `trick-contract-badge pos-${decPos}`;
        cBadge.innerHTML = formatContractBadgeHtml(contract);
      } else {
        cBadge.classList.add("hidden");
      }

      // Trick cards mapped cleanly to rotated visual slots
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

      for (const slotKey of ["TOP", "LEFT", "RIGHT", "BOTTOM"]) {
        $(`trick-slot-${slotKey}`).innerHTML = "";
      }
      const seatToVis = {
        [cmap.top]: "TOP",
        [cmap.left]: "LEFT",
        [cmap.right]: "RIGHT",
        [cmap.bottom]: "BOTTOM",
      };
      for (const play of trickCards) {
        const visKey = seatToVis[play.seat];
        const slot = visKey ? $(`trick-slot-${visKey}`) : null;
        if (slot) slot.appendChild(renderTrickCard(play.card, winnerSeat === play.seat));
      }

      // Auto-verified endgame Claim pill & Tap-to-continue banner
      const claimPill = $("auto-claim-pill");
      if (autoClaimOffer && isHumanTurn && !awaitingTapContinue) {
        claimPill.textContent = `✋ Claim All ${autoClaimOffer.remainingTricks} Remaining Tricks?`;
        claimPill.classList.remove("hidden");
      } else {
        claimPill.classList.add("hidden");
      }
      $("tap-continue-banner").classList.toggle("hidden", !awaitingTapContinue);

      const playStatus = $("play-status-line");
      if (lastErrorRetry) {
        playStatus.innerHTML = `<button type="button" class="link-btn" id="retry-bot-play-btn">Bot paused — Tap to Retry ↻</button>`;
        $("retry-bot-play-btn")?.addEventListener("click", () => runBotTurn(tableState.current_player, activeRunToken));
      } else if (awaitingTapContinue) {
        playStatus.textContent = `${formatContractOutcome(contract, tableState.ns_tricks, tableState.ew_tricks)}`;
      } else if (trickObj) {
        playStatus.textContent = `${trickObj.winner.charAt(0) + trickObj.winner.slice(1).toLowerCase()} wins Trick ${trickObj.trick_number}`;
      } else if (botThinkingSeat) {
        playStatus.textContent = `${botThinkingSeat.charAt(0) + botThinkingSeat.slice(1).toLowerCase()} thinking…`;
      } else if (autoPlayingCardLabel) {
        const p = parseCard(autoPlayingCardLabel);
        playStatus.textContent = `Auto-playing ${p.symbol}${p.displayRank}…`;
      } else if (isHumanTurn) {
        playStatus.textContent =
          tableState.acting_hand === cmap.top
            ? `Play from Dummy (${cmap.top})`
            : prefs.suitZoomPicker
            ? "Tap a suit to zoom & play"
            : `Your turn (${cmap.bottom})`;
      } else if (tableState.phase === "terminal") {
        playStatus.textContent = "Board Complete";
      } else {
        playStatus.textContent = "";
      }
    }

    // Full-Height Bidding Overlay
    renderBidOverlay(legalSet);

    // Floating 2-tap confirm bar (only when suitZoomPicker OFF during play)
    const confirmBar = $("confirm-bar");
    if (!prefs.suitZoomPicker && pendingSelection && pendingSelection.kind === "card" && isHumanTurn) {
      confirmBar.classList.remove("hidden");
      $("confirm-action-btn").textContent = `Tap again to play ${pendingSelection.display}`;
    } else {
      confirmBar.classList.add("hidden");
    }

    // Terminal Action Bar
    const termBar = $("terminal-action-bar");
    if (tableState.phase === "terminal" && !awaitingTapContinue) {
      termBar.classList.remove("hidden");
      const isLast = match.currentBoard >= match.totalBoards;
      $("term-next-board-btn").textContent = isLast
        ? "Final Scorecard"
        : `Next Board (B${match.currentBoard + 1}/${match.totalBoards}) →`;
    } else {
      termBar.classList.add("hidden");
    }

    // Bottom Zone (viewerSeat: SOUTH normally, NORTH when rotated!)
    const bottomCards = tableState.hands?.[cmap.bottom] || [];
    const bottomHcp = tableState.hand_hcp?.[cmap.bottom];
    $("south-hcp-pill").textContent = bottomHcp != null ? `${bottomHcp} HCP` : "";
    $("south-role-label").textContent =
      contract?.declarer === cmap.bottom
        ? viewerSeat === "NORTH" ? "Declarer (You)" : "Declarer"
        : dummySeat === cmap.bottom
        ? "Dummy (North Playing)"
        : "You";

    const humanPlaysBottom =
      tableState.phase === "play" && isHumanTurn && tableState.acting_hand === cmap.bottom;

    const turnEl = $("south-turn-indicator");
    if (isAuction && isHumanTurn) turnEl.textContent = "Your Bid";
    else if (humanPlaysBottom) turnEl.textContent = "Your Play";
    else if (tableState.phase === "play" && isHumanTurn && tableState.acting_hand === cmap.top)
      turnEl.textContent = "Playing Dummy ↑";
    else turnEl.textContent = "";

    renderCardFan($("south-hand-fan"), bottomCards, {
      interactive: humanPlaysBottom,
      legalSet,
      isDummy: false,
      trump,
    });
  }

  /* ==========================================================================
     Modals: CCBA Convention Card, Board Result, Xinrui Scorecard w/ Sparkline
     ========================================================================== */
  async function openCcbaModal() {
    if (!match) return;
    closeDrawer();
    closeAllModals();
    const sys = match.system || "ccba";
    $("ccba-kicker").textContent = `Active System · ${sys.toUpperCase()}`;
    $("ccba-title").textContent = `${sys.toUpperCase()} Convention Card`;
    $("ccba-body").textContent = "Loading convention rules…";
    $("ccba-modal").classList.remove("hidden");

    try {
      if (!skillCache[sys]) {
        skillCache[sys] = await apiJson(`/v1/skills/${encodeURIComponent(sys)}`, { method: "GET" });
      }
      const d = skillCache[sys];
      $("ccba-title").textContent = d.name || `${sys.toUpperCase()} Convention Card`;
      $("ccba-body").textContent = [
        d.nt_range ? `1NT Range: ${d.nt_range}` : null,
        d.summary_rules || "",
        d.detailed_rules ? `\n--- Reference ---\n${d.detailed_rules}` : null,
      ]
        .filter(Boolean)
        .join("\n\n");
    } catch (err) {
      $("ccba-body").textContent = `Could not load ${sys.toUpperCase()} guide: ${err.message}`;
    }
  }

  function openBoardResultModal(record, { readOnlyReview = false } = {}) {
    closeAllModals();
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
    renderResultNotesTab(record.boardNumber === match.currentBoard ? match.boardNotes || [] : []);

    const nextBtn = $("res-next-btn");
    if (readOnlyReview) {
      nextBtn.textContent = "Back to Scorecard";
      nextBtn.onclick = () => openScorecardModal(false);
    } else {
      const isLast = match.currentBoard >= match.totalBoards;
      nextBtn.textContent = isLast
        ? "View Final Scorecard"
        : `Next Board (B${match.currentBoard + 1}/${match.totalBoards}) →`;
      nextBtn.onclick = advanceToNextBoard;
    }

    switchResultTab("hands");
    $("board-result-modal").classList.remove("hidden");
    if (record.parNsScore != null) updateBoardResultModalPar(record);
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
          <tr><th>Seat</th><th class="suit-C">♣</th><th class="suit-D">♦</th><th class="suit-H">♥</th><th class="suit-S">♠</th><th>NT</th></tr>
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
    closeDrawer();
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
    const netNs = completed.reduce((a, r) => a + (r.nsScore || 0), 0);

    $("sc-kpi-row").innerHTML = `
      <div class="sc-kpi">
        <span class="sc-kpi-lbl">${match.scoring === "IMP" ? "vs Par IMP" : "Avg MP%"}</span>
        <strong class="sc-kpi-val ${match.scoring === "IMP" ? (totalImps > 0 ? "sc-pos" : totalImps < 0 ? "sc-neg" : "") : ""}">
          ${match.scoring === "IMP" ? formatSigned(totalImps) : `${avgMp}%`}
        </strong>
      </div>
      <div class="sc-kpi">
        <span class="sc-kpi-lbl">Net NS Pts</span>
        <strong class="sc-kpi-val">${formatSigned(netNs)}</strong>
      </div>
      <div class="sc-kpi">
        <span class="sc-kpi-lbl">Boards</span>
        <strong class="sc-kpi-val">${completed.length}/${match.totalBoards}</strong>
      </div>
    `;

    $("sc-sparkline").innerHTML = buildSparklineSvg(completed, match.totalBoards, match.scoring);

    const tbody = $("sc-tbody");
    tbody.innerHTML = "";
    for (let b = 1; b <= match.totalBoards; b += 1) {
      const r = completed.find((x) => x.boardNumber === b);
      const tr = document.createElement("tr");
      if (!r) {
        tr.innerHTML = `<td>${b}</td><td><span class="sc-contract-badge is-np">NP</span></td><td>—</td><td>—</td><td>—</td><td>—</td>`;
      } else {
        tr.className = "is-clickable";
        const badgeHtml = r.contract
          ? `<span class="sc-contract-badge">${formatContractBadgeHtml(r.contract)}</span>`
          : `<span class="sc-contract-badge">${escapeHtml(r.contractShort || "PASS")}</span>`;
        const metricVal =
          match.scoring === "IMP"
            ? r.vsParImp != null ? formatSigned(r.vsParImp) : "…"
            : r.estMpPct != null ? `${r.estMpPct}%` : "…";
        const metricCls =
          match.scoring === "IMP"
            ? (r.vsParImp || 0) > 0 ? "sc-pos" : (r.vsParImp || 0) < 0 ? "sc-neg" : ""
            : (r.estMpPct ?? 50) > 50 ? "sc-pos" : (r.estMpPct ?? 50) < 50 ? "sc-neg" : "";
        tr.innerHTML = `
          <td>${r.boardNumber}</td>
          <td class="col-contract">${badgeHtml}</td>
          <td>${escapeHtml(r.declarerShort || "—")}</td>
          <td>${formatSigned(r.nsScore)}</td>
          <td>${r.parNsScore != null ? formatSigned(r.parNsScore) : "…"}</td>
          <td class="${metricCls}">${metricVal}</td>
        `;
        tr.addEventListener("click", () => openBoardResultModal(r, { readOnlyReview: true }));
      }
      tbody.appendChild(tr);
    }

    const scNextBtn = $("sc-next-board-btn");
    const canAdvance =
      tableState && tableState.phase === "terminal" && match.currentBoard < match.totalBoards;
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

  /* ==========================================================================
     Event Listeners & Boot
     ========================================================================== */
  function bindEvents() {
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

    // Top HUD & Slide-Out Xinrui « Drawer
    $("hud-board-btn").addEventListener("click", () => openScorecardModal(false));
    $("btn-scorecard").addEventListener("click", () => openScorecardModal(false));
    $("btn-menu").addEventListener("click", () => {
      closeDrawer();
      closeAllModals();
      $("menu-modal").classList.remove("hidden");
    });

    $("drawer-edge-btn").addEventListener("click", openDrawer);
    $("drawer-close-btn").addEventListener("click", closeDrawer);
    $("xinrui-drawer-backdrop").addEventListener("click", closeDrawer);
    $("drawer-ccba-btn").addEventListener("click", openCcbaModal);
    $("drawer-claim-btn").addEventListener("click", () => openClaimModal(null));
    $("drawer-scorecard-btn").addEventListener("click", () => openScorecardModal(false));
    $("drawer-settings-btn").addEventListener("click", () => {
      closeDrawer();
      closeAllModals();
      $("menu-modal").classList.remove("hidden");
    });

    // Bidding Overlay Peek / Reopen / Special Chips / Inline Confirm
    $("bid-peek-table-btn").addEventListener("click", () => {
      peekingAuctionTable = true;
      renderTable();
    });
    $("reopen-bid-overlay-btn").addEventListener("click", () => {
      peekingAuctionTable = false;
      renderTable();
    });
    $("bid-confirm-inline-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (pendingSelection && pendingSelection.kind === "bid") {
        commitHumanAction(pendingSelection.value);
      }
    });
    document.querySelectorAll("#bidding-pad .bidding-specials .bid-chip").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        onBidChipTap(btn.dataset.call);
      });
    });

    // Suit-Zoom & Dummy-Spread Close + Blank Felt Dismiss
    $("suit-zoom-close-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      closeSuitPickers();
    });
    $("dummy-spread-close-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      closeSuitPickers();
    });
    $("center-arena").addEventListener("click", () => {
      if (awaitingTapContinue) {
        handleTapContinueToResult();
        return;
      }
      if (openBottomZoomSuit || openDummySpreadSuit) {
        closeSuitPickers();
        return;
      }
      if (displayedCompletedTrick) {
        dismissTrickPauseNow();
        return;
      }
      if (pendingSelection) {
        pendingSelection = null;
        renderTable();
      }
    });

    // Tap-Continue & Auto-Claim Pill
    $("tap-continue-banner").addEventListener("click", (ev) => {
      ev.stopPropagation();
      handleTapContinueToResult();
    });
    $("auto-claim-pill").addEventListener("click", (ev) => {
      ev.stopPropagation();
      openClaimModal(autoClaimOffer?.remainingTricks ?? null);
    });

    // Claim & CCBA Modals
    $("claim-close-btn").addEventListener("click", closeAllModals);
    $("claim-cancel-btn").addEventListener("click", closeAllModals);
    $("claim-submit-btn").addEventListener("click", submitClaim);
    $("ccba-close-btn").addEventListener("click", closeAllModals);

    // Floating 2-tap confirm bar
    $("confirm-action-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (pendingSelection) commitHumanAction(pendingSelection.value);
    });
    $("cancel-select-btn").addEventListener("click", (ev) => {
      ev.stopPropagation();
      pendingSelection = null;
      renderTable();
    });

    // Board Result & Terminal Bar
    $("res-close-btn").addEventListener("click", closeAllModals);
    $("res-next-btn").addEventListener("click", advanceToNextBoard);
    $("term-next-board-btn").addEventListener("click", advanceToNextBoard);
    $("term-reopen-result-btn").addEventListener("click", () => {
      if (!match) return;
      const existing = (match.results || []).find((r) => r.boardNumber === match.currentBoard);
      if (existing) openBoardResultModal(existing);
    });
    $("sc-next-board-btn").addEventListener("click", advanceToNextBoard);
    document.querySelectorAll("[data-res-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchResultTab(btn.dataset.resTab));
    });

    // Scorecard controls
    $("sc-close-btn").addEventListener("click", closeAllModals);
    $("sc-copy-wechat-btn").addEventListener("click", () => {
      copyText(buildWeChatSummary(), "Summary copied for WeChat!");
    });
    $("sc-new-match-btn").addEventListener("click", () => {
      closeAllModals();
      showLobbyScreen();
    });

    // Settings toggles
    $("menu-close-btn").addEventListener("click", closeAllModals);
    $("pref-declare-north").addEventListener("change", (ev) => {
      prefs.declareForNorth = ev.target.checked;
      savePrefs();
      renderTable();
    });
    $("pref-suit-zoom").addEventListener("change", (ev) => {
      prefs.suitZoomPicker = ev.target.checked;
      closeSuitPickers();
      pendingSelection = null;
      savePrefs();
      renderTable();
    });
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

    document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
      backdrop.addEventListener("click", (ev) => {
        if (ev.target === backdrop && backdrop.id !== "rotate-modal") closeAllModals();
      });
    });

    window.addEventListener("resize", () => {
      if (tableState && !$("table-screen").classList.contains("hidden")) {
        renderTable();
      }
    });
  }

  async function boot() {
    loadPrefs();
    initSystemSelector();
    $("seed-input").value = String(lobbyConfig.seed);
    bindEvents();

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
