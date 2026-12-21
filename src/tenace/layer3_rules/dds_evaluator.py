from __future__ import annotations

import ctypes
import math
import random
import re
import threading
from typing import Any, Literal

import numpy as np
import pyspiel

from tenace.domain.types import (
    BIDDING_ACTION_BASE,
    DBL_ACTION,
    FIRST_CONTRACT_BID_ACTION,
    MAX_ACTION,
    NUM_CARDS,
    PASS_ACTION,
    RDBL_ACTION,
    CandidateOption,
    Seat,
    SeatConstraint,
    StrategyState,
    Suit,
    TacticalDecision,
    card_id,
    card_rank,
    card_suit,
    hand_hcp,
)
from tenace.layer3_rules.tracker import trick_winner

__all__ = [
    "RuleDDSEvaluator",
    "compute_mp_pairwise_evs",
    "filter_play_dominance_candidates",
    "infer_symbolic_auction_constraints",
    "score_bridge_contract",
    "select_deterministic_play_tiebreak",
    "solve_exact_remaining_tricks",
    "solve_play_world_scores",
]


def filter_play_dominance_candidates(
    candidates: list[CandidateOption],
    *,
    led_suit: Suit | None,
    dummy_cards_behind: list[int] | None = None,
    played_cards: set[int] | None = None,
    own_cards: list[int] | None = None,
    trump_denom: int | None = None,
    ev_tie_eps: float = 2.0,
    honor_preserve_margin: float = 5.0,
) -> list[CandidateOption]:
    """Prune strictly dominated play candidates before tie-breaking or L2 evaluation.

    1. Over-dummy honor conservation: when following suit with visible dummy still
       to play behind us holding a strictly higher card in that suit, never spend
       a higher card when a lower card in the same suit achieves equal/better DDS EV
       (within `honor_preserve_margin`).
    2. Master-winner discard protection: when discarding off-suit and non-master
       discards tie in DDS EV (within `ev_tie_eps`), never pitch an established
       master winner (all higher cards in that suit already played or in our hand).
    """
    if len(candidates) <= 1 or any(c.action >= NUM_CARDS for c in candidates):
        return list(candidates)

    result = list(candidates)

    # 1) Over-dummy honor conservation (e.g., holding C:T73 in 3rd seat over dummy C:AK8)
    if led_suit is not None and dummy_cards_behind:
        dummy_suit_ranks = [
            card_rank(c) for c in dummy_cards_behind if card_suit(c) == led_suit
        ]
        if dummy_suit_ranks:
            max_dummy_rank = max(dummy_suit_ranks)
            suit_cands = [
                c
                for c in result
                if card_suit(c.action) == led_suit and math.isfinite(c.baseline_ev)
            ]
            if len(suit_cands) >= 2:
                to_prune: set[int] = set()
                for c in suit_cands:
                    r_c = card_rank(c.action)
                    # Only prune honors / tens (T, J, Q, K, A; rank >= 8) so low
                    # attitude/count spot cards (2..9) remain available for signals.
                    if r_c < 8 or r_c >= max_dummy_rank:
                        continue
                    for lo in suit_cands:
                        if card_rank(lo.action) >= r_c:
                            continue
                        mp_ok = (
                            c.make_prob is None
                            or lo.make_prob is None
                            or not math.isfinite(c.make_prob)
                            or not math.isfinite(lo.make_prob)
                            or float(lo.make_prob) >= float(c.make_prob) - 1e-9
                        )
                        if (
                            mp_ok
                            and float(lo.baseline_ev)
                            >= float(c.baseline_ev) - honor_preserve_margin - 1e-9
                        ):
                            to_prune.add(c.action)
                            break
                if to_prune and len(to_prune) < len(result):
                    result = [c for c in result if c.action not in to_prune]

    # 2) Master-winner discard protection (off-suit discards only)
    if led_suit is not None and all(card_suit(c.action) != led_suit for c in result):
        played_or_own = set(played_cards or ()) | set(own_cards or ())
        finite_evs = [float(c.baseline_ev) for c in result if math.isfinite(c.baseline_ev)]
        finite_mps = [
            float(c.make_prob)
            for c in result
            if c.make_prob is not None and math.isfinite(c.make_prob)
        ]
        if finite_evs:
            best_ev = max(finite_evs)
            best_mp = max(finite_mps) if finite_mps else None

            def _is_established_master(card: int) -> bool:
                s = card_suit(card)
                r = card_rank(card)
                if trump_denom is not None and trump_denom < 4 and int(s) == trump_denom:
                    return True
                return all(
                    card_id(s, hr) in played_or_own for hr in range(r + 1, 13)
                )

            non_master_best = [
                c
                for c in result
                if not _is_established_master(c.action)
                and math.isfinite(c.baseline_ev)
                and float(c.baseline_ev) >= best_ev - ev_tie_eps - 1e-9
                and (
                    best_mp is None
                    or c.make_prob is None
                    or not math.isfinite(c.make_prob)
                    or float(c.make_prob) >= best_mp - 1e-9
                )
            ]
            if non_master_best:
                non_masters = [c for c in result if not _is_established_master(c.action)]
                if non_masters:
                    result = non_masters

    return result


def select_deterministic_play_tiebreak(
    viable: list[CandidateOption],
    *,
    led_suit: Suit | None,
    played_cards: set[int] | None = None,
    own_cards: list[int] | None = None,
    dummy_cards: list[int] | None = None,
    trump_denom: int | None = None,
    ev_tie_eps: float = 2.0,
) -> int | None:
    """Resolve unambiguous DDS-tied card plays deterministically (0 LLM calls).

    Fires only when ALL surviving `viable` candidates lie within `ev_tie_eps`
    of the best DDS EV and share the same `make_prob`, and either:
      - All candidates share one single suit -> pick lowest rank (preserves honors/entries).
      - All candidates are off-suit spot discards (rank <= 9, i.e., <= 7) -> pick lowest
        spot from the weakest non-trump suit.
    Returns None for genuinely contested multi-suit or honor-discard decisions.
    """
    del played_cards, dummy_cards
    if not viable or any(c.action >= NUM_CARDS for c in viable):
        return None
    if len(viable) == 1:
        return viable[0].action

    finite_evs = [float(c.baseline_ev) for c in viable if math.isfinite(c.baseline_ev)]
    if len(finite_evs) != len(viable):
        return None
    best_ev = max(finite_evs)
    if any(float(c.baseline_ev) < best_ev - ev_tie_eps - 1e-9 for c in viable):
        return None

    mps = [
        float(c.make_prob)
        for c in viable
        if c.make_prob is not None and math.isfinite(c.make_prob)
    ]
    if mps and (max(mps) - min(mps)) > 1e-9:
        return None

    suits = {card_suit(c.action) for c in viable}
    if len(suits) == 1:
        return min(viable, key=lambda c: card_rank(c.action)).action

    # Off-suit spot-card discard tie: pitch lowest spot from weakest non-trump suit.
    if (
        led_suit is not None
        and all(card_suit(c.action) != led_suit for c in viable)
        and all(card_rank(c.action) <= 7 for c in viable)
    ):
        own_pool = list(own_cards or [c.action for c in viable])

        def _discard_key(cand: CandidateOption) -> tuple[int, int, int, int]:
            s = card_suit(cand.action)
            is_trump = (
                1
                if (trump_denom is not None and trump_denom < 4 and int(s) == trump_denom)
                else 0
            )
            suit_cards = [c for c in own_pool if card_suit(c) == s]
            suit_hcp = hand_hcp(suit_cards)
            max_r = max((card_rank(c) for c in suit_cards), default=0)
            return (is_trump, suit_hcp, max_r, card_rank(cand.action))

        return min(viable, key=_discard_key).action

    return None


def compute_mp_pairwise_evs(
    payoffs_by_action: dict[int, list[float]],
    *,
    scale: float = 400.0,
) -> dict[int, float]:
    """Compute scaled pairwise Matchpoints EV across resampled worlds.

    For each world `w` and candidate action `a`, counts wins (1.0), ties (0.5),
    and losses (0.0) against every other candidate action `b != a`, averaged over
    worlds and multiplied by `scale` (default `400.0`, matching duplicate-score
    EV gate/blending magnitudes so a 20% MP edge = 80.0 points).
    """
    actions = list(payoffs_by_action.keys())
    if not actions:
        return {}
    if len(actions) == 1:
        return {actions[0]: 0.5 * scale}
    num_worlds = len(payoffs_by_action[actions[0]])
    if num_worlds == 0:
        return {a: 0.5 * scale for a in actions}
    denom = float(num_worlds * (len(actions) - 1))
    out: dict[int, float] = {}
    for a in actions:
        pa = payoffs_by_action[a]
        pts = 0.0
        for b in actions:
            if b == a:
                continue
            pb = payoffs_by_action[b]
            for va, vb in zip(pa, pb, strict=True):
                if va > vb:
                    pts += 1.0
                elif va == vb:
                    pts += 0.5
        out[a] = scale * (pts / denom)
    return out

_OBS_VUL_RE = re.compile(r"^Vul:\s*(None|N/S|E/W|All)\s*$", re.MULTILINE)


class _DdsDeal(ctypes.Structure):
    _fields_ = [
        ("trump", ctypes.c_int),
        ("first", ctypes.c_int),
        ("currentTrickSuit", ctypes.c_int * 3),
        ("currentTrickRank", ctypes.c_int * 3),
        ("remainCards", (ctypes.c_uint * 4) * 4),
    ]


class _DdsFutureTricks(ctypes.Structure):
    _fields_ = [
        ("nodes", ctypes.c_int),
        ("cards", ctypes.c_int),
        ("suit", ctypes.c_int * 13),
        ("rank", ctypes.c_int * 13),
        ("equals", ctypes.c_int * 13),
        ("score", ctypes.c_int * 13),
    ]


_DDS_LOCK = threading.Lock()
_DDS_LIB: Any | None = None
_DDS_INIT_ATTEMPTED = False


def _get_dds_lib() -> Any | None:
    """Lazy-load Bo Haglund's DDS 2.9.0 C ABI bundled inside open_spiel's pyspiel shared library."""
    global _DDS_LIB, _DDS_INIT_ATTEMPTED
    if _DDS_INIT_ATTEMPTED:
        return _DDS_LIB
    with _DDS_LOCK:
        if _DDS_INIT_ATTEMPTED:
            return _DDS_LIB
        _DDS_INIT_ATTEMPTED = True
        try:
            lib_path = getattr(pyspiel, "__file__", None)
            if not lib_path:
                return None
            lib = ctypes.CDLL(lib_path)
            if not (hasattr(lib, "SolveBoard") and hasattr(lib, "SetMaxThreads")):
                return None
            lib.SetMaxThreads.argtypes = [ctypes.c_int]
            lib.SetMaxThreads.restype = None
            lib.SolveBoard.argtypes = [
                _DdsDeal,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(_DdsFutureTricks),
                ctypes.c_int,
            ]
            lib.SolveBoard.restype = ctypes.c_int
            lib.SetMaxThreads(0)
            _DDS_LIB = lib
        except OSError:
            _DDS_LIB = None
        return _DDS_LIB


def score_bridge_contract(
    level: int,
    denom: int,
    doubled: int,
    vul: bool,
    decl_tricks: int,
) -> int:
    """Return official WBF duplicate bridge score from declarer's perspective.

    Args:
        level: Contract level in 1..7.
        denom: Strain index in OpenSpiel order (0=C, 1=D, 2=H, 3=S, 4=NT).
        doubled: 0=undoubled, 1=doubled (X), 2=redoubled (XX).
        vul: True if declarer's side is vulnerable.
        decl_tricks: Total tricks won by declarer's side (0..13).
    """
    target = 6 + level
    diff = decl_tricks - target
    if diff < 0:
        down = -diff
        if doubled == 0:
            return -(100 * down if vul else 50 * down)
        mult = 1 if doubled == 1 else 2
        if vul:
            return -mult * (200 + 300 * (down - 1))
        if down == 1:
            return -mult * 100
        if down <= 3:
            return -mult * (100 + 200 * (down - 1))
        return -mult * (500 + 300 * (down - 3))

    if denom in (0, 1):
        trick_val = 20 * level
        ot_base = 20
    elif denom in (2, 3):
        trick_val = 30 * level
        ot_base = 30
    else:
        trick_val = 40 + 30 * (level - 1)
        ot_base = 30

    if doubled == 1:
        trick_val *= 2
    elif doubled == 2:
        trick_val *= 4

    score = trick_val
    score += (500 if vul else 300) if trick_val >= 100 else 50
    if level == 6:
        score += 750 if vul else 500
    elif level == 7:
        score += 1500 if vul else 1000
    if doubled == 1:
        score += 50
    elif doubled == 2:
        score += 100

    if diff > 0:
        if doubled == 0:
            score += diff * ot_base
        elif doubled == 1:
            score += diff * (200 if vul else 100)
        else:
            score += diff * (400 if vul else 200)
    return score


def _extract_contract_and_play(
    world: pyspiel.State,
) -> tuple[int, int, int, Seat, list[int]] | None:
    """Return (level, denom, doubled_state, declarer, play_actions) from a deal world."""
    public_history = world.full_history()[NUM_CARDS:]
    last_bid_seat: Seat | None = None
    last_bid_action: int | None = None
    first_denom_bidder: dict[tuple[int, int], Seat] = {}
    doubled = 0
    play_actions: list[int] = []

    for entry in public_history:
        action = entry.action
        if action >= BIDDING_ACTION_BASE:
            if FIRST_CONTRACT_BID_ACTION <= action <= MAX_ACTION:
                seat = Seat(entry.player)
                denom = (action - FIRST_CONTRACT_BID_ACTION) % 5
                key = (seat.partnership, denom)
                if key not in first_denom_bidder:
                    first_denom_bidder[key] = seat
                last_bid_seat = seat
                last_bid_action = action
                doubled = 0
            elif action == DBL_ACTION:
                doubled = 1
            elif action == RDBL_ACTION:
                doubled = 2
        else:
            play_actions.append(action)

    if last_bid_seat is None or last_bid_action is None:
        return None
    offset = last_bid_action - FIRST_CONTRACT_BID_ACTION
    level = 1 + offset // 5
    denom = offset % 5
    declarer = first_denom_bidder[(last_bid_seat.partnership, denom)]
    return level, denom, doubled, declarer, play_actions


def _is_declarer_vulnerable(world: pyspiel.State, observer: Seat, declarer: Seat) -> bool:
    obs_str = world.observation_string(int(observer))
    m_vul = _OBS_VUL_RE.search(obs_str)
    if m_vul is None:
        return False
    vul_tok = m_vul.group(1)
    if vul_tok == "All":
        return True
    if vul_tok == "None":
        return False
    decl_is_ns = declarer.partnership == 0
    return (vul_tok == "N/S" and decl_is_ns) or (vul_tok == "E/W" and not decl_is_ns)


def solve_play_world_scores(
    world: pyspiel.State,
    observer: Seat,
) -> dict[int, float] | None:
    """Solve all legal cards in a resampled play-phase `world` via C++ DDS `SolveBoard`.

    Returns a mapping `{card_action: exact_duplicate_score_for_observer}` or `None` if
    the native solver is unavailable or the state cannot be solved.
    IMPORTANT: Caller must pass a *resampled* infostate world (never the hidden true state).
    """
    lib = _get_dds_lib()
    if lib is None:
        return None
    full_hist = world.full_history()
    if len(full_hist) < NUM_CARDS:
        return None
    extracted = _extract_contract_and_play(world)
    if extracted is None:
        return None
    level, trump_denom, doubled, declarer, play_actions = extracted
    if len(play_actions) >= NUM_CARDS:
        return None

    played_set = set(play_actions)
    dl = _DdsDeal()
    # DDS strain encoding: 0=Spades, 1=Hearts, 2=Diamonds, 3=Clubs, 4=NT.
    dl.trump = (3 - trump_denom) if trump_denom < 4 else 4

    # Track completed tricks & locate current open trick leader.
    leader = Seat((int(declarer) + 1) % 4)
    completed_tricks = 0
    decl_tricks_so_far = 0
    for trick_start in range(0, len(play_actions) - (len(play_actions) % 4), 4):
        trick_cards = play_actions[trick_start : trick_start + 4]
        trick_plays = [
            (Seat((int(leader) + offset) % 4), card)
            for offset, card in enumerate(trick_cards)
        ]
        leader = trick_winner(trick_plays, trump_denom)
        completed_tricks += 1
        if leader.partnership == declarer.partnership:
            decl_tricks_so_far += 1

    in_trick = play_actions[completed_tricks * 4 :]
    dl.first = int(leader)
    for slot in range(3):
        if slot < len(in_trick):
            card = in_trick[slot]
            dl.currentTrickSuit[slot] = 3 - int(card_suit(card))
            dl.currentTrickRank[slot] = card_rank(card) + 2
        else:
            dl.currentTrickSuit[slot] = 0
            dl.currentTrickRank[slot] = 0

    for h in range(4):
        for s in range(4):
            dl.remainCards[h][s] = 0
    for deal_idx in range(NUM_CARDS):
        card = full_hist[deal_idx].action
        if card in played_set:
            continue
        seat_idx = deal_idx % 4
        dds_suit = 3 - int(card_suit(card))
        dl.remainCards[seat_idx][dds_suit] |= 1 << (card_rank(card) + 2)

    ft = _DdsFutureTricks()
    with _DDS_LOCK:
        ret = lib.SolveBoard(dl, -1, 3, 0, ctypes.byref(ft), 0)
    if ret != 1 or ft.cards <= 0:
        return None

    decl_vul = _is_declarer_vulnerable(world, observer, declarer)
    to_move_seat = Seat((int(leader) + len(in_trick)) % 4)
    to_move_is_decl = to_move_seat.partnership == declarer.partnership
    obs_is_decl = Seat(observer).partnership == declarer.partnership
    remaining_tricks = 13 - completed_tricks

    card_scores: dict[int, float] = {}
    for i in range(ft.cards):
        dds_suit = ft.suit[i]
        os_suit = Suit(3 - dds_suit)
        score_tricks = int(ft.score[i])
        decl_rem = score_tricks if to_move_is_decl else (remaining_tricks - score_tricks)
        decl_total = decl_tricks_so_far + decl_rem
        raw_pts = score_bridge_contract(level, trump_denom, doubled, decl_vul, decl_total)
        obs_pts = float(raw_pts if obs_is_decl else -raw_pts)

        top_rank = int(ft.rank[i])
        if 2 <= top_rank <= 14:
            card_scores[card_id(os_suit, top_rank - 2)] = obs_pts
        eq_mask = int(ft.equals[i])
        if eq_mask:
            for r_val in range(2, 15):
                if eq_mask & (1 << r_val):
                    card_scores[card_id(os_suit, r_val - 2)] = obs_pts

    return card_scores


def solve_exact_remaining_tricks(
    world: pyspiel.State,
    claimer_seat: Seat,
) -> tuple[int, int] | None:
    """Return `(max_claimer_remaining_tricks, total_remaining_tricks)` via C++ DDS `SolveBoard`.

    Computes the exact double-dummy maximum number of remaining tricks `claimer_seat`'s
    partnership is guaranteed to win against optimal defense from the current play state.
    """
    lib = _get_dds_lib()
    if lib is None:
        return None
    full_hist = world.full_history()
    if len(full_hist) < NUM_CARDS:
        return None
    extracted = _extract_contract_and_play(world)
    if extracted is None:
        return None
    _level, trump_denom, _doubled, declarer, play_actions = extracted
    if len(play_actions) >= NUM_CARDS:
        return (0, 0)

    played_set = set(play_actions)
    dl = _DdsDeal()
    dl.trump = (3 - trump_denom) if trump_denom < 4 else 4

    leader = Seat((int(declarer) + 1) % 4)
    completed_tricks = 0
    for trick_start in range(0, len(play_actions) - (len(play_actions) % 4), 4):
        trick_cards = play_actions[trick_start : trick_start + 4]
        trick_plays = [
            (Seat((int(leader) + offset) % 4), card)
            for offset, card in enumerate(trick_cards)
        ]
        leader = trick_winner(trick_plays, trump_denom)
        completed_tricks += 1

    in_trick = play_actions[completed_tricks * 4 :]
    dl.first = int(leader)
    for slot in range(3):
        if slot < len(in_trick):
            card = in_trick[slot]
            dl.currentTrickSuit[slot] = 3 - int(card_suit(card))
            dl.currentTrickRank[slot] = card_rank(card) + 2
        else:
            dl.currentTrickSuit[slot] = 0
            dl.currentTrickRank[slot] = 0

    for h in range(4):
        for s in range(4):
            dl.remainCards[h][s] = 0
    for deal_idx in range(NUM_CARDS):
        card = full_hist[deal_idx].action
        if card in played_set:
            continue
        seat_idx = deal_idx % 4
        dds_suit = 3 - int(card_suit(card))
        dl.remainCards[seat_idx][dds_suit] |= 1 << (card_rank(card) + 2)

    ft = _DdsFutureTricks()
    with _DDS_LOCK:
        ret = lib.SolveBoard(dl, -1, 1, 0, ctypes.byref(ft), 0)
    if ret != 1 or ft.cards <= 0:
        return None

    remaining_tricks = 13 - completed_tricks
    to_move_seat = Seat((int(leader) + len(in_trick)) % 4)
    to_move_tricks = int(ft.score[0])
    if to_move_seat.partnership == Seat(claimer_seat).partnership:
        max_claimer_rem = to_move_tricks
    else:
        max_claimer_rem = remaining_tricks - to_move_tricks
    max_claimer_rem = max(0, min(remaining_tricks, max_claimer_rem))
    return (max_claimer_rem, remaining_tricks)


def _visible_dummy_seat(state: pyspiel.State) -> Seat | None:
    if state.current_phase() == 1:
        return None
    public_history = state.full_history()[NUM_CARDS:]
    last_bid_seat: Seat | None = None
    last_bid_action: int | None = None
    first_denom_bidder: dict[tuple[int, int], Seat] = {}
    has_play_action = False

    for entry in public_history:
        action = entry.action
        if action >= BIDDING_ACTION_BASE:
            seat = Seat(entry.player)
            if FIRST_CONTRACT_BID_ACTION <= action <= MAX_ACTION:
                denom = (action - FIRST_CONTRACT_BID_ACTION) % 5
                key = (seat.partnership, denom)
                if key not in first_denom_bidder:
                    first_denom_bidder[key] = seat
                last_bid_seat = seat
                last_bid_action = action
        else:
            has_play_action = True
            break

    if not has_play_action or last_bid_seat is None or last_bid_action is None:
        return None

    trump_denom = (last_bid_action - FIRST_CONTRACT_BID_ACTION) % 5
    declarer = first_denom_bidder[(last_bid_seat.partnership, trump_denom)]
    return declarer.partner


def _dealt_hand(world: pyspiel.State, seat: Seat) -> list[int]:
    dealt = world.full_history()[:NUM_CARDS]
    seat_idx = int(seat)
    return [dealt[4 * r + seat_idx].action for r in range(13)]


def _dealt_hands_map(world: pyspiel.State) -> dict[Seat, list[int]]:
    dealt = world.full_history()[:NUM_CARDS]
    return {
        seat: [dealt[4 * r + int(seat)].action for r in range(13)]
        for seat in Seat
    }


def _split_constraint_penalty(
    cards: list[int], constraint: SeatConstraint
) -> tuple[float, float]:
    """Return `(hcp_penalty, suit_penalty)` — both `0.0` when `cards` satisfy bounds."""
    hcp_pen = 0.0
    hcp = hand_hcp(cards)
    if hcp < constraint.min_hcp:
        hcp_pen = float(constraint.min_hcp - hcp)
    elif hcp > constraint.max_hcp:
        hcp_pen = float(hcp - constraint.max_hcp)

    suit_pen = 0.0
    if constraint.min_suit_lengths or constraint.max_suit_lengths:
        counts = [0, 0, 0, 0]
        for c in cards:
            counts[int(card_suit(c))] += 1
        for suit, min_len in constraint.min_suit_lengths.items():
            si = int(suit)
            if counts[si] < min_len:
                suit_pen += 4.0 * float(min_len - counts[si])
        for suit, max_len in constraint.max_suit_lengths.items():
            si = int(suit)
            if counts[si] > max_len:
                suit_pen += 4.0 * float(counts[si] - max_len)
    return hcp_pen, suit_pen


def _constraint_penalty(cards: list[int], constraint: SeatConstraint) -> float:
    """Return 0.0 if `cards` satisfy hard HCP/suit-length bounds, else soft violation distance."""
    hcp_pen, suit_pen = _split_constraint_penalty(cards, constraint)
    return hcp_pen + suit_pen


def _public_voids_from_entries(
    public_entries: list[Any],
) -> tuple[dict[Seat, set[Suit]], set[int]]:
    """Extract publicly revealed voids and played cards from `world.full_history()[52:]`."""
    voids: dict[Seat, set[Suit]] = {s: set() for s in Seat}
    last_bid_seat: Seat | None = None
    last_bid_action: int | None = None
    first_denom_bidder: dict[tuple[int, int], Seat] = {}
    play_actions: list[int] = []

    for entry in public_entries:
        action = entry.action
        if action >= BIDDING_ACTION_BASE:
            seat = Seat(entry.player)
            if FIRST_CONTRACT_BID_ACTION <= action <= MAX_ACTION:
                denom = (action - FIRST_CONTRACT_BID_ACTION) % 5
                key = (seat.partnership, denom)
                if key not in first_denom_bidder:
                    first_denom_bidder[key] = seat
                last_bid_seat = seat
                last_bid_action = action
        else:
            play_actions.append(action)

    played_set = set(play_actions)
    if last_bid_seat is None or last_bid_action is None or not play_actions:
        return voids, played_set

    trump_denom = (last_bid_action - FIRST_CONTRACT_BID_ACTION) % 5
    declarer = first_denom_bidder[(last_bid_seat.partnership, trump_denom)]
    leader = Seat((int(declarer) + 1) % 4)

    for trick_start in range(0, len(play_actions), 4):
        trick_cards = play_actions[trick_start : trick_start + 4]
        led_suit = card_suit(trick_cards[0])
        trick_plays: list[tuple[Seat, int]] = [(leader, trick_cards[0])]
        for offset, card in enumerate(trick_cards[1:], start=1):
            seat = Seat((int(leader) + offset) % 4)
            trick_plays.append((seat, card))
            if card_suit(card) != led_suit:
                voids[seat].add(led_suit)
        if len(trick_cards) == 4:
            leader = trick_winner(trick_plays, trump_denom)

    return voids, played_set


def _seat_stats_energy(
    hcp: int,
    suit_counts: list[int],
    sym_c: SeatConstraint | None,
    l1_c: SeatConstraint | None,
    *,
    l1_hcp_w: float,
    l1_suit_w: float,
) -> float:
    energy = 0.0
    if sym_c is not None:
        hp = 0.0
        if hcp < sym_c.min_hcp:
            hp = float(sym_c.min_hcp - hcp)
        elif hcp > sym_c.max_hcp:
            hp = float(hcp - sym_c.max_hcp)
        sp = 0.0
        for suit, min_len in sym_c.min_suit_lengths.items():
            si = int(suit)
            if suit_counts[si] < min_len:
                sp += 4.0 * float(min_len - suit_counts[si])
        for suit, max_len in sym_c.max_suit_lengths.items():
            si = int(suit)
            if suit_counts[si] > max_len:
                sp += 4.0 * float(suit_counts[si] - max_len)
        energy += 2.0 * (hp + sp)
    if l1_c is not None:
        hp = 0.0
        if hcp < l1_c.min_hcp:
            hp = float(l1_c.min_hcp - hcp)
        elif hcp > l1_c.max_hcp:
            hp = float(hcp - l1_c.max_hcp)
        sp = 0.0
        for suit, min_len in l1_c.min_suit_lengths.items():
            si = int(suit)
            if suit_counts[si] < min_len:
                sp += 4.0 * float(min_len - suit_counts[si])
        for suit, max_len in l1_c.max_suit_lengths.items():
            si = int(suit)
            if suit_counts[si] > max_len:
                sp += 4.0 * float(suit_counts[si] - max_len)
        energy += (l1_hcp_w * hp) + (l1_suit_w * sp)
    return energy


def _repair_world_via_swaps(
    world: pyspiel.State,
    hidden_seats: list[Seat],
    sym_map: dict[Seat, SeatConstraint],
    l1_map: dict[Seat, SeatConstraint],
    *,
    l1_hcp_w: float,
    l1_suit_w: float,
    rng: random.Random,
    max_steps: int = 36,
) -> pyspiel.State:
    """Repair a resampled near-match world via legal unplayed-card swaps between hidden seats.

    Strictly fair-play: reads ONLY the already-resampled `world` (never the true hidden state)
    and preserves observer/dummy hands, every played card, and every publicly shown void.
    """
    if len(hidden_seats) < 2:
        return world

    full_hist = world.full_history()
    if len(full_hist) < NUM_CARDS:
        return world
    dealt = [e.action for e in full_hist[:NUM_CARDS]]
    pub_entries = full_hist[NUM_CARDS:]
    pub_actions = [e.action for e in pub_entries]
    public_voids, played_set = _public_voids_from_entries(pub_entries)

    hands: dict[Seat, list[int]] = {
        s: [dealt[4 * r + int(s)] for r in range(13)] for s in Seat
    }
    hcp_by_seat: dict[Seat, int] = {}
    counts_by_seat: dict[Seat, list[int]] = {}
    movable: dict[Seat, list[int]] = {}
    for s in hidden_seats:
        cards = hands[s]
        hcp_by_seat[s] = hand_hcp(cards)
        cnt = [0, 0, 0, 0]
        mov: list[int] = []
        for idx, c in enumerate(cards):
            cnt[int(card_suit(c))] += 1
            if c not in played_set:
                mov.append(idx)
        counts_by_seat[s] = cnt
        movable[s] = mov

    seat_e: dict[Seat, float] = {
        s: _seat_stats_energy(
            hcp_by_seat[s],
            counts_by_seat[s],
            sym_map.get(s),
            l1_map.get(s),
            l1_hcp_w=l1_hcp_w,
            l1_suit_w=l1_suit_w,
        )
        for s in hidden_seats
    }
    orig_total = sum(seat_e.values())
    cur_total = orig_total
    if cur_total <= 0.0:
        return world

    pairs = [
        (hidden_seats[i], hidden_seats[j])
        for i in range(len(hidden_seats))
        for j in range(i + 1, len(hidden_seats))
    ]
    for _ in range(max_steps):
        if cur_total <= 0.0:
            break
        improved = False
        rng.shuffle(pairs)
        for sa, sb in pairs:
            ma = movable[sa]
            mb = movable[sb]
            if not ma or not mb:
                continue
            va = public_voids[sa]
            vb = public_voids[sb]
            ha = hands[sa]
            hb = hands[sb]
            ca_cnt = counts_by_seat[sa]
            cb_cnt = counts_by_seat[sb]
            hcp_a = hcp_by_seat[sa]
            hcp_b = hcp_by_seat[sb]
            sym_a, l1_a = sym_map.get(sa), l1_map.get(sa)
            sym_b, l1_b = sym_map.get(sb), l1_map.get(sb)
            old_pair_e = seat_e[sa] + seat_e[sb]

            rng.shuffle(ma)
            rng.shuffle(mb)
            found_swap = False
            for ia in ma:
                ca = ha[ia]
                suit_a = card_suit(ca)
                if suit_a in vb:
                    continue
                si_a = int(suit_a)
                pt_a = max(0, card_rank(ca) - 8)
                for ib in mb:
                    cb = hb[ib]
                    suit_b = card_suit(cb)
                    if suit_b in va:
                        continue
                    si_b = int(suit_b)
                    pt_b = max(0, card_rank(cb) - 8)
                    if si_a == si_b and pt_a == pt_b:
                        continue
                    # O(1) incremental swap trial
                    ca_cnt[si_a] -= 1
                    ca_cnt[si_b] += 1
                    cb_cnt[si_b] -= 1
                    cb_cnt[si_a] += 1
                    new_hcp_a = hcp_a - pt_a + pt_b
                    new_hcp_b = hcp_b - pt_b + pt_a
                    new_ea = _seat_stats_energy(
                        new_hcp_a,
                        ca_cnt,
                        sym_a,
                        l1_a,
                        l1_hcp_w=l1_hcp_w,
                        l1_suit_w=l1_suit_w,
                    )
                    new_eb = _seat_stats_energy(
                        new_hcp_b,
                        cb_cnt,
                        sym_b,
                        l1_b,
                        l1_hcp_w=l1_hcp_w,
                        l1_suit_w=l1_suit_w,
                    )
                    if new_ea + new_eb + 1e-9 < old_pair_e:
                        ha[ia], hb[ib] = cb, ca
                        hcp_by_seat[sa] = new_hcp_a
                        hcp_by_seat[sb] = new_hcp_b
                        seat_e[sa] = new_ea
                        seat_e[sb] = new_eb
                        cur_total = cur_total - old_pair_e + new_ea + new_eb
                        improved = True
                        found_swap = True
                        break
                    # Undo counts
                    ca_cnt[si_a] += 1
                    ca_cnt[si_b] -= 1
                    cb_cnt[si_b] += 1
                    cb_cnt[si_a] -= 1
                if found_swap:
                    break
            if improved:
                break
        if not improved:
            break

    if cur_total + 1e-9 >= orig_total:
        return world

    try:
        repaired = world.get_game().new_initial_state()
        for r in range(13):
            for seat_idx in range(4):
                repaired.apply_action(hands[Seat(seat_idx)][r])
        for action in pub_actions:
            repaired.apply_action(action)
        return repaired
    except Exception:
        return world


def _matches_constraint(cards: list[int], constraint: SeatConstraint) -> bool:
    """Enforces hard HCP and suit-length bounds; likely_cards stays a soft Strategist hint."""
    return _constraint_penalty(cards, constraint) == 0.0


def infer_symbolic_auction_constraints(
    state: pyspiel.State,
    observer: Seat,
    system_id: str = "sayc",
    *,
    opponent_system_id: str | None = None,
) -> dict[Seat, SeatConstraint]:
    """Infer conservative HCP and suit-length bounds strictly from public auction calls.

    Uses `system_id` for `observer`'s partnership and `opponent_system_id` (defaulting to
    `system_id`) for the opposing partnership so asymmetric system matchups (e.g., CCBA vs.
    Precision strong 1C or Acol weak 1NT) are modeled accurately.

    FAIR-PLAY INVARIANT: Inspects ONLY `state.full_history()[NUM_CARDS:]` (public calls),
    never touching dealt card identities `[:NUM_CARDS]`. Excludes `observer` and any visible dummy.
    """
    observer = Seat(observer)
    visible_dummy = _visible_dummy_seat(state)
    our_sys = (system_id or "sayc").strip().lower()
    opp_sys = (opponent_system_id or our_sys).strip().lower()

    def _side_flags(partnership: int) -> tuple[bool, bool, bool]:
        sk = our_sys if partnership == observer.partnership else opp_sys
        return (sk == "precision", sk == "polish_club", sk == "acol")

    public_history = state.full_history()[NUM_CARDS:]
    calls: list[tuple[Seat, int]] = []
    for entry in public_history:
        if entry.action >= BIDDING_ACTION_BASE:
            calls.append((Seat(entry.player), int(entry.action)))
        else:
            break

    min_hcp: dict[Seat, int] = {s: 0 for s in Seat}
    max_hcp: dict[Seat, int] = {s: 37 for s in Seat}
    min_len: dict[Seat, dict[Suit, int]] = {s: {} for s in Seat}

    opening_bid: tuple[Seat, int, int, int] | None = None  # (seat, call_idx, level, denom)
    opener_side_bid_nt = False
    is_weak_preempt_open = False
    partner_raised_open_suit = False
    passed_before_open: set[Seat] = set()
    first_action_seen: set[Seat] = set()
    non_pass_bid_seen: set[Seat] = set()
    last_contract_denom_by_side: dict[int, set[int]] = {0: set(), 1: set()}
    doubled_opening_seat: set[Seat] = set()
    two_suiter_seats: set[Seat] = set()
    last_contract_bid: tuple[Seat, int, int] | None = None  # (seat, level, denom)
    passes_since_bid = 0
    side_has_contract_bid: dict[int, bool] = {0: False, 1: False}
    pending_double: tuple[Seat, int, int, int, bool] | None = None  # (doubler, level, denom, passes_since, is_takeout)
    pending_4nt_side: int | None = None

    for idx, (seat, act) in enumerate(calls):
        side = seat.partnership
        is_precision, is_polish, is_acol = _side_flags(side)
        if act == PASS_ACTION:
            passes_since_bid += 1
            if pending_double is not None:
                dbl_seat, dbl_lvl, dbl_denom, dbl_passes, is_to = pending_double
                if (
                    is_to
                    and seat == dbl_seat.partner
                    and dbl_passes == 1
                    and dbl_lvl <= 3
                    and dbl_denom < 4
                ):
                    # Passed partner's takeout/reopening double for penalty -> trump stack!
                    dbl_suit = Suit(dbl_denom)
                    min_len[seat][dbl_suit] = max(min_len[seat].get(dbl_suit, 0), 4)
                pending_double = (dbl_seat, dbl_lvl, dbl_denom, dbl_passes + 1, is_to)

            if opening_bid is None:
                # Unopened 1st/2nd/3rd seat pass -> below opening strength
                if idx < 3:
                    max_hcp[seat] = min(max_hcp[seat], 12)
                passed_before_open.add(seat)
            else:
                open_seat, open_idx, open_lvl, open_denom = opening_bid
                # Uncontested pass directly facing partner's 1-level natural opening
                if (
                    seat == open_seat.partner
                    and idx == open_idx + 2
                    and calls[open_idx + 1][1] == PASS_ACTION
                    and open_lvl == 1
                    and open_denom < 4
                    and not (open_denom == 0 and (is_precision or is_polish))
                ):
                    max_hcp[seat] = min(max_hcp[seat], 6)
            first_action_seen.add(seat)
            continue

        if act == DBL_ACTION:
            if last_contract_bid is not None:
                bid_seat, bid_lvl, bid_denom = last_contract_bid
                if bid_seat.partnership != side and bid_lvl <= 3 and bid_denom < 4:
                    # Reopening/balancing double (after 2 passes: e.g. 1H - 2D - P - P - X)
                    # OR direct takeout double when doubler's side has NOT yet made a bid.
                    is_reopening = passes_since_bid == 2
                    is_fresh_takeout = passes_since_bid == 0 and not side_has_contract_bid[side]
                    is_takeout = is_reopening or is_fresh_takeout
                    pending_double = (seat, bid_lvl, bid_denom, 0, is_takeout)
                    if not is_takeout and passes_since_bid == 0 and bid_lvl <= 2:
                        # Direct-seat penalty double after our side already bid: doubler holds trumps.
                        min_len[seat][Suit(bid_denom)] = max(
                            min_len[seat].get(Suit(bid_denom), 0), 4
                        )
                else:
                    pending_double = None
            passes_since_bid = 0
            if opening_bid is not None and seat not in non_pass_bid_seen:
                open_seat, open_idx, open_lvl, _ = opening_bid
                if open_seat.partnership != side and open_lvl <= 2:
                    min_hcp[seat] = max(min_hcp[seat], 11)
                    doubled_opening_seat.add(seat)
            first_action_seen.add(seat)
            non_pass_bid_seen.add(seat)
            continue

        if act == RDBL_ACTION:
            pending_double = None
            passes_since_bid = 0
            first_action_seen.add(seat)
            non_pass_bid_seen.add(seat)
            continue

        if FIRST_CONTRACT_BID_ACTION <= act <= MAX_ACTION:
            pending_double = None
            passes_since_bid = 0
            offset = act - FIRST_CONTRACT_BID_ACTION
            level = 1 + offset // 5
            denom = offset % 5  # 0=C, 1=D, 2=H, 3=S, 4=NT
            suit_enum = Suit(denom) if denom < 4 else None
            is_rkcb_answer = (
                pending_4nt_side == side and level == 5 and denom in (0, 1, 2, 3)
            )
            if is_rkcb_answer:
                # 5C/5D/5H/5S answer to partner's 4NT keycard ask is artificial; do NOT assign suit length.
                pending_4nt_side = None
                last_contract_bid = (seat, level, denom)
                side_has_contract_bid[side] = True
                first_action_seen.add(seat)
                non_pass_bid_seen.add(seat)
                continue

            if opening_bid is None:
                opening_bid = (seat, idx, level, denom)
                if level == 1:
                    if denom == 4:  # 1NT
                        opener_side_bid_nt = True
                        if is_acol:
                            min_hcp[seat] = max(min_hcp[seat], 11)
                            max_hcp[seat] = min(max_hcp[seat], 15)
                        elif is_precision:
                            min_hcp[seat] = max(min_hcp[seat], 12)
                            max_hcp[seat] = min(max_hcp[seat], 16)
                        else:
                            min_hcp[seat] = max(min_hcp[seat], 14)
                            max_hcp[seat] = min(max_hcp[seat], 18)
                    elif denom == 0 and is_precision:
                        min_hcp[seat] = max(min_hcp[seat], 16)
                    elif denom == 0 and is_polish:
                        min_hcp[seat] = max(min_hcp[seat], 11)
                    else:
                        min_hcp[seat] = max(min_hcp[seat], 10 if idx >= 2 else 11)
                        if is_precision:
                            max_hcp[seat] = min(max_hcp[seat], 16)
                        elif is_polish:
                            max_hcp[seat] = min(max_hcp[seat], 18)
                        if suit_enum is not None:
                            if denom in (2, 3):  # 1H/1S
                                min_len[seat][suit_enum] = max(
                                    min_len[seat].get(suit_enum, 0), 4 if is_acol else 5
                                )
                            elif denom == 1 and not is_precision:
                                min_len[seat][suit_enum] = max(
                                    min_len[seat].get(suit_enum, 0), 3
                                )
                elif level == 2:
                    if denom == 4:  # 2NT
                        opener_side_bid_nt = True
                        min_hcp[seat] = max(min_hcp[seat], 19)
                        max_hcp[seat] = min(max_hcp[seat], 22)
                    elif denom == 0:
                        if is_precision or is_polish:
                            min_hcp[seat] = max(min_hcp[seat], 10)
                            max_hcp[seat] = min(max_hcp[seat], 16)
                            min_len[seat][Suit.CLUBS] = max(min_len[seat].get(Suit.CLUBS, 0), 5)
                        else:
                            min_hcp[seat] = max(min_hcp[seat], 19)
                    elif suit_enum is not None and not (denom == 1 and (is_precision or is_polish)):
                        # Weak two 2D/2H/2S (conservative 5+ suit, 4..12 HCP)
                        is_weak_preempt_open = True
                        min_hcp[seat] = max(min_hcp[seat], 4)
                        max_hcp[seat] = min(max_hcp[seat], 12)
                        min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), 5)
                elif level == 3 and suit_enum is not None:
                    is_weak_preempt_open = True
                    min_hcp[seat] = max(min_hcp[seat], 3)
                    max_hcp[seat] = min(max_hcp[seat], 12)
                    min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), 6)
                elif level == 4 and suit_enum is not None:
                    is_weak_preempt_open = True
                    min_hcp[seat] = max(min_hcp[seat], 3)
                    max_hcp[seat] = min(max_hcp[seat], 12)
                    min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), 7)
            else:
                open_seat, open_idx, open_lvl, open_denom = opening_bid
                opp_side = 1 - side
                open_is_precision, open_is_polish, _open_is_acol = _side_flags(
                    open_seat.partnership
                )
                is_opp_cuebid = denom < 4 and denom in last_contract_denom_by_side[opp_side]
                if level == 4 and denom == 4:
                    # 4NT keycard / quantitative slam bid
                    pending_4nt_side = side
                    if seat.partnership == open_seat.partnership and is_weak_preempt_open and seat == open_seat.partner:
                        min_hcp[seat] = max(min_hcp[seat], 16)
                    elif seat.partnership == open_seat.partnership:
                        min_hcp[seat] = max(min_hcp[seat], 13)
                elif seat.partnership != open_seat.partnership:
                    # Michaels cuebid (direct 2-level cuebid of opponent's natural 1-level suit)
                    if (
                        seat not in non_pass_bid_seen
                        and is_opp_cuebid
                        and level == 2
                        and open_lvl == 1
                        and open_denom < 4
                        and denom == open_denom
                        and not opener_side_bid_nt
                        and not (open_denom == 0 and open_is_precision)
                    ):
                        min_hcp[seat] = max(min_hcp[seat], 5)
                        if denom in (0, 1):
                            min_len[seat][Suit.HEARTS] = max(
                                min_len[seat].get(Suit.HEARTS, 0), 5
                            )
                            min_len[seat][Suit.SPADES] = max(
                                min_len[seat].get(Suit.SPADES, 0), 5
                            )
                        elif denom == 2:
                            min_len[seat][Suit.SPADES] = max(
                                min_len[seat].get(Suit.SPADES, 0), 5
                            )
                        elif denom == 3:
                            min_len[seat][Suit.HEARTS] = max(
                                min_len[seat].get(Suit.HEARTS, 0), 5
                            )
                        two_suiter_seats.add(seat)
                    # First free defensive bid over opponent opening (also applies to passed hands!)
                    elif seat not in non_pass_bid_seen and not is_opp_cuebid:
                        if level == 1 and denom == 4:  # 1NT overcall
                            min_hcp[seat] = max(min_hcp[seat], 14)
                            max_hcp[seat] = min(max_hcp[seat], 18)
                        elif (
                            level == 2
                            and denom == 4
                            and open_lvl == 1
                            and open_denom < 4
                            and not opener_side_bid_nt
                            and not (open_denom == 0 and open_is_precision)
                        ):
                            # Unusual 2NT two-suiter: 5+5+ in the two lowest unbid suits
                            unbid_suits = [
                                Suit(d)
                                for d in (0, 1, 2, 3)
                                if d not in last_contract_denom_by_side[opp_side]
                            ]
                            if len(unbid_suits) >= 2:
                                min_hcp[seat] = max(min_hcp[seat], 5)
                                min_len[seat][unbid_suits[0]] = max(
                                    min_len[seat].get(unbid_suits[0], 0), 5
                                )
                                min_len[seat][unbid_suits[1]] = max(
                                    min_len[seat].get(unbid_suits[1], 0), 5
                                )
                                two_suiter_seats.add(seat)
                        elif level == 1 and suit_enum is not None:
                            min_hcp[seat] = max(min_hcp[seat], 7)
                            min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), 4)
                        elif level == 2 and suit_enum is not None and open_lvl == 1:
                            if seat.partner in two_suiter_seats:
                                pass  # Preference over partner's 2-suiter (may be 2-3 cards)
                            elif not (denom in (0, 1) and open_denom == 4):
                                is_single_jump = open_denom < 4 and denom > open_denom and (
                                    last_contract_bid is not None and last_contract_bid[1] == 1 and last_contract_bid[2] < denom
                                )
                                if is_single_jump and seat.partner not in doubled_opening_seat:
                                    # Weak jump overcall (e.g. 1C - 2S, 1D - 2H): 6+ card suit, preemptive.
                                    min_hcp[seat] = max(min_hcp[seat], 4)
                                    max_hcp[seat] = min(max_hcp[seat], 12)
                                    min_len[seat][suit_enum] = max(
                                        min_len[seat].get(suit_enum, 0), 6
                                    )
                                else:
                                    min_hcp[seat] = max(min_hcp[seat], 5)
                                    min_len[seat][suit_enum] = max(
                                        min_len[seat].get(suit_enum, 0), 5
                                    )
                        elif level == 3 and suit_enum is not None and not opener_side_bid_nt:
                            if seat.partner in two_suiter_seats:
                                pass  # Forced preference over partner's Unusual 2NT / Michaels (e.g. 3S on J87)
                            else:
                                is_jump_overcall_3 = (
                                    open_lvl == 1
                                    and seat.partner not in doubled_opening_seat
                                    and last_contract_bid is not None
                                    and last_contract_bid[1] == 1
                                )
                                if is_jump_overcall_3:
                                    # Direct jump overcall to 3-level over 1X (e.g. 1S - 3H): 7+ card preempt!
                                    min_hcp[seat] = max(min_hcp[seat], 3)
                                    max_hcp[seat] = min(max_hcp[seat], 12)
                                    min_len[seat][suit_enum] = max(
                                        min_len[seat].get(suit_enum, 0), 7
                                    )
                                else:
                                    # Advancing partner's takeout double / competitive 3-level bid
                                    min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), 4)
                    elif (
                        level == 3
                        and suit_enum is not None
                        and not is_opp_cuebid
                        and not opener_side_bid_nt
                        and seat.partner not in two_suiter_seats
                    ):
                        if open_seat.partner != seat and denom < 4:
                            min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), 4)
                    if level == 3 and denom == 4 and seat in doubled_opening_seat:
                        # Double then jump/bid 3NT shows a strong hand (15+ HCP)
                        min_hcp[seat] = max(min_hcp[seat], 15)
                else:
                    # Responder to opening bid (natural non-artificial slots — applies to passed hands too!)
                    if (
                        seat == open_seat.partner
                        and seat not in non_pass_bid_seen
                        and not opener_side_bid_nt
                        and open_lvl == 1
                        and not (open_denom == 0 and (is_precision or is_polish))
                    ):
                        if level == 1 and suit_enum is not None:
                            min_hcp[seat] = max(min_hcp[seat], 5)
                            min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), 4)
                        elif level == 2 and denom == 4 and not side_has_contract_bid[opp_side]:
                            if open_denom in (0, 1):
                                # Natural invitational 1m - 2NT (10-12 balanced)
                                min_hcp[seat] = max(min_hcp[seat], 10)
                                max_hcp[seat] = min(max_hcp[seat], 12)
                            elif open_denom in (2, 3) and not is_acol:
                                # Jacoby 2NT (GF 4+ trump support)
                                min_hcp[seat] = max(min_hcp[seat], 12)
                                min_len[seat][Suit(open_denom)] = max(
                                    min_len[seat].get(Suit(open_denom), 0), 4
                                )
                        elif level == 2 and suit_enum is not None and denom != open_denom and not is_opp_cuebid:
                            min_hcp[seat] = max(min_hcp[seat], 10 if (open_denom == 3 and denom == 2) else 9)
                            req_len = 5 if (open_denom == 3 and denom == 2 and not is_acol) else 4
                            min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), req_len)
                    if (
                        seat == open_seat.partner
                        and open_lvl == 1
                        and open_denom in (2, 3)
                        and denom == open_denom
                        and level in (2, 3, 4)
                    ):
                        partner_raised_open_suit = True
                        min_len[seat][Suit(open_denom)] = max(
                            min_len[seat].get(Suit(open_denom), 0), 3
                        )
                    if (
                        seat == open_seat
                        and open_lvl == 2
                        and open_denom == 0
                        and not (is_precision or is_polish)
                        and level == 2
                        and denom == 4
                    ):
                        min_hcp[seat] = max(min_hcp[seat], 20)
                        max_hcp[seat] = min(max_hcp[seat], 26)
                    if (
                        seat == open_seat
                        and level == 2
                        and denom == open_denom
                        and suit_enum is not None
                        and open_lvl == 1
                        and not partner_raised_open_suit
                    ):
                        req_reb = 6 if (open_denom in (2, 3) and not is_acol) else 5
                        min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), req_reb)
                    if (
                        seat == open_seat
                        and level == 5
                        and denom == open_denom
                        and open_denom in (2, 3)
                        and open_lvl == 1
                        and last_contract_bid is not None
                        and last_contract_bid[0].partnership != side
                        and suit_enum is not None
                    ):
                        # Opener competing unilaterally to 5M over an enemy 5-level bid shows 6+ trumps.
                        min_len[seat][suit_enum] = max(min_len[seat].get(suit_enum, 0), 6)

            if denom < 4:
                last_contract_denom_by_side[side].add(denom)
            side_has_contract_bid[side] = True
            last_contract_bid = (seat, level, denom)
            first_action_seen.add(seat)
            non_pass_bid_seen.add(seat)

    result: dict[Seat, SeatConstraint] = {}
    for seat in Seat:
        if seat == observer or seat == visible_dummy:
            continue
        lo = min_hcp[seat]
        hi = max_hcp[seat]
        if lo > hi:
            # Passed hand that later overcalled/bid aggressively: relax upper bound softly.
            hi = max(lo, 14)
        lens = min_len[seat]
        if lo > 0 or hi < 37 or lens:
            result[seat] = SeatConstraint(
                seat=seat,
                min_hcp=lo,
                max_hcp=hi,
                min_suit_lengths=lens,
            )
    return result


class RuleDDSEvaluator:
    def __init__(
        self,
        num_worlds: int = 16,
        max_rejection_factor: int = 8,
        max_make_prob_drop: float = 0.20,
        mp_max_make_prob_drop: float = 0.25,
        max_ev_drop: float | None = 45.0,
        rng_seed: int | None = None,
    ) -> None:
        if isinstance(num_worlds, bool) or num_worlds < 1:
            raise ValueError(f"num_worlds must be >= 1, got {num_worlds}")
        if isinstance(max_rejection_factor, bool) or max_rejection_factor < 1:
            raise ValueError(
                f"max_rejection_factor must be >= 1, got {max_rejection_factor}"
            )
        if isinstance(max_make_prob_drop, bool) or not (
            0.0 <= max_make_prob_drop <= 1.0
        ):
            raise ValueError(
                f"max_make_prob_drop must be in [0.0, 1.0], got {max_make_prob_drop}"
            )
        if isinstance(mp_max_make_prob_drop, bool) or not (
            0.0 <= mp_max_make_prob_drop <= 1.0
        ):
            raise ValueError(
                f"mp_max_make_prob_drop must be in [0.0, 1.0], got {mp_max_make_prob_drop}"
            )
        if max_ev_drop is not None and (
            isinstance(max_ev_drop, bool)
            or not isinstance(max_ev_drop, (int, float))
            or not math.isfinite(max_ev_drop)
            or max_ev_drop < 0.0
        ):
            raise ValueError(f"max_ev_drop must be a finite number >= 0.0, got {max_ev_drop!r}")

        self.num_worlds = num_worlds
        self.max_rejection_factor = max_rejection_factor
        self.max_make_prob_drop = max_make_prob_drop
        self.mp_max_make_prob_drop = mp_max_make_prob_drop
        self.max_ev_drop = float(max_ev_drop) if max_ev_drop is not None else None
        self._rng = random.Random(rng_seed)

    def sample_consistent_worlds(
        self,
        state: pyspiel.State,
        observer: Seat,
        strategy: StrategyState | None = None,
        *,
        target_worlds: int | None = None,
        system_id: str | None = None,
        opponent_system_id: str | None = None,
    ) -> list[pyspiel.State]:
        """Samples infostate worlds ranked by soft HCP/suit-length constraint fit."""
        observer = Seat(observer)
        if state.current_phase() == 0:
            raise ValueError("Cannot sample worlds during incomplete deal phase")

        desired = self.num_worlds if target_worlds is None else max(1, int(target_worlds))
        visible_dummy = _visible_dummy_seat(state)
        l1_constraints = strategy.seat_constraints if strategy is not None else None
        symbolic: dict[Seat, SeatConstraint] = (
            infer_symbolic_auction_constraints(
                state,
                observer,
                system_id=system_id,
                opponent_system_id=opponent_system_id,
            )
            if (state.current_phase() == 2 and system_id is not None)
            else {}
        )
        symbolic_items = sorted(
            (
                (seat, c)
                for seat, c in symbolic.items()
                if seat != observer and seat != visible_dummy
            ),
            key=lambda item: int(item[0]),
        )
        l1_items: list[tuple[Seat, SeatConstraint]] = []
        if l1_constraints:
            for seat_key, c in sorted(l1_constraints.items(), key=lambda item: int(Seat(item[0]))):
                target = Seat(seat_key)
                if target != observer and target != visible_dummy:
                    l1_items.append((target, c))

        is_play = state.current_phase() == 2
        play_count = (
            sum(
                1
                for e in state.full_history()[NUM_CARDS:]
                if e.action < BIDDING_ACTION_BASE
            )
            if is_play
            else 0
        )
        # Endgame L1 decay: once >= 28 cards (Tricks 8+) have been played, observed voids
        # and exact symbolic auction bounds dominate stale Trick-1 L1 guesses.
        if is_play and play_count >= 28 and symbolic_items:
            l1_items = []

        if not symbolic_items and not l1_items:
            return [
                state.resample_from_infostate(int(observer), self._rng.random)
                for _ in range(desired)
            ]

        if is_play:
            if visible_dummy is None:
                max_attempts = max(desired * self.max_rejection_factor, min(desired * 64, 2400))
            else:
                max_attempts = max(desired * self.max_rejection_factor, min(desired * 48, 1200))
        else:
            max_attempts = desired * self.max_rejection_factor

        # Weight verified public-auction symbolic constraints strictly heavier than noisy L1
        # estimates, and taper cached Trick-1 L1 weights on Tricks 6-7 (`play_count >= 20`)
        # while keeping Tricks 1-5 singleton-ruff switches intact.
        if is_play and play_count >= 20:
            l1_hcp_w = 0.15 if symbolic_items else 0.35
            l1_suit_w = 0.35 if symbolic_items else 0.50
        else:
            l1_hcp_w = 0.35 if symbolic_items else 1.0
            l1_suit_w = 1.0 if symbolic_items else 1.0
        exact: list[pyspiel.State] = []
        near_matches: list[tuple[float, int, pyspiel.State]] = []

        for draw_idx in range(max_attempts):
            world = state.resample_from_infostate(int(observer), self._rng.random)
            hands_map = _dealt_hands_map(world)
            sym_pen = 0.0
            for seat, constraint in symbolic_items:
                hp, sp = _split_constraint_penalty(hands_map[seat], constraint)
                sym_pen += hp + sp
            l1_hcp_pen = 0.0
            l1_suit_pen = 0.0
            for seat, constraint in l1_items:
                hp, sp = _split_constraint_penalty(hands_map[seat], constraint)
                l1_hcp_pen += hp
                l1_suit_pen += sp
            if sym_pen == 0.0 and l1_hcp_pen == 0.0 and l1_suit_pen == 0.0:
                exact.append(world)
                if len(exact) >= desired:
                    return exact
            else:
                # Combined Bayesian soft energy + mild random tie-break/temperature to preserve
                # realistic world diversity across near-feasible deals instead of mode collapse.
                energy = (
                    (2.0 * sym_pen)
                    + (l1_hcp_w * l1_hcp_pen)
                    + (l1_suit_w * l1_suit_pen)
                )
                near_matches.append((energy, draw_idx, world))

        # Boltzmann-style soft ordering: add bounded Gumbel noise only when ranking near-matches
        # so exact/strong symbolic worlds still dominate without pinning 16/16 identical hands.
        temp = 0.6 if symbolic_items else 0.0
        fallback_worlds: list[pyspiel.State] = []
        needed = desired - len(exact)
        if temp > 0.0 and near_matches:
            def _soft_key(item: tuple[float, int, pyspiel.State]) -> float:
                u = max(1e-9, min(1.0 - 1e-9, self._rng.random()))
                gumbel = -math.log(-math.log(u))
                return item[0] - temp * gumbel

            scored_near = [(_soft_key(it), it[1], it[2]) for it in near_matches]
            scored_near.sort(key=lambda item: (item[0], item[1]))
            fallback_worlds = [world for _k, _idx, world in scored_near[:needed]]
        else:
            near_matches.sort(key=lambda item: (item[0], item[1]))
            fallback_worlds = [world for _p, _idx, world in near_matches[:needed]]

        # On rare tight play-phase deals (e.g. 7-card preempt + 6-card suit + partner singleton
        # switch where uniform rejection acceptance is < 0.2%), repair fallback worlds via fast
        # O(1)-delta legal unplayed-card swaps between hidden seats.
        if is_play and fallback_worlds:
            hidden_seats = [
                s for s in Seat if s != observer and s != visible_dummy
            ]
            sym_map = dict(symbolic_items)
            l1_map = dict(l1_items)
            fallback_worlds = [
                _repair_world_via_swaps(
                    w,
                    hidden_seats,
                    sym_map,
                    l1_map,
                    l1_hcp_w=l1_hcp_w,
                    l1_suit_w=l1_suit_w,
                    rng=self._rng,
                )
                for w in fallback_worlds
            ]

        exact.extend(fallback_worlds)
        while len(exact) < desired:
            exact.append(
                state.resample_from_infostate(int(observer), self._rng.random)
            )
        return exact

    def _rollout_value(
        self,
        world: pyspiel.State,
        observer: Seat,
        candidate_action: int,
        rollout_seed: int | None = None,
    ) -> float:
        sim = world.clone()
        sim.apply_action(candidate_action)
        obs_idx = int(observer)

        if candidate_action >= BIDDING_ACTION_BASE:
            while not sim.is_terminal() and sim.current_phase() == 1:
                sim.apply_action(PASS_ACTION)
            if sim.is_terminal():
                return float(sim.returns()[obs_idx])
            possible = sim.possible_contracts()
            contract_indices = [idx for idx, active in enumerate(possible) if active]
            if contract_indices:
                return float(sim.score_for_contracts(obs_idx, [contract_indices[0]])[0])
            return float(sim.score_for_contracts(obs_idx, [sim.contract_index()])[0])

        rollout_rng = (
            random.Random(rollout_seed) if rollout_seed is not None else self._rng
        )
        while not sim.is_terminal():
            legal = sim.legal_actions()
            sim.apply_action(rollout_rng.choice(legal))
        return float(sim.returns()[obs_idx])

    def score_candidates(
        self,
        state: pyspiel.State,
        observer: Seat,
        candidates: list[CandidateOption],
        strategy: StrategyState | None = None,
        *,
        system_id: str | None = None,
        opponent_system_id: str | None = None,
        target_worlds: int | None = None,
        scoring_mode: Literal["IMP", "MP"] = "IMP",
    ) -> list[CandidateOption]:
        observer = Seat(observer)
        if len(candidates) <= 1:
            return list(candidates)

        is_play_opening_lead = (
            state.current_phase() == 2
            and _visible_dummy_seat(state) is None
            and not any(c.action >= BIDDING_ACTION_BASE for c in candidates)
        )
        effective_worlds = target_worlds
        if effective_worlds is None and is_play_opening_lead and self.num_worlds >= 4:
            effective_worlds = min(self.num_worlds * 3, 48)
        elif (
            effective_worlds is None
            and state.current_phase() == 2
            and self.num_worlds >= 8
            and not any(c.action >= BIDDING_ACTION_BASE for c in candidates)
        ):
            play_count = sum(1 for e in state.full_history()[NUM_CARDS:] if e.action < BIDDING_ACTION_BASE)
            if play_count >= 28:
                # Tricks 8-13: <= 6 cards per hand -> C++ DDS solves in <0.2ms/world.
                effective_worlds = min(max(self.num_worlds * 3, 48), 48)
            elif play_count >= 16:
                # Tricks 5-7: <= 9 cards per hand -> C++ DDS solves in <1ms/world.
                effective_worlds = min(max(self.num_worlds * 2, 32), 40)
            elif play_count > 0:
                effective_worlds = min(max(self.num_worlds + 8, 24), 32)

        if (
            target_worlds is None
            and system_id is None
            and opponent_system_id is None
            and effective_worlds is None
        ):
            worlds = self.sample_consistent_worlds(state, observer, strategy)
        else:
            worlds = self.sample_consistent_worlds(
                state,
                observer,
                strategy,
                target_worlds=effective_worlds,
                system_id=system_id,
                opponent_system_id=opponent_system_id,
            )
        world_seeds = [self._rng.getrandbits(64) for _ in worlds]
        obs_idx = int(observer)

        if worlds and all(cand.action >= BIDDING_ACTION_BASE for cand in candidates):
            contract_by_action: dict[int, int] = {}
            terminal_by_action: dict[int, float] = {}
            probe_world = worlds[0]
            for cand in candidates:
                sim = probe_world.clone()
                sim.apply_action(cand.action)
                while not sim.is_terminal() and sim.current_phase() == 1:
                    sim.apply_action(PASS_ACTION)
                if sim.is_terminal():
                    terminal_by_action[cand.action] = float(sim.returns()[obs_idx])
                else:
                    possible = sim.possible_contracts()
                    active = [idx for idx, ok in enumerate(possible) if ok]
                    contract_by_action[cand.action] = (
                        active[0] if active else sim.contract_index()
                    )

            unique_contracts = sorted(set(contract_by_action.values()))
            per_world_scores: list[dict[int, float]] = (
                [
                    dict(
                        zip(
                            unique_contracts,
                            world.score_for_contracts(obs_idx, unique_contracts),
                            strict=True,
                        )
                    )
                    for world in worlds
                ]
                if unique_contracts
                else [{} for _ in worlds]
            )

            scored_auction: list[CandidateOption] = []
            for cand in candidates:
                if cand.action in terminal_by_action:
                    term_val = terminal_by_action[cand.action]
                    payoffs = [term_val for _ in worlds]
                else:
                    c_idx = contract_by_action[cand.action]
                    payoffs = [ float(ws[c_idx]) for ws in per_world_scores ]
                ev = float(np.mean(payoffs))
                make_prob = float(
                    np.mean(
                        [1.0 if p > 0.0 else (0.5 if p == 0.0 else 0.0) for p in payoffs]
                    )
                )
                scored_auction.append(
                    cand.model_copy(update={"baseline_ev": ev, "make_prob": make_prob})
                )
            return scored_auction

        # Play phase: solve every legal card in each resampled world with ONE exact
        # Bo Haglund C++ DDS SolveBoard call (`solutions=3`) instead of noisy random rollouts.
        solved_worlds: list[dict[int, float] | None] = [
            solve_play_world_scores(world, observer) for world in worlds
        ]
        payoffs_by_action: dict[int, list[float]] = {}
        for cand in candidates:
            payoffs: list[float] = []
            for world, seed, score_map in zip(worlds, world_seeds, solved_worlds, strict=True):
                if score_map is not None and cand.action in score_map:
                    payoffs.append(score_map[cand.action])
                else:
                    payoffs.append(
                        self._rollout_value(
                            world,
                            observer,
                            cand.action,
                            rollout_seed=seed,
                        )
                    )
            payoffs_by_action[cand.action] = payoffs

        mp_evs = (
            compute_mp_pairwise_evs(payoffs_by_action)
            if scoring_mode == "MP"
            else None
        )
        scored: list[CandidateOption] = []
        for cand in candidates:
            payoffs = payoffs_by_action[cand.action]
            ev = (
                mp_evs[cand.action]
                if mp_evs is not None
                else float(np.mean(payoffs))
            )
            make_prob = float(
                np.mean([1.0 if p > 0.0 else (0.5 if p == 0.0 else 0.0) for p in payoffs])
            )
            scored.append(
                cand.model_copy(update={"baseline_ev": ev, "make_prob": make_prob})
            )
        return scored

    def gate_viable_play_candidates(
        self,
        candidates: list[CandidateOption],
        *,
        scoring_mode: Literal["IMP", "MP"] = "IMP",
        max_make_prob_drop: float | None = None,
        max_ev_drop: float | None = None,
        play_ev_weight: float | None = None,
        play_ev_scale: float = 20.0,
    ) -> list[CandidateOption]:
        """Return play candidates surviving make_prob, EV blunder, and L2 reachability gates."""
        if len(candidates) <= 1:
            return list(candidates)
        probs = [
            c.make_prob
            for c in candidates
            if c.make_prob is not None and math.isfinite(c.make_prob)
        ]
        if probs:
            best_prob = max(probs)
            if max_make_prob_drop is not None:
                allowed_drop = max_make_prob_drop
            else:
                allowed_drop = (
                    self.mp_max_make_prob_drop
                    if scoring_mode == "MP"
                    else self.max_make_prob_drop
                )
            threshold = best_prob - allowed_drop
            viable = [
                c
                for c in candidates
                if c.make_prob is None
                or not math.isfinite(c.make_prob)
                or c.make_prob >= threshold - 1e-12
            ]
        else:
            viable = list(candidates)
        if len(viable) <= 1:
            return viable
        ev_drop = self.max_ev_drop if max_ev_drop is None else max_ev_drop
        if ev_drop is not None:
            finite_evs = [
                float(c.baseline_ev) for c in viable if math.isfinite(c.baseline_ev)
            ]
            if finite_evs:
                ev_cutoff = max(finite_evs) - ev_drop - 1e-9
                gated = [
                    c
                    for c in viable
                    if math.isfinite(c.baseline_ev)
                    and float(c.baseline_ev) >= ev_cutoff
                ]
                if gated:
                    viable = gated
        # Exact L2 mathematical reachability pruning: under linear blending
        # `w_ev * (ev - ev_min) / denom + (1 - w_ev) * llm_score`, no candidate
        # trailing `ev_max` by > ((1 - w_ev) / w_ev) * denom can ever win for any
        # Layer-2 score in [0.0, 1.0].
        if play_ev_weight is not None and 0.0 < play_ev_weight < 1.0 and len(viable) > 1:
            finite_evs = [
                float(c.baseline_ev) for c in viable if math.isfinite(c.baseline_ev)
            ]
            if len(finite_evs) == len(viable):
                ev_min = min(finite_evs)
                ev_max = max(finite_evs)
                denom = max(ev_max - ev_min, max(1.0, float(play_ev_scale)))
                max_l2_overturn = ((1.0 - play_ev_weight) / play_ev_weight) * denom
                reachable = [
                    c
                    for c in viable
                    if float(c.baseline_ev) >= ev_max - max_l2_overturn - 1e-9
                ]
                if reachable:
                    viable = reachable
        return viable

    def unique_viable_play_action(
        self,
        candidates: list[CandidateOption],
        *,
        scoring_mode: Literal["IMP", "MP"] = "IMP",
        max_make_prob_drop: float | None = None,
        max_ev_drop: float | None = None,
    ) -> int | None:
        """Return the sole legal action surviving both make_prob & EV blunder gates, or None."""
        gated = self.gate_viable_play_candidates(
            candidates,
            scoring_mode=scoring_mode,
            max_make_prob_drop=max_make_prob_drop,
            max_ev_drop=max_ev_drop,
        )
        return gated[0].action if len(gated) == 1 else None

    def select_guarded_action(
        self,
        candidates: list[CandidateOption],
        decision: TacticalDecision | None = None,
        *,
        phase: Literal["play", "auction"] = "play",
        scoring_mode: Literal["IMP", "MP"] = "IMP",
        preferred_action: int | None = None,
        auction_tie_margin: float = 0.15,
        play_preferred_ev_margin: float | None = None,
        play_preferred_mp_margin: float | None = None,
        play_ev_weight: float = 0.45,
        play_ev_scale: float = 1.0,
        partner_winning_trick_card: int | None = None,
        overtake_ev_threshold: float = 15.0,
        max_make_prob_drop_override: float | None = None,
        max_ev_drop_override: float | None = None,
    ) -> int:
        if not candidates:
            raise ValueError("No legal candidates available")
        if len(candidates) == 1:
            return candidates[0].action

        def _safe_ev(cand: CandidateOption) -> float:
            return float(cand.baseline_ev) if math.isfinite(cand.baseline_ev) else float("-inf")

        # Auction calls are partnership communication bids (including Pass, artificial
        # conventions like Stayman/transfers/Blackwood, and doubles) — NOT final contracts
        # scored via naive [call, Pass, Pass, Pass] double-dummy rollouts. Never prune
        # Pass or conventional calls via the card-play make_prob gate, and do not mix
        # undoubled slam/double EV distortions against Layer-2's bidding scores.
        if phase == "auction" and decision is not None and decision.option_scores:
            def _norm_score(cand: CandidateOption) -> float:
                raw = decision.option_scores.get(cand.label)
                if raw is None or not math.isfinite(raw):
                    return 0.0
                return min(1.0, max(0.0, float(raw)))

            if preferred_action is not None and auction_tie_margin >= 0.0:
                best_score = max(_norm_score(c) for c in candidates)
                pref = next((c for c in candidates if c.action == preferred_action), None)
                if (
                    pref is not None
                    and pref.label in decision.option_scores
                    and math.isfinite(decision.option_scores[pref.label])
                    and _norm_score(pref) >= best_score - auction_tie_margin - 1e-12
                ):
                    return pref.action

            return max(candidates, key=lambda c: (_norm_score(c), _safe_ev(c))).action

        probs = [
            c.make_prob
            for c in candidates
            if c.make_prob is not None and math.isfinite(c.make_prob)
        ]
        if probs:
            best_prob = max(probs)
            if max_make_prob_drop_override is not None:
                allowed_drop = max_make_prob_drop_override
            else:
                allowed_drop = (
                    self.mp_max_make_prob_drop
                    if scoring_mode == "MP"
                    else self.max_make_prob_drop
                )
            threshold = best_prob - allowed_drop
            viable = [
                c
                for c in candidates
                if c.make_prob is None
                or not math.isfinite(c.make_prob)
                or c.make_prob >= threshold - 1e-12
            ]
        else:
            viable = list(candidates)

        if decision is None or not decision.option_scores:
            return max(viable, key=_safe_ev).action

        # Exact-DDS EV blunder guard: even when make_prob ties (e.g., all options 0.0 down 1 vs down 3,
        # or all 1.0 making +1 vs +0), block card plays costing > max_ev_drop expected points.
        effective_ev_drop = (
            self.max_ev_drop if max_ev_drop_override is None else max_ev_drop_override
        )
        if effective_ev_drop is not None:
            finite_viable_evs = [
                float(c.baseline_ev) for c in viable if math.isfinite(c.baseline_ev)
            ]
            if finite_viable_evs:
                ev_cutoff = max(finite_viable_evs) - effective_ev_drop - 1e-9
                gated_viable = [
                    c
                    for c in viable
                    if math.isfinite(c.baseline_ev) and float(c.baseline_ev) >= ev_cutoff
                ]
                if gated_viable:
                    viable = gated_viable

        # Fourth-seat partner/dummy-winning guard: avoid burning a higher honor on top
        # of partner's already-winning trick unless DDS shows a genuine unblock/entry gain.
        if partner_winning_trick_card is not None and 0 <= partner_winning_trick_card < NUM_CARDS:
            win_suit = card_suit(partner_winning_trick_card)
            win_rank = card_rank(partner_winning_trick_card)
            under_cards = [
                c
                for c in viable
                if 0 <= c.action < NUM_CARDS
                and card_suit(c.action) == win_suit
                and card_rank(c.action) < win_rank
                and math.isfinite(c.baseline_ev)
            ]
            if under_cards:
                best_under_ev = max(float(c.baseline_ev) for c in under_cards)
                non_wasteful = [
                    c
                    for c in viable
                    if not (
                        0 <= c.action < NUM_CARDS
                        and card_suit(c.action) == win_suit
                        and card_rank(c.action) > win_rank
                        and math.isfinite(c.baseline_ev)
                        and float(c.baseline_ev) <= best_under_ev + overtake_ev_threshold + 1e-9
                    )
                ]
                if non_wasteful:
                    viable = non_wasteful

        # Opening-lead near-tie directive: when Layer-1 recommends a specific legal lead
        # inside the tight constrained DDS margin (EV and optional make_prob gate),
        # honor its single-dummy lead theory.
        if preferred_action is not None and play_preferred_ev_margin is not None:
            pref = next((c for c in viable if c.action == preferred_action), None)
            finite_v = [float(c.baseline_ev) for c in viable if math.isfinite(c.baseline_ev)]
            mp_ok = True
            if play_preferred_mp_margin is not None and pref is not None:
                finite_mp = [
                    float(c.make_prob)
                    for c in viable
                    if c.make_prob is not None and math.isfinite(c.make_prob)
                ]
                if finite_mp and pref.make_prob is not None and math.isfinite(pref.make_prob):
                    mp_ok = float(pref.make_prob) >= max(finite_mp) - play_preferred_mp_margin - 1e-12
            if (
                pref is not None
                and mp_ok
                and finite_v
                and math.isfinite(pref.baseline_ev)
                and float(pref.baseline_ev) >= max(finite_v) - play_preferred_ev_margin - 1e-9
            ):
                return pref.action

        finite_evs = [float(c.baseline_ev) for c in viable if math.isfinite(c.baseline_ev)]
        if finite_evs:
            ev_min = min(finite_evs)
            ev_max = max(finite_evs)
            denom = max(ev_max - ev_min, max(1.0, float(play_ev_scale)))
        else:
            ev_min = 0.0
            denom = max(1.0, float(play_ev_scale))

        w_ev = min(1.0, max(0.0, float(play_ev_weight)))
        w_llm = 1.0 - w_ev

        def _blended_score(cand: CandidateOption) -> float:
            norm_ev = (
                (float(cand.baseline_ev) - ev_min) / denom
                if math.isfinite(cand.baseline_ev)
                else 0.0
            )
            raw = decision.option_scores.get(cand.label, 0.5)
            llm_score = (
                min(1.0, max(0.0, float(raw))) if math.isfinite(raw) else 0.5
            )
            return w_ev * norm_ev + w_llm * llm_score

        return max(viable, key=_blended_score).action
