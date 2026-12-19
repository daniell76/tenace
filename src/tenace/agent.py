from __future__ import annotations

import re
from typing import Any, Literal

import pyspiel

from tenace.domain.types import (
    PASS_ACTION,
    CandidateOption,
    Seat,
    StrategyState,
    Suit,
    card_suit,
)
from tenace.layer1_strategist import (
    SAYC_CONVENTION_CARD,
    ConventionCard,
    StrategistEngine,
)
from tenace.layer2_evaluator import TacticalOptionEvaluator
from tenace.layer3_rules import (
    RuleDDSEvaluator,
    RuleFactTracker,
    collapse_equivalent_actions,
    filter_play_dominance_candidates,
    select_deterministic_play_tiebreak,
    trick_winner,
)
from tenace.models.clients import StructuredModelClient

__all__ = [
    "TenaceAgent",
    "extract_recommended_auction_action",
    "extract_recommended_play_action",
]

_CARD_TOKEN_RE = re.compile(r"\b([CDHS]):([2-9TJQKA])\b", flags=re.IGNORECASE)

_CONTRACT_BID_CMD_RE = re.compile(
    r"^(?:(?:bid|open|respond(?:\s+with)?|rebid|overcall|raise(?:\s+to)?|jump(?:\s+to)?|"
    r"cuebid|invite(?:\s+with)?|accept(?:\s+to)?|sign\s+off(?:\s+in)?|"
    r"complete(?:\s+the\s+transfer\s+to)?)\s+)?([1-7](?:NT|[CDHS]))\b",
    flags=re.IGNORECASE,
)
_LEADING_RDBL_RE = re.compile(r"^(?:bid\s+)?(?:XX|redouble|rdbl)\b", flags=re.IGNORECASE)
_LEADING_DBL_RE = re.compile(r"^(?:bid\s+)?(?:X|double|dbl)\b", flags=re.IGNORECASE)
_LEADING_PASS_RE = re.compile(r"^(?:bid\s+)?pass\b", flags=re.IGNORECASE)
_OR_ALT_BID_RE = re.compile(
    r"^\s*(?:or|/)\s*(?:consider\s+|bid\s+|raise\s+to\s+|jump\s+to\s+)?"
    r"(?:[1-7](?:NT|[CDHS])|pass|double|dbl|redouble|rdbl|xx|x)\b",
    flags=re.IGNORECASE,
)


def extract_recommended_auction_action(
    plan_summary: str,
    candidates: list[CandidateOption],
) -> int | None:
    """Parse an unambiguous leading auction call directive from a live L1 plan_summary."""
    text = plan_summary.strip()
    if not text or not candidates:
        return None
    by_label = {c.label.upper(): c.action for c in candidates}

    # Check leading clause only; reject explicit "X or Y" hedging right after the call.
    label_key: str | None = None
    match_end = 0
    m_bid = _CONTRACT_BID_CMD_RE.match(text)
    if m_bid is not None:
        label_key = m_bid.group(1).upper()
        match_end = m_bid.end()
    elif (m_rdbl := _LEADING_RDBL_RE.match(text)) is not None:
        label_key = "RDBL"
        match_end = m_rdbl.end()
    elif (m_dbl := _LEADING_DBL_RE.match(text)) is not None:
        label_key = "DBL"
        match_end = m_dbl.end()
    elif (m_pass := _LEADING_PASS_RE.match(text)) is not None:
        label_key = "PASS"
        match_end = m_pass.end()
    else:
        return None

    tail = text[match_end:]
    if _OR_ALT_BID_RE.match(tail) is not None:
        return None
    return by_label.get(label_key)


def extract_recommended_play_action(
    plan_summary: str,
    candidates: list[CandidateOption],
) -> int | None:
    """Parse a leading canonical card token (e.g. 'Lead D:K ...') from a live L1 play plan."""
    text = plan_summary.strip()
    if not text or not candidates:
        return None
    first_sentence = text.split(".", 1)[0]
    m = _CARD_TOKEN_RE.search(first_sentence)
    if m is None:
        return None
    from tenace.domain.types import action_label

    token = f"{m.group(1).upper()}:{m.group(2).upper()}"
    for cand in candidates:
        if cand.label.upper() == token:
            return cand.action
        for eq_act in cand.equivalent_actions:
            if action_label(eq_act).upper() == token:
                return cand.action
    return None


def _partner_winning_trick_card(facts: Any, acting_seat: Seat) -> int | None:
    """If in 4th seat of an active trick and partner/dummy is already winning it, return that card."""
    if facts.phase != "play" or facts.declarer is None or not facts.played_cards:
        return None
    played = facts.played_cards
    num_full = len(played) // 4
    in_trick = played[num_full * 4 :]
    if len(in_trick) != 3:
        return None
    leader = Seat((int(facts.declarer) + 1) % 4)
    for t_idx in range(num_full):
        chunk = played[t_idx * 4 : (t_idx + 1) * 4]
        plays = [(Seat((int(leader) + o) % 4), c) for o, c in enumerate(chunk)]
        leader = trick_winner(plays, facts.trump_denom)
    partial = [(Seat((int(leader) + o) % 4), c) for o, c in enumerate(in_trick)]
    winning_seat = trick_winner(partial, facts.trump_denom)
    if winning_seat.partnership != acting_seat.partnership:
        return None
    for s_p, c_p in partial:
        if s_p == winning_seat:
            return c_p
    return None


def _partner_early_suit_switch_trigger(facts: Any, acting_seat: Seat) -> str | None:
    """Detect when we are defending ON LEAD at Trick 3 or 4 immediately after partner
    won the previous trick and switched to a brand-new non-trump side suit (e.g. singleton ruff).
    """
    if (
        facts.phase != "play"
        or facts.declarer is None
        or facts.trump_denom is None
        or facts.trump_denom >= 4
        or acting_seat.partnership == facts.declarer.partnership
    ):
        return None
    played = facts.played_cards
    if len(played) not in (8, 12):
        return None
    num_full = len(played) // 4
    trump_suit = Suit(facts.trump_denom)
    leader = Seat((int(facts.declarer) + 1) % 4)
    trick_info: list[tuple[Seat, int, Seat]] = []
    for t_idx in range(num_full):
        chunk = played[t_idx * 4 : (t_idx + 1) * 4]
        plays = [(Seat((int(leader) + o) % 4), c) for o, c in enumerate(chunk)]
        winner = trick_winner(plays, facts.trump_denom)
        trick_info.append((leader, chunk[0], winner))
        leader = winner

    prev_ldr, prev_led, prev_win = trick_info[-2]
    curr_ldr, curr_led, curr_win = trick_info[-1]
    partner = acting_seat.partner
    prev_suit = card_suit(prev_led)
    curr_suit = card_suit(curr_led)
    if (
        prev_win == partner
        and curr_ldr == partner
        and curr_win == acting_seat
        and curr_suit != prev_suit
        and curr_suit != trump_suit
    ):
        from tenace.domain.types import FIRST_CONTRACT_BID_ACTION, action_label

        declarer_bid_suits = {
            Suit((call_action - FIRST_CONTRACT_BID_ACTION) % 5)
            for call_seat, call_action in facts.auction_calls
            if call_seat.partnership == facts.declarer.partnership
            and FIRST_CONTRACT_BID_ACTION <= call_action <= 89
            and (call_action - FIRST_CONTRACT_BID_ACTION) % 5 < 4
        }
        visible_pool = set(facts.own_cards) | set(facts.dummy_cards) | set(played)
        vis_in_suit = sum(1 for c in visible_pool if card_suit(c) == curr_suit)
        if curr_suit in declarer_bid_suits or vis_in_suit < 8:
            return None

        return (
            f"Partner {partner.name} switched to a new side suit "
            f"{curr_suit.name} ({action_label(curr_led)}) on Trick {num_full} "
            f"and {acting_seat.name} won the lead — evaluate for singleton ruff shift"
        )
    return None


def _partner_high_signal_trigger(facts: Any, acting_seat: Seat) -> str | None:
    """Detect when partner plays a high encouraging honor/spot (9/T/J/Q) on our won trick."""
    if (
        facts.phase != "play"
        or facts.declarer is None
        or acting_seat.partnership == facts.declarer.partnership
    ):
        return None
    played = facts.played_cards
    if len(played) < 4 or len(played) > 36 or len(played) % 4 != 0:
        return None

    from tenace.domain.types import action_label, card_rank

    num_full = len(played) // 4
    leader = Seat((int(facts.declarer) + 1) % 4)
    last_plays: list[tuple[Seat, int]] = []
    last_leader = leader
    last_winner = leader
    for t_idx in range(num_full):
        chunk = played[t_idx * 4 : (t_idx + 1) * 4]
        plays = [(Seat((int(leader) + o) % 4), c) for o, c in enumerate(chunk)]
        winner = trick_winner(plays, facts.trump_denom)
        last_plays, last_leader, last_winner = plays, leader, winner
        leader = winner

    if last_leader != acting_seat or last_winner != acting_seat:
        return None
    led_suit = card_suit(last_plays[0][1])
    if not any(card_suit(c) == led_suit for c in facts.own_cards):
        return None
    partner = acting_seat.partner
    for seat_p, card_p in last_plays:
        if (
            seat_p == partner
            and card_suit(card_p) == led_suit
            and 7 <= card_rank(card_p) <= 10
        ):
            return (
                f"Partner {partner.name} played high encouraging {action_label(card_p)} "
                f"on your {led_suit.name} winner at Trick {num_full} — "
                f"re-evaluate continuing {led_suit.name}"
            )
    return None


class TenaceAgent:
    """3-Layer Neuro-Symbolic Contract Bridge Agent for a single seat."""

    def __init__(
        self,
        seat: Seat,
        strategist_client: StructuredModelClient,
        evaluator_client: StructuredModelClient,
        dds_evaluator: RuleDDSEvaluator | None = None,
        convention_card: ConventionCard = SAYC_CONVENTION_CARD,
        opponent_convention_card: ConventionCard | None = None,
        max_play_replans: int = 3,
        scoring_mode: Literal["IMP", "MP"] = "IMP",
        fast_auction: bool = False,
        play_strategist_client: StructuredModelClient | None = None,
    ) -> None:
        self.seat = Seat(seat)
        self.scoring_mode: Literal["IMP", "MP"] = scoring_mode
        self.fast_auction: bool = bool(fast_auction)
        self.tracker = RuleFactTracker()
        self.opponent_convention_card = opponent_convention_card
        self.strategist = StrategistEngine(
            client=strategist_client,
            convention_card=convention_card,
            opponent_convention_card=opponent_convention_card,
            fast_auction=self.fast_auction,
        )
        self.play_strategist = (
            StrategistEngine(
                client=play_strategist_client,
                convention_card=convention_card,
                opponent_convention_card=opponent_convention_card,
                fast_auction=self.fast_auction,
            )
            if play_strategist_client is not None
            else self.strategist
        )
        self.evaluator = TacticalOptionEvaluator(
            client=evaluator_client,
            convention_card=convention_card,
            opponent_convention_card=opponent_convention_card,
        )
        self.dds_evaluator = (
            dds_evaluator if dds_evaluator is not None else RuleDDSEvaluator()
        )
        if isinstance(max_play_replans, bool) or max_play_replans < 1:
            raise ValueError(f"max_play_replans must be >= 1, got {max_play_replans!r}")
        self.max_play_replans = int(max_play_replans)

        self.strategy: StrategyState | None = None
        self.strategy_history: list[StrategyState] = []
        self._prev_voids: dict[Seat, set[Suit]] | None = None
        self._dummy_seen: bool = False
        self._play_strategist_calls: int = 0

        self.forced_moves: int = 0
        self.strategist_calls: int = 0
        self.evaluator_calls: int = 0

    def reset_for_board(self) -> None:
        """Clear board-scoped state while preserving cumulative telemetry counters."""
        self.strategy = None
        self.strategy_history = []
        self._prev_voids = None
        self._dummy_seen = False
        self._play_strategist_calls = 0

    def reset_stats(self) -> None:
        """Reset cumulative telemetry counters (`forced_moves`, `strategist_calls`, `evaluator_calls`)."""
        self.forced_moves = 0
        self.strategist_calls = 0
        self.evaluator_calls = 0

    def step(self, state: pyspiel.State) -> int:
        if state.is_terminal():
            raise ValueError("Cannot step on a terminal bridge state")
        if state.is_chance_node() or state.current_phase() == 0:
            raise ValueError("Cannot step during incomplete deal phase (chance node)")

        current_player = state.current_player()
        if current_player != int(self.seat):
            raise ValueError(
                f"Agent seat {self.seat.name} ({int(self.seat)}) called on "
                f"seat {current_player}'s turn"
            )

        facts = self.tracker.extract_facts(
            state,
            self.seat,
            prev_voids=self._prev_voids,
            scoring_mode=self.scoring_mode,
        )

        # Keep explicit high/low defensive spot-signal splits on Tricks 1-2 only
        # (attitude/count on opening lead & Trick 2) so Tricks 3+ collapse equivalent
        # spots cleanly and avoid redundant Layer-2 LLM latency on routine follows.
        is_defending_signal_spot = (
            facts.phase == "play"
            and facts.declarer is not None
            and self.seat.partnership != facts.declarer.partnership
            and len(facts.played_cards) < 8
            and (len(facts.played_cards) == 0 or (len(facts.played_cards) % 4) != 0)
        )
        is_opening_lead_spot = (
            facts.phase == "play"
            and facts.declarer is not None
            and self.seat.partnership != facts.declarer.partnership
            and len(facts.played_cards) == 0
        )
        is_defending_follow_spot = (
            facts.phase == "play"
            and facts.declarer is not None
            and self.seat.partnership != facts.declarer.partnership
            and (len(facts.played_cards) % 4) != 0
        )
        candidates = collapse_equivalent_actions(
            state.legal_actions(),
            played_cards=set(facts.played_cards),
            preserve_signals=is_defending_signal_spot,
            preserve_ak_lead=is_opening_lead_spot,
            third_hand_lowest_honor=is_defending_follow_spot,
        )
        if not candidates:
            raise ValueError("No legal actions available on non-terminal state")

        # 0-API Fast Path: single collapsed candidate (e.g. forced singleton or equivalent cards).
        # Defer updating _prev_voids and _dummy_seen so surprise show-outs and newly revealed
        # dummy cards are still surfaced to Strategist on the next genuine decision turn!
        if len(candidates) == 1:
            self.forced_moves += 1
            return candidates[0].action

        # Opt-in Fast Auction 0-LLM Pass for flat busted hands (<=5 HCP, no 5-card suit)
        # whenever partner has not yet made any non-Pass call. Preserves responses to
        # partner's 2C forcing, major openings, 1NT transfers, and takeout doubles.
        if (
            self.fast_auction
            and facts.phase == "auction"
            and facts.own_hcp <= 5
            and any(c.action == PASS_ACTION for c in candidates)
            and not any(
                s == self.seat.partner and call != PASS_ACTION
                for s, call in facts.auction_calls
            )
        ):
            suit_counts_fast: dict[Suit, int] = {st: 0 for st in Suit}
            for card in facts.own_cards:
                suit_counts_fast[card_suit(card)] += 1
            if max(suit_counts_fast.values(), default=0) <= 4:
                self.forced_moves += 1
                return PASS_ACTION

        self._prev_voids = {s: set(voids) for s, voids in facts.known_voids.items()}

        # Layer 1 Event-Driven Strategist Check (filter out non-surprising own/dummy voids
        # and late endgame suit runouts so Layer 1 only replans when information changes).
        visible_seats = {self.seat.name}
        if facts.dummy_seat is not None:
            visible_seats.add(facts.dummy_seat.name)
        meaningful_surprises = (
            [
                ev
                for ev in facts.surprise_events
                if ev.split(" ", 1)[0] not in visible_seats
            ]
            if len(facts.played_cards) < 28
            else []
        )
        needs_auction_replan = False
        if (
            facts.phase == "auction"
            and self.strategy is not None
            and self.strategy.phase == "auction"
            and facts.auction_calls
        ):
            own_indices = [
                i for i, (s, _call) in enumerate(facts.auction_calls) if s == self.seat
            ]
            if own_indices:
                new_calls = facts.auction_calls[own_indices[-1] + 1 :]
                if any(call != PASS_ACTION for _s, call in new_calls):
                    # Skip redundant Strategist replans for flat busted hands (<=5 HCP, no 5-card suit)
                    # when partner has not made any new non-Pass bid since our previous turn.
                    suit_counts: dict[Suit, int] = {st: 0 for st in Suit}
                    for card in facts.own_cards:
                        suit_counts[card_suit(card)] += 1
                    max_suit_len = max(suit_counts.values(), default=0)
                    partner_new_bid = any(
                        s == self.seat.partner and call != PASS_ACTION
                        for s, call in new_calls
                    )
                    is_flat_bust = facts.own_hcp <= 5 and max_suit_len <= 4
                    needs_auction_replan = partner_new_bid or not is_flat_bust

        needs_mandatory_plan = (
            self.strategy is None
            or self.strategy.phase != facts.phase
            or needs_auction_replan
            or (
                facts.phase == "play"
                and facts.dummy_seat is not None
                and not self._dummy_seen
            )
        )
        partner_switch_trigger = _partner_early_suit_switch_trigger(facts, self.seat)
        partner_signal_trigger = _partner_high_signal_trigger(facts, self.seat)
        strategy_updated_this_turn = False
        has_budget = facts.phase != "play" or self._play_strategist_calls < self.max_play_replans
        if needs_mandatory_plan or (
            (meaningful_surprises or partner_switch_trigger or partner_signal_trigger)
            and has_budget
        ):
            trigger_reasons: list[str] = []
            if self.strategy is None:
                trigger_reasons.append("Initial board planning")
            elif self.strategy.phase != facts.phase:
                trigger_reasons.append(
                    f"Phase transition from {self.strategy.phase} to {facts.phase}"
                )
            elif needs_auction_replan:
                trigger_reasons.append("New non-Pass auction call since previous turn")
            if (
                facts.phase == "play"
                and facts.dummy_seat is not None
                and not self._dummy_seen
            ):
                trigger_reasons.append("Dummy revealed after opening lead")
            if partner_switch_trigger:
                trigger_reasons.append(partner_switch_trigger)
            if partner_signal_trigger:
                trigger_reasons.append(partner_signal_trigger)
            if meaningful_surprises:
                trigger_reasons.append("; ".join(meaningful_surprises))
            elif facts.surprise_events:
                trigger_reasons.append("; ".join(facts.surprise_events))

            active_strategist = (
                self.play_strategist if facts.phase == "play" else self.strategist
            )
            self.strategy = active_strategist.update_strategy(
                facts,
                self.strategy,
                trigger_reason="; ".join(trigger_reasons),
            )
            self.strategy_history.append(self.strategy)
            self.strategist_calls += 1
            strategy_updated_this_turn = True
            if facts.phase == "play":
                self._play_strategist_calls += 1
            if facts.dummy_seat is not None:
                self._dummy_seen = True

        assert self.strategy is not None

        # Opt-in Fast Auction: when L1 freshly planned an unambiguous legal call (or retained
        # a flat-bust Pass with no new partner bid), skip the redundant 3-5s L2 full-auction
        # re-scoring pass. Hedged L1 directives automatically fall through to L2.
        if self.fast_auction and facts.phase == "auction":
            direct_bid = extract_recommended_auction_action(
                self.strategy.plan_summary, candidates
            )
            if direct_bid is not None and (
                strategy_updated_this_turn
                or (not needs_auction_replan and direct_bid == PASS_ACTION)
            ):
                return direct_bid

        # Layer 3 Constrained DDS Scoring (per-partnership system disclosure!)
        card_system_id = self.strategist.convention_card.id
        opp_system_id = (
            self.opponent_convention_card.id
            if self.opponent_convention_card is not None
            else None
        )
        scored_candidates = self.dds_evaluator.score_candidates(
            state,
            self.seat,
            candidates,
            strategy=self.strategy,
            system_id=card_system_id,
            opponent_system_id=opp_system_id,
            scoring_mode=self.scoring_mode,
        )

        # Post-dummy play dominance filtering & 0-LLM DDS fast path:
        # Once dummy is revealed, prune strictly dominated plays (crashing honors into
        # visible dummy behind us; pitching established master winners on an EV tie),
        # and from Trick 2 onwards (`len(played_cards) >= 4`) resolve unique DDS plays,
        # single-suit ties, and non-master spot discards deterministically in 0 ms!
        in_trick = (
            facts.played_cards[(len(facts.played_cards) // 4) * 4 :]
            if facts.phase == "play" and facts.played_cards
            else []
        )
        led_suit = card_suit(in_trick[0]) if in_trick else None
        is_defending_play = (
            facts.phase == "play"
            and facts.declarer is not None
            and self.seat.partnership != facts.declarer.partnership
        )
        dummy_cards_behind: list[int] | None = None
        if (
            is_defending_play
            and in_trick
            and len(in_trick) < 3
            and facts.dummy_seat is not None
            and facts.dummy_cards
        ):
            if any(
                Seat((int(self.seat) + offset) % 4) == facts.dummy_seat
                for offset in range(1, 4 - len(in_trick))
            ):
                dummy_cards_behind = list(facts.dummy_cards)

        post_dummy_ev_drop: float | None = None
        if self.dds_evaluator.max_ev_drop is not None:
            cap_ev = 25.0 if self.scoring_mode == "IMP" else 35.0
            post_dummy_ev_drop = min(float(self.dds_evaluator.max_ev_drop), cap_ev)
        post_dummy_mp_drop: float | None = None
        if self.scoring_mode == "IMP" and self.dds_evaluator.max_make_prob_drop < 1.0:
            post_dummy_mp_drop = min(float(self.dds_evaluator.max_make_prob_drop), 0.12)

        if facts.phase == "play" and self._dummy_seen and len(facts.played_cards) >= 1:
            scored_candidates = filter_play_dominance_candidates(
                scored_candidates,
                led_suit=led_suit,
                dummy_cards_behind=dummy_cards_behind,
                played_cards=set(facts.played_cards),
                own_cards=list(facts.own_cards),
                trump_denom=facts.trump_denom,
            )

        if (
            facts.phase == "play"
            and len(facts.played_cards) >= 4
            and self._dummy_seen
            and not strategy_updated_this_turn
        ):
            viable_fast = self.dds_evaluator.gate_viable_play_candidates(
                scored_candidates,
                scoring_mode=self.scoring_mode,
                max_make_prob_drop=post_dummy_mp_drop,
                max_ev_drop=post_dummy_ev_drop,
                play_ev_weight=0.92,
                play_ev_scale=20.0,
            )
            fast_pick = select_deterministic_play_tiebreak(
                viable_fast,
                led_suit=led_suit,
                played_cards=set(facts.played_cards),
                own_cards=list(facts.own_cards),
                dummy_cards=list(facts.dummy_cards),
                trump_denom=facts.trump_denom,
            )
            if fast_pick is not None:
                self.forced_moves += 1
                return fast_pick

        # Layer 2 Tactical Evaluation
        decision = self.evaluator.evaluate(
            facts,
            self.strategy,
            scored_candidates,
        )
        self.evaluator_calls += 1

        # Closed-Loop Assumption Violation Interrupt (bounded to at most 1 replan per step,
        # and capped during play phase by max_play_replans to avoid endgame thrashing)
        can_interrupt = (
            facts.phase != "play" or self._play_strategist_calls < self.max_play_replans
        )
        if decision.assumption_violated and can_interrupt:
            reason = (
                decision.violation_reason.strip()
                if decision.violation_reason.strip()
                else "Layer-2 flagged assumption violation"
            )
            active_strategist = (
                self.play_strategist if facts.phase == "play" else self.strategist
            )
            self.strategy = active_strategist.update_strategy(
                facts,
                self.strategy,
                trigger_reason=reason,
            )
            self.strategy_history.append(self.strategy)
            self.strategist_calls += 1
            strategy_updated_this_turn = True
            if facts.phase == "play":
                self._play_strategist_calls += 1
            if facts.dummy_seat is not None:
                self._dummy_seen = True

            scored_candidates = self.dds_evaluator.score_candidates(
                state,
                self.seat,
                candidates,
                strategy=self.strategy,
                system_id=card_system_id,
                opponent_system_id=opp_system_id,
                scoring_mode=self.scoring_mode,
            )
            if facts.phase == "play" and self._dummy_seen and len(facts.played_cards) >= 1:
                scored_candidates = filter_play_dominance_candidates(
                    scored_candidates,
                    led_suit=led_suit,
                    dummy_cards_behind=dummy_cards_behind,
                    played_cards=set(facts.played_cards),
                    own_cards=list(facts.own_cards),
                    trump_denom=facts.trump_denom,
                )
            decision = self.evaluator.evaluate(
                facts,
                self.strategy,
                scored_candidates,
            )
            self.evaluator_calls += 1

        # Layer 3 Guarded Selection:
        # - Auction: trust Layer-2 partnership scores without pass-out DDS bias, breaking
        #   near-ties with an unambiguous freshly planned Layer-1 call directive.
        # - Opening lead (Trick 1, 39 unseen cards): break tight DDS ties with L1 directive.
        # - Post-dummy play (26 unseen cards): let constrained C++ DDS EV lead cleanly,
        #   preventing noisy LLM scores from overturning real minimax trick edges, and
        #   never wastefully overtake dummy/partner's already-winning card in 4th seat.
        if facts.phase == "auction":
            preferred_action = (
                extract_recommended_auction_action(self.strategy.plan_summary, scored_candidates)
                if strategy_updated_this_turn
                else None
            )
            return self.dds_evaluator.select_guarded_action(
                scored_candidates,
                decision,
                phase="auction",
                preferred_action=preferred_action,
            )

        is_opening_lead = len(facts.played_cards) == 0
        if is_opening_lead:
            lead_pref = (
                extract_recommended_play_action(self.strategy.plan_summary, scored_candidates)
                if strategy_updated_this_turn
                else None
            )
            return self.dds_evaluator.select_guarded_action(
                scored_candidates,
                decision,
                phase="play",
                scoring_mode=self.scoring_mode,
                preferred_action=lead_pref,
                play_preferred_ev_margin=20.0,
                play_preferred_mp_margin=0.05,
                play_ev_weight=0.78,
                play_ev_scale=30.0,
            )

        partner_win_card = _partner_winning_trick_card(facts, self.seat)
        return self.dds_evaluator.select_guarded_action(
            scored_candidates,
            decision,
            phase="play",
            scoring_mode=self.scoring_mode,
            play_ev_weight=0.92,
            play_ev_scale=20.0,
            partner_winning_trick_card=partner_win_card,
            max_make_prob_drop_override=post_dummy_mp_drop,
            max_ev_drop_override=post_dummy_ev_drop,
        )
