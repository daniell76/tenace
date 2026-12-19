from __future__ import annotations

from typing import Any, TypeVar

import pyspiel
from fastapi.testclient import TestClient
from pydantic import BaseModel

from tenace.agent import TenaceAgent
from tenace.domain.types import (
    CandidateOption,
    Seat,
    SeatConstraint,
    StrategyState,
    Suit,
    TacticalDecision,
    action_label,
    card_id,
    card_suit,
    hand_hcp,
)
from tenace.harness.duplicate import DuplicateMatchRunner
from tenace.layer3_rules.dds_evaluator import (
    RuleDDSEvaluator,
    filter_play_dominance_candidates,
    infer_symbolic_auction_constraints,
    select_deterministic_play_tiebreak,
)
from tenace.server import ModelProfile, create_app
from tenace.skills import load_bidding_skill

T = TypeVar("T", bound=BaseModel)
LABEL_TO_ID = {action_label(a).upper(): a for a in range(90)}


class _RecordingClient:
    def __init__(self, responses: list[BaseModel]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "schema": schema,
            }
        )
        resp = self._responses.pop(0)
        assert isinstance(resp, schema)
        return resp


def _state_after_calls(seed: int, board: int, calls: list[str]) -> pyspiel.State:
    st = DuplicateMatchRunner(
        tournament_seed=seed, use_double_dummy_result=False
    )._new_dealt_board_state(board)
    for tok in calls:
        st.apply_action(LABEL_TO_ID[tok.upper()])
    return st


def test_infer_symbolic_unusual_2nt_and_advancer_preference() -> None:
    # brill_20261210 Daily IMP B5: 1C(N) - P(E) - 1H(S) - 2NT(W, Unusual D+S!) - P(N) - 3S(E, pref) - 3NT(S)
    st = _state_after_calls(
        3000,
        1,
        ["1C", "Pass", "1H", "2NT", "Pass", "3S", "3NT", "Pass", "Pass", "Pass"],
    )
    cons = infer_symbolic_auction_constraints(
        st, Seat.SOUTH, system_id="21gf_gib", opponent_system_id="21gf_gib"
    )
    # West bid Unusual 2NT over 1C + 1H -> two lowest unbid suits are DIAMONDS & SPADES (5+5+)!
    assert Seat.WEST in cons
    assert cons[Seat.WEST].min_suit_lengths.get(Suit.DIAMONDS, 0) >= 5
    assert cons[Seat.WEST].min_suit_lengths.get(Suit.SPADES, 0) >= 5
    # East's 3S is a forced preference over partner's 2-suiter, NOT a 4+ card suit!
    assert cons.get(Seat.EAST, SeatConstraint(seat=Seat.EAST)).min_suit_lengths.get(Suit.SPADES, 0) < 4

    # Direct Unusual 2NT over 1S -> both minors (C>=5, D>=5)
    st_1s = _state_after_calls(
        3000, 1, ["1S", "2NT", "Pass", "3D", "Pass", "Pass", "Pass"]
    )
    cons_1s = infer_symbolic_auction_constraints(
        st_1s, Seat.NORTH, system_id="21gf_gib", opponent_system_id="21gf_gib"
    )
    assert cons_1s[Seat.EAST].min_suit_lengths.get(Suit.CLUBS, 0) >= 5
    assert cons_1s[Seat.EAST].min_suit_lengths.get(Suit.DIAMONDS, 0) >= 5
    assert cons_1s.get(Seat.WEST, SeatConstraint(seat=Seat.WEST)).min_suit_lengths.get(Suit.DIAMONDS, 0) < 4


def test_infer_symbolic_michaels_and_responder_2nt() -> None:
    # Michaels cuebid: 1C(N) - 2C(E) -> both majors (H>=5, S>=5), advancer 2S is preference
    st_mic = _state_after_calls(
        3000, 1, ["1C", "2C", "Pass", "2S", "Pass", "Pass", "Pass"]
    )
    cons_mic = infer_symbolic_auction_constraints(
        st_mic, Seat.NORTH, system_id="21gf_gib", opponent_system_id="21gf_gib"
    )
    assert cons_mic[Seat.EAST].min_suit_lengths.get(Suit.HEARTS, 0) >= 5
    assert cons_mic[Seat.EAST].min_suit_lengths.get(Suit.SPADES, 0) >= 5
    assert cons_mic.get(Seat.WEST, SeatConstraint(seat=Seat.WEST)).min_suit_lengths.get(Suit.SPADES, 0) < 4

    # Responder 1C - P - 2NT(10-12) - P - 3NT (brill_20261209 Defend-only B1!)
    st_2nt = _state_after_calls(
        3000, 1, ["1C", "Pass", "2NT", "Pass", "3NT", "Pass", "Pass", "Pass"]
    )
    cons_2nt = infer_symbolic_auction_constraints(
        st_2nt, Seat.EAST, system_id="21gf_gib", opponent_system_id="21gf_gib"
    )
    assert cons_2nt[Seat.SOUTH].min_hcp >= 10
    assert cons_2nt[Seat.SOUTH].max_hcp <= 12

    # Responder Jacoby 1S - P - 2NT(GF 4+ S) - P - 4S
    st_jac = _state_after_calls(
        3000, 1, ["1S", "Pass", "2NT", "Pass", "4S", "Pass", "Pass", "Pass"]
    )
    cons_jac = infer_symbolic_auction_constraints(
        st_jac, Seat.EAST, system_id="21gf_gib", opponent_system_id="21gf_gib"
    )
    assert cons_jac[Seat.SOUTH].min_hcp >= 12
    assert cons_jac[Seat.SOUTH].min_suit_lengths.get(Suit.SPADES, 0) >= 4


def test_brill_20261210_imp_b5_plays_club_not_diamond_with_unusual_2nt() -> None:
    # brill_20261210 Daily IMP B5: 1C(N)-P-1H(S)-2NT(W, D+S)-P-3S(E)-3NT(S)
    # T1: W leads S:Q, N:S:2, E:S:7, S:S:A -> S on lead at T2!
    # With West known 5+D / 5+S, South MUST attack clubs (C:5/C:9/C:A/C:J) instead of burning D:A!
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=16,
        default_system="21gf_gib",
        seat_api_only=True,
    )
    client = TestClient(app)
    resp = client.get(
        "/seat/play",
        params={
            "hand": "A9.9762.KQ7.AJ95",
            "dummy": "K2.K54.A94.K8762",
            "seat": "S",
            "dealer": "N",
            "vul": "NS",
            "ctx": "1C-p-1H-2N-p-3S-3N-p-p-p",
            "played": "SQS2S7SA",
            "ourSystem": "21GF-GIB",
            "theirSystem": "21GF-GIB",
            "scoring": "IMP",
        },
    )
    assert resp.status_code == 200
    card = resp.json()["card"]
    assert card.startswith("C"), f"Expected club attack at T2 knowing West is 5-5 D+S, got {card}"


def test_adaptive_mid_and_late_play_worlds_and_endgame_l1_decay() -> None:
    # Advance a deal past Trick 7 (28 played cards) and check:
    # 1) score_candidates scales worlds upward (>=40 worlds at play_count >= 28 when num_worlds=12)
    # 2) sample_consistent_worlds drops stale Trick-1 L1 seat_constraints at play_count >= 28
    st = _state_after_calls(3000, 2, ["1NT", "Pass", "3NT", "Pass", "Pass", "Pass"])
    for _ in range(28):
        st.apply_action(st.legal_actions()[0])
    observer = Seat(st.current_player())

    seen_targets: list[int | None] = []
    ev = RuleDDSEvaluator(num_worlds=12, rng_seed=7)
    orig_sample = ev.sample_consistent_worlds

    def _spy_sample(*args: Any, **kwargs: Any) -> list[pyspiel.State]:
        seen_targets.append(kwargs.get("target_worlds"))
        return orig_sample(*args, **kwargs)

    ev.sample_consistent_worlds = _spy_sample  # type: ignore[method-assign]
    cands = [
        CandidateOption(action=a, label=action_label(a)) for a in st.legal_actions()
    ]
    if len(cands) >= 2:
        ev.score_candidates(st, observer, cands, system_id="21gf_gib")
        assert seen_targets and seen_targets[0] is not None and seen_targets[0] >= 40

    # Endgame L1 decay: an impossible Trick-1 L1 HCP guess (min_hcp=30) must NOT bias
    # Trick-8+ worlds when symbolic constraints exist (zero penalty impact from stale L1).
    ev_plain = RuleDDSEvaluator(num_worlds=8, rng_seed=99)
    ev_stale = RuleDDSEvaluator(num_worlds=8, rng_seed=99)
    other_seats = [s for s in Seat if s != observer and s != Seat.SOUTH]
    bogus_strat = StrategyState(
        phase="play",
        plan_summary="Stale Trick-1 guess",
        seat_constraints={
            other_seats[0]: SeatConstraint(
                seat=other_seats[0], min_hcp=30, max_hcp=37, min_suit_lengths={Suit.CLUBS: 8}
            )
        },
    )
    w_plain = ev_plain.sample_consistent_worlds(st, observer, strategy=None, system_id="21gf_gib")
    w_stale = ev_stale.sample_consistent_worlds(st, observer, strategy=bogus_strat, system_id="21gf_gib")
    hcp_plain = [
        hand_hcp([w.full_history()[4 * r + int(other_seats[0])].action for r in range(13)])
        for w in w_plain
    ]
    hcp_stale = [
        hand_hcp([w.full_history()[4 * r + int(other_seats[0])].action for r in range(13)])
        for w in w_stale
    ]
    assert hcp_plain == hcp_stale


def test_master_winner_discard_protection_brill_20261214_defend_b5() -> None:
    # brill_20261214 Defend-only B5 T5:
    # South holds two ESTABLISHED MASTER CLUBS (C:5, C:3; all higher clubs played) + D:8, D:7, D:4!
    # All 5 tie in double-dummy EV (-280.0), so Tenace MUST discard a diamond, NEVER C:5 or C:3!
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=12,
        default_system="21gf_gib",
        seat_api_only=True,
    )
    client = TestClient(app)
    resp = client.get(
        "/seat/play",
        params={
            "hand": "T842.7.874.AK853",
            "dummy": "J76.K63.KJ963.Q4",
            "seat": "S",
            "dealer": "N",
            "vul": "None",
            "ctx": "p-1N-p-3N-p-p-p",
            "played": "CKC4C9C7CACQCJC6C8S6C2CTHQH7H3H4H5",
            "ourSystem": "21GF-GIB",
            "theirSystem": "21GF-GIB",
            "scoring": "IMP",
            "details": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["card"].startswith("D"), f"Must keep master clubs C5/C3 and pitch a diamond, got {body['card']}"


def test_over_dummy_honor_conservation_brill_20261212_imp_b3() -> None:
    # brill_20261212 Daily IMP B3 T5:
    # Dummy WEST (4th seat yet to play!) holds C:A, C:K, C:8 visibly on the table.
    # South (3rd seat) holds C:T, C:7, C:3 after N led C:9 and E discarded S:2.
    # Even if C:T is within tolerance and L2 loves C:T (1.0), filter MUST prune C:T!
    c3 = CandidateOption(action=card_id(Suit.CLUBS, 1), label="C:3", baseline_ev=-225.0, make_prob=0.50)
    c7 = CandidateOption(action=card_id(Suit.CLUBS, 5), label="C:7", baseline_ev=-225.0, make_prob=0.50)
    ct = CandidateOption(action=card_id(Suit.CLUBS, 8), label="C:T", baseline_ev=-240.0, make_prob=0.50)
    dummy_cards = [
        card_id(Suit.CLUBS, 12),  # C:A
        card_id(Suit.CLUBS, 11),  # C:K
        card_id(Suit.CLUBS, 6),   # C:8
    ]
    filtered = filter_play_dominance_candidates(
        [c3, c7, ct],
        led_suit=Suit.CLUBS,
        dummy_cards_behind=dummy_cards,
        played_cards=set(),
        own_cards=[c3.action, c7.action, ct.action],
    )
    labels = {c.label for c in filtered}
    assert "C:T" not in labels
    assert labels == {"C:3", "C:7"}

    # Single-suit tied low spots resolve deterministically without calling L2!
    tiebreak = select_deterministic_play_tiebreak(
        filtered,
        led_suit=Suit.CLUBS,
        played_cards=set(),
        own_cards=[c3.action, c7.action, ct.action],
        dummy_cards=dummy_cards,
    )
    assert tiebreak == c3.action


def test_post_dummy_dds_authority_blocks_l2_override_brill_20261214_b5_t6() -> None:
    # brill_20261214 IMP-Strongest B5 T6: C:T (-220.0) beats D:8 (-224.2) by 4.2 pts.
    # With tightened post-dummy DDS authority (play_ev_weight=0.92, play_ev_scale=20.0),
    # a noisy L2 score favoring D:8 MUST NOT override C:T!
    ev = RuleDDSEvaluator(max_make_prob_drop=0.12, max_ev_drop=25.0)
    ct = CandidateOption(action=card_id(Suit.CLUBS, 8), label="C:T", baseline_ev=-220.0, make_prob=0.417)
    d8 = CandidateOption(action=card_id(Suit.DIAMONDS, 6), label="D:8", baseline_ev=-224.2, make_prob=0.417)
    decision = TacticalDecision(option_scores={"C:T": 0.30, "D:8": 0.90})
    chosen = ev.select_guarded_action(
        [ct, d8],
        decision,
        phase="play",
        scoring_mode="IMP",
        play_ev_weight=0.92,
        play_ev_scale=20.0,
    )
    assert chosen == ct.action


def test_defend_tricks_3_plus_skip_redundant_l2_on_spot_discards_and_follows() -> None:
    # After Trick 2 (len(played_cards) >= 8), when defending and all DDS-viable discards are
    # tied non-master spot cards, TenaceAgent MUST resolve deterministically with 0 L2 calls!
    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=12,
        default_system="21gf_gib",
        seat_api_only=True,
        max_play_replans=1,
    )
    client = TestClient(app)
    # Prime Trick 1 (L1 runs once, cached)
    p1 = client.get(
        "/seat/play",
        params={
            "hand": "T842.7.874.AK853",
            "dummy": "J76.K63.KJ963.Q4",
            "seat": "S",
            "dealer": "N",
            "vul": "None",
            "ctx": "p-1N-p-3N-p-p-p",
            "played": "CKC4C9C7",
            "ourSystem": "21GF-GIB",
            "theirSystem": "21GF-GIB",
            "scoring": "IMP",
            "details": "true",
        },
    )
    assert p1.status_code == 200
    # Trick 5 discard: master clubs protected AND resolved with 0 L2 evaluator calls!
    p5 = client.get(
        "/seat/play",
        params={
            "hand": "T842.7.874.AK853",
            "dummy": "J76.K63.KJ963.Q4",
            "seat": "S",
            "dealer": "N",
            "vul": "None",
            "ctx": "p-1N-p-3N-p-p-p",
            "played": "CKC4C9C7CACQCJC6C8S6C2CTHQH7H3H4H5",
            "ourSystem": "21GF-GIB",
            "theirSystem": "21GF-GIB",
            "scoring": "IMP",
            "details": "true",
        },
    )
    assert p5.status_code == 200
    body = p5.json()
    assert body["card"].startswith("D")
    assert body["telemetry"]["evaluator_calls"] == 0


def test_21gf_gib_skill_includes_v0714_consistency_rules() -> None:
    from tenace.layer1_strategist.strategist import build_strategist_system_prompt

    skill = load_bidding_skill("21gf_gib")
    assert skill.meta.version >= "1.2"
    full_text = build_strategist_system_prompt(
        skill.to_convention_card(), phase="auction"
    ).lower()
    # 1) Jacoby 2NT: 3M = 18+ no shortage vs 3NT = 15-17 no shortage
    assert "jacoby `2nt`" in full_text or "jacoby 2nt" in full_text
    assert "18+" in full_text and "15" in full_text
    # 2) Respect partner's 5M slam sign-off (never pull 5H into 4-3 6S)
    assert "5m" in full_text or "5h" in full_text
    assert "sign-off" in full_text or "sign off" in full_text
    # 3) RKCB 4/5 keycards + trump Queen -> bid 6
    assert "4 of 5" in full_text or "4/5" in full_text
    # 4) Never rebid a 5-card major at the 3-level over weak 3C
    assert "5-card" in full_text and "3c" in full_text
    # 5) Flat 13 4-3-3-3 passes 2NT invite
    assert "4-3-3-3" in full_text and "2nt" in full_text
    # 6) Pass partner's balancing 2M without extras
    assert "balancing" in full_text
