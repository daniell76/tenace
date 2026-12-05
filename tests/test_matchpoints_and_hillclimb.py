from __future__ import annotations

from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from tenace.domain.types import (
    CandidateOption,
    Seat,
    TacticalDecision,
)
from tenace.layer1_strategist.strategist import StrategistEngine, format_vulnerability
from tenace.layer3_rules.dds_evaluator import RuleDDSEvaluator, compute_mp_pairwise_evs
from tenace.layer3_rules.tracker import BoardFactSnapshot
from tenace.seat_api import parse_scoring_mode
from tenace.server import ModelProfile, create_app
from tenace.skills import load_bidding_skill


def test_parse_scoring_mode_normalizes_variants() -> None:
    assert parse_scoring_mode("MP", None) == "MP"
    assert parse_scoring_mode("mp", None) == "MP"
    assert parse_scoring_mode("Matchpoints", None) == "MP"
    assert parse_scoring_mode("pairs", None) == "MP"
    assert parse_scoring_mode(None, "MP") == "MP"
    assert parse_scoring_mode("IMP", "MP") == "IMP"
    assert parse_scoring_mode("IMP", None) == "IMP"
    assert parse_scoring_mode(None, None) == "IMP"
    assert parse_scoring_mode("", "") == "IMP"


def test_format_vulnerability_renders_mp_vs_imp_scoring() -> None:
    base_kwargs: dict[str, Any] = dict(
        observer=Seat.SOUTH,
        phase="auction",
        own_cards=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        own_hcp=10,
        ns_vulnerable=True,
        ew_vulnerable=False,
    )
    imp_facts = BoardFactSnapshot(**base_kwargs, scoring_mode="IMP")
    mp_facts = BoardFactSnapshot(**base_kwargs, scoring_mode="MP")

    assert format_vulnerability(imp_facts).startswith("Scoring: Duplicate IMPs |")
    mp_line = format_vulnerability(mp_facts)
    assert "Matchpoints (MP" in mp_line
    assert "overtrick" in mp_line.lower()
    assert "Us: VULNERABLE" in mp_line


def test_mp_pairwise_ev_prefers_80pct_overtrick_while_imp_prefers_safety_play() -> None:
    # 10 worlds: Card A makes +1 (+650) in 8 worlds and goes down 1 (-100) in 2 worlds.
    # Card B makes exactly (+620) in all 10 worlds.
    # Raw IMP EV: A = +500, B = +620 -> IMP (max_make_prob_drop=0.15) picks B (safety play).
    # Pairwise MP: A beats B in 8/10 worlds (80% MP -> 320.0), B beats A in 2/10 (80.0).
    # Since make_prob drop is 0.20 <= mp_max_make_prob_drop (0.25), MP picks A!
    payoffs_by_action = {
        0: [650.0] * 8 + [-100.0] * 2,
        1: [620.0] * 10,
    }
    mp_evs = compute_mp_pairwise_evs(payoffs_by_action)
    assert mp_evs[0] > mp_evs[1]
    assert abs(mp_evs[0] - 320.0) < 1e-6
    assert abs(mp_evs[1] - 80.0) < 1e-6

    evaluator = RuleDDSEvaluator(
        num_worlds=10,
        max_make_prob_drop=0.15,
        mp_max_make_prob_drop=0.25,
        max_ev_drop=80.0,
    )
    cand_a_mp = CandidateOption(action=0, label="S:Q", baseline_ev=mp_evs[0], make_prob=0.80)
    cand_b_mp = CandidateOption(action=1, label="S:A", baseline_ev=mp_evs[1], make_prob=1.00)
    decision = TacticalDecision(option_scores={"S:Q": 0.5, "S:A": 0.5}, rationale="neutral")

    # In IMP mode, make_prob gate (0.15) + raw EV picks safety play (action 1).
    cand_a_imp = CandidateOption(action=0, label="S:Q", baseline_ev=500.0, make_prob=0.80)
    cand_b_imp = CandidateOption(action=1, label="S:A", baseline_ev=620.0, make_prob=1.00)
    assert (
        evaluator.select_guarded_action(
            [cand_a_imp, cand_b_imp], decision, phase="play", scoring_mode="IMP"
        )
        == 1
    )

    # In MP mode, pairwise MP EV picks the 80% overtrick line (action 0) within 0.25 safety floor.
    assert (
        evaluator.select_guarded_action(
            [cand_a_mp, cand_b_mp], decision, phase="play", scoring_mode="MP"
        )
        == 0
    )


def test_mp_mode_blocks_cold_game_risk_below_safety_floor() -> None:
    # Card A risks a cold contract (make_prob=0.60 vs 1.00 -> drop 0.40 > 0.25 MP safety floor).
    evaluator = RuleDDSEvaluator(
        num_worlds=10,
        max_make_prob_drop=0.15,
        mp_max_make_prob_drop=0.25,
        max_ev_drop=80.0,
    )
    cand_risky = CandidateOption(action=0, label="H:6", baseline_ev=240.0, make_prob=0.60)
    cand_cold = CandidateOption(action=1, label="D:A", baseline_ev=160.0, make_prob=1.00)
    decision = TacticalDecision(option_scores={"H:6": 0.9, "D:A": 0.5}, rationale="overtrick")

    assert (
        evaluator.select_guarded_action(
            [cand_risky, cand_cold], decision, phase="play", scoring_mode="MP"
        )
        == 1
    )
    assert (
        evaluator.unique_viable_play_action([cand_risky, cand_cold], scoring_mode="MP")
        == 1
    )


def test_seat_api_propagates_matchtype_mp_and_separates_cache_keys() -> None:
    seen_scoring_modes: list[str] = []
    orig_update = StrategistEngine.update_strategy

    def _spy_update(self: StrategistEngine, facts: BoardFactSnapshot, *args: Any, **kwargs: Any) -> Any:
        seen_scoring_modes.append(facts.scoring_mode)
        return orig_update(self, facts, *args, **kwargs)

    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
    )
    client = TestClient(app)

    with patch.object(StrategistEngine, "update_strategy", autospec=True, side_effect=_spy_update):
        r_imp = client.get(
            "/seat/bid",
            params={
                "dealer": "N",
                "seat": "S",
                "vul": "NS",
                "ctx": "1C--",
                "hand": "K74.Q983.KJ84.52",
                "ourSystem": "21GF-GIB",
                "theirSystem": "21GF-GIB",
                "matchtype": "IMP",
                "details": "true",
            },
        )
        assert r_imp.status_code == 200
        assert r_imp.json()["telemetry"]["strategist_calls"] == 1
        assert seen_scoring_modes == ["IMP"]

        # Same exact board with matchtype=MP must NOT hit the IMP cache and must pass MP to Layer 1!
        r_mp = client.get(
            "/seat/bid",
            params={
                "dealer": "N",
                "seat": "S",
                "vul": "NS",
                "ctx": "1C--",
                "hand": "K74.Q983.KJ84.52",
                "ourSystem": "21GF-GIB",
                "theirSystem": "21GF-GIB",
                "matchtype": "MP",
                "details": "true",
            },
        )
        assert r_mp.status_code == 200
        assert r_mp.json()["telemetry"]["strategist_calls"] == 1
        assert seen_scoring_modes == ["IMP", "MP"]

        # Replaying matchtype=MP hits the MP cache (0 extra strategist calls)
        r_mp_2 = client.get(
            "/seat/bid",
            params={
                "dealer": "N",
                "seat": "S",
                "vul": "NS",
                "ctx": "1C--",
                "hand": "K74.Q983.KJ84.52",
                "ourSystem": "21GF-GIB",
                "theirSystem": "21GF-GIB",
                "matchtype": "MP",
                "details": "true",
            },
        )
        assert r_mp_2.status_code == 200
        assert r_mp_2.json()["telemetry"]["cache_hit"] == 1
        assert seen_scoring_modes == ["IMP", "MP"]


def test_21gf_gib_skill_includes_hillclimb_v063_calibration_notes() -> None:
    card = load_bidding_skill("21gf_gib").to_convention_card()
    combined = f"{card.summary_rules}\n{card.detailed_rules}\n{card.calibration_notes}"
    assert "4-4" in combined and "4H" in combined
    assert "missing 2 keycards" in combined.lower() or "trump queen" in combined.lower()
    assert "stopper" in combined.lower() and "2NT" in combined
    assert "captaincy" in combined.lower() and "4NT" in combined
    assert "reverse" in combined.lower() and "singleton" in combined.lower()
    assert "favorable" in combined.lower()
    assert "texas" in combined.lower() and "4D" in combined and "4H" in combined
    assert "gerber" in combined.lower()


def test_third_hand_lowest_touching_honor_hides_higher_honors_on_defense() -> None:
    from tenace.domain.types import Suit, card_id
    from tenace.layer3_rules.tracker import collapse_equivalent_actions

    # Holding H:Q (rank 10), H:J (rank 9), H:T (rank 8), H:4 (rank 2)
    legal = [
        card_id(Suit.HEARTS, 10),
        card_id(Suit.HEARTS, 9),
        card_id(Suit.HEARTS, 8),
        card_id(Suit.HEARTS, 2),
    ]
    # Leading (third_hand_lowest_honor=False): top of touching honors -> H:Q
    lead_opts = collapse_equivalent_actions(legal, third_hand_lowest_honor=False)
    assert [o.label for o in lead_opts] == ["H:4", "H:Q"]

    # Following on defense (third_hand_lowest_honor=True): lowest of touching honors -> H:T
    follow_opts = collapse_equivalent_actions(legal, third_hand_lowest_honor=True)
    assert [o.label for o in follow_opts] == ["H:4", "H:T"]
