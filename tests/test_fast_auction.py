from __future__ import annotations

import pyspiel

from tenace.agent import TenaceAgent
from tenace.domain.types import (
    PASS_ACTION,
    Seat,
    StrategyState,
    TacticalDecision,
    action_label,
)
from tenace.layer1_strategist.strategist import build_strategist_system_prompt
from tenace.layer1_strategist import SAYC_CONVENTION_CARD
from tenace.layer3_rules import RuleDDSEvaluator
from tenace.server import ModelProfile, create_app
from fastapi.testclient import TestClient


class _CountingStrategistClient:
    def __init__(self, plan_summary: str) -> None:
        self.plan_summary = plan_summary
        self.calls = 0
        self.last_system_prompt = ""

    def generate_structured(self, system_prompt: str, user_prompt: str, schema):
        del user_prompt
        self.calls += 1
        self.last_system_prompt = system_prompt
        return StrategyState(
            phase="auction",
            plan_summary=self.plan_summary,
            target_or_threat="Partscore",
            assumptions=[],
            seat_constraints={},
            revision=self.calls,
        )


class _CountingEvaluatorClient:
    def __init__(self, chosen_action: int = PASS_ACTION) -> None:
        self.chosen_action = chosen_action
        self.calls = 0

    def generate_structured(self, system_prompt: str, user_prompt: str, schema):
        del system_prompt, user_prompt, schema
        self.calls += 1
        return TacticalDecision(
            chosen_action=self.chosen_action,
            option_scores={action_label(self.chosen_action): 0.9},
            assumption_violated=False,
            violation_reason="",
            rationale="mock eval",
        )


def _dealt_state_with_hands(hands: dict[int, list[int]], dealer: int = 0) -> pyspiel.State:
    game = pyspiel.load_game(
        "bridge",
        {
            "dealer": dealer,
            "dealer_vul": False,
            "non_dealer_vul": False,
            "use_double_dummy_result": False,
        },
    )
    st = game.new_initial_state()
    for r in range(13):
        for p in range(4):
            st.apply_action(hands[p][r])
    return st


def _make_flat_bust_deal() -> pyspiel.State:
    # Card ID = rank * 4 + suit (rank 0=2..12=A, suit 0=C,1=D,2=H,3=S)
    # Give North (0) a flat 4 HCP 4-3-3-3 hand: C:Q,4,3,2 D:J,5,2 H:6,4,2 S:J,5,3 -> wait: Q(2)+J(1)+J(1)=4 HCP
    def cid(suit: int, rank: int) -> int:
        return rank * 4 + suit

    north = [
        cid(0, 10), cid(0, 2), cid(0, 1), cid(0, 0),  # C: Q 4 3 2 (4 cards, 2 HCP)
        cid(1, 9), cid(1, 3), cid(1, 0),              # D: J 5 2 (3 cards, 1 HCP)
        cid(2, 4), cid(2, 2), cid(2, 0),              # H: 6 4 2 (3 cards, 0 HCP)
        cid(3, 9), cid(3, 3), cid(3, 1),              # S: J 5 3 (3 cards, 1 HCP)
    ]
    used = set(north)
    rest = [c for c in range(52) if c not in used]
    hands = {
        0: sorted(north),
        1: sorted(rest[26:39]),  # High cards (Aces/Kings) for East
        2: sorted(rest[13:26]),
        3: sorted(rest[0:13]),
    }
    return _dealt_state_with_hands(hands, dealer=0)


def test_fast_auction_flat_bust_passes_without_llm_calls() -> None:
    st = _make_flat_bust_deal()
    l1 = _CountingStrategistClient("Pass; flat 4 HCP.")
    l2 = _CountingEvaluatorClient(PASS_ACTION)
    agent = TenaceAgent(
        seat=Seat.NORTH,
        strategist_client=l1,
        evaluator_client=l2,
        dds_evaluator=RuleDDSEvaluator(num_worlds=2, rng_seed=1),
        fast_auction=True,
    )
    act = agent.step(st)
    assert act == PASS_ACTION
    assert l1.calls == 0
    assert l2.calls == 0
    assert agent.forced_moves == 1


def test_fast_auction_does_not_bypass_after_partner_opens() -> None:
    # South (2) deals and opens 2C strong forcing -> West passes -> North (0) with flat 4 HCP MUST call L1!
    st = _make_flat_bust_deal()
    # Rebuild with dealer=2 (South)
    game = pyspiel.load_game(
        "bridge",
        {"dealer": 2, "dealer_vul": False, "non_dealer_vul": False, "use_double_dummy_result": False},
    )
    st2 = game.new_initial_state()
    # Extract hands from st history
    hist = st.history()
    for c in hist:
        st2.apply_action(c)
    # South bids 2C (action 55 + 5 = 60), West passes
    two_clubs = next(a for a in st2.legal_actions() if action_label(a) == "2C")
    two_diamonds = next(a for a in st2.legal_actions() if action_label(a) == "2D")
    st2.apply_action(two_clubs)
    st2.apply_action(PASS_ACTION)

    l1 = _CountingStrategistClient("Bid 2D waiting response to 2C.")
    l2 = _CountingEvaluatorClient(two_diamonds)
    agent = TenaceAgent(
        seat=Seat.NORTH,
        strategist_client=l1,
        evaluator_client=l2,
        dds_evaluator=RuleDDSEvaluator(num_worlds=2, rng_seed=1),
        fast_auction=True,
    )
    act = agent.step(st2)
    assert act == two_diamonds
    assert l1.calls == 1
    # Unambiguous L1 recommendation skips L2 in fast_auction mode!
    assert l2.calls == 0


def test_fast_auction_falls_back_to_l2_when_l1_hedges() -> None:
    st = _make_flat_bust_deal()
    # Let East (1) act (has >5 HCP from rest[0:13]) after North passes
    st.apply_action(PASS_ACTION)
    one_spade = next(a for a in st.legal_actions() if action_label(a) == "1S")
    l1 = _CountingStrategistClient("Bid 1S or 1NT depending on style.")
    l2 = _CountingEvaluatorClient(one_spade)
    agent = TenaceAgent(
        seat=Seat.EAST,
        strategist_client=l1,
        evaluator_client=l2,
        dds_evaluator=RuleDDSEvaluator(num_worlds=2, rng_seed=1),
        fast_auction=True,
    )
    act = agent.step(st)
    assert l1.calls == 1
    assert l2.calls == 1
    assert act == one_spade


def test_fast_auction_compact_prompt_and_server_toggle() -> None:
    prompt_fast = build_strategist_system_prompt(
        SAYC_CONVENTION_CARD, phase="auction", fast_auction=True
    )
    prompt_std = build_strategist_system_prompt(
        SAYC_CONVENTION_CARD, phase="auction", fast_auction=False
    )
    assert "seat_constraints" in prompt_fast and "{}" in prompt_fast
    assert prompt_fast != prompt_std

    app = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="ccba",
        fast_auction=True,
        web_invite_code=None,
    )
    client = TestClient(app)
    r = client.post(
        "/v1/step",
        json={
            "seat": "EAST",
            "board_number": 2,
            "tournament_seed": 42,
            "action_history": [],
            "bidding_system": "ccba",
            "scoring_mode": "IMP",
        },
    )
    assert r.status_code == 200
    data = r.json()
    # Board 2 East (seed 42) has a 5 HCP 4-3-3-3 flat hand -> 0-LLM Pass!
    assert data["action_label"] == "Pass"
    assert data["telemetry"]["strategist_calls"] == 0
    assert data["telemetry"]["evaluator_calls"] == 0
