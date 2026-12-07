from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tenace.domain.types import StrategyState
from tenace.models.clients import VertexGeminiClient
from tenace.server import ModelProfile, create_app
from tenace.finetune.dataset import (
    extract_pbn_bidding_examples,
    format_compact_auction_prompt,
    rebalance_examples,
    write_chat_jsonl,
)


class _FailingGenAiModels:
    def generate_content(self, **kwargs: Any) -> Any:
        del kwargs
        raise TimeoutError("simulated Vertex 14s read timeout")


class _FailingGenAiClient:
    def __init__(self) -> None:
        self.models = _FailingGenAiModels()


class _FakeFallbackStrategist:
    def __init__(self) -> None:
        self.calls = 0

    def generate_structured(self, system_prompt: str, user_prompt: str, schema: Any) -> Any:
        del system_prompt, user_prompt, schema
        self.calls += 1
        return StrategyState(
            phase="auction",
            plan_summary="Bid 1D; fallback fast model response.",
            target_or_threat="Partscore",
            assumptions=[],
            seat_constraints={},
            revision=1,
        )


def test_vertex_client_invokes_fallback_on_timeout() -> None:
    fallback = _FakeFallbackStrategist()
    client = VertexGeminiClient(
        project="demo-proj",
        location="global",
        model="gemini-4-neon",
        thinking_level="LOW",
        request_timeout_s=14.0,
        fallback_client=fallback,
        genai_client=_FailingGenAiClient(),
    )
    out = client.generate_structured("sys", "user", StrategyState)
    assert fallback.calls == 1
    assert out.plan_summary.startswith("Bid 1D;")


def test_seat_api_enforces_max_play_replans_across_stateless_requests() -> None:
    # With max_play_replans=1, Trick 1 post-dummy runs L1 once, and a later surprise void
    # on Trick 2 MUST NOT trigger additional L1 calls across stateless /seat/play calls.
    # With max_play_replans=2, the exact same surprise void DOES trigger a 2nd L1 replan.
    base_params = {
        "dealer": "N",
        "seat": "N",
        "vul": "None",
        "ctx": "1N--3N------",
        "hand": "A84.KQ3.A96.KQ82",
        "dummy": "J73.AT5.KQT5.A64",
        "details": "true",
    }

    app_capped = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="21gf_gib",
        seat_api_only=True,
        max_play_replans=1,
    )
    client_capped = TestClient(app_capped)

    r1 = client_capped.get("/seat/play", params={**base_params, "played": "SK"})
    assert r1.status_code == 200, r1.text
    assert r1.json()["telemetry"]["strategist_calls"] == 1

    # Trick 1: E:SK S:S3 W:S2 N:SA (North wins); Trick 2: N:HK E:H2 S:H5 W:D2 (West void in Hearts!)
    r2 = client_capped.get("/seat/play", params={**base_params, "played": "SKS3S2SAHKH2H5D2"})
    assert r2.status_code == 200, r2.text
    assert r2.json()["telemetry"]["strategist_calls"] == 0

    app_replan = create_app(
        default_profile=ModelProfile(mode="mock"),
        default_dds_worlds=2,
        default_system="21gf_gib",
        seat_api_only=True,
        max_play_replans=2,
    )
    client_replan = TestClient(app_replan)
    assert client_replan.get("/seat/play", params={**base_params, "played": "SK"}).status_code == 200
    r2_allowed = client_replan.get(
        "/seat/play", params={**base_params, "played": "SKS3S2SAHKH2H5D2"}
    )
    assert r2_allowed.status_code == 200, r2_allowed.text
    assert r2_allowed.json()["telemetry"]["strategist_calls"] == 1


def test_finetune_pbn_extractor_and_jsonl_writer(tmp_path: Path) -> None:
    sample_pbn = """
[Event "Daily IMP 2026-12-05"]
[Board "1"]
[West "Brill"]
[North "Brill"]
[East "Brill"]
[South "Tenace"]
[Dealer "N"]
[Vulnerable "None"]
[Deal "N:KT92.T75.864.K63 Q4.Q962.AT7.AT94 A73.3.KQ952.QJ72 J865.AKJ84.J3.85"]
[Scoring "IMP"]
[Auction "N"]
Pass 1C 1D 1H
2D 2H 3D 4H
Pass Pass Pass
"""
    pbn_file = tmp_path / "sample.pbn"
    pbn_file.write_text(sample_pbn.strip() + "\n", encoding="utf-8")

    examples = extract_pbn_bidding_examples(pbn_file, system_id="21gf_gib")
    assert len(examples) == 11
    first = examples[0]
    assert first.seat == "NORTH"
    assert first.target_call == "Pass"
    assert "SYS:21gf_gib" in first.prompt
    assert "SCORE:IMP" in first.prompt

    # South's 1D overcall after N:Pass, E:1C
    south_overcall = examples[2]
    assert south_overcall.seat == "SOUTH"
    assert south_overcall.target_call == "1D"
    assert "N:Pass E:1C" in south_overcall.prompt

    out_jsonl = tmp_path / "train.jsonl"
    n_written = write_chat_jsonl(examples, out_jsonl)
    assert n_written == 11
    lines = out_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 11
    assert '"role": "assistant"' in lines[0]
    assert '"content": "Pass"' in lines[0]

    compact = format_compact_auction_prompt(
        system_id="ccba",
        scoring_mode="MP",
        dealer="NORTH",
        ns_vulnerable=True,
        ew_vulnerable=False,
        seat="SOUTH",
        hand_pbn="A73.3.KQ952.QJ72",
        auction_calls=[("NORTH", "Pass"), ("EAST", "1C")],
    )
    assert "SYS:ccba" in compact
    assert "VUL:NS" in compact
    assert "SCORE:MP" in compact


def test_finetune_v2_symbolic_prompt_and_rebalancing(tmp_path: Path) -> None:
    # V2 prompt must expose explicit HCP, suit lengths, void marker '-', last non-Pass bid, and partner bid.
    v2 = format_compact_auction_prompt(
        system_id="21gf_gib",
        scoring_mode="IMP",
        dealer="WEST",
        ns_vulnerable=True,
        ew_vulnerable=True,
        seat="SOUTH",
        hand_pbn="A2..AKQT5.AK9876",
        auction_calls=[
            ("WEST", "Pass"),
            ("NORTH", "2H"),
            ("EAST", "Pass"),
            ("SOUTH", "2NT"),
            ("WEST", "Pass"),
            ("NORTH", "3H"),
            ("EAST", "Pass"),
        ],
        prompt_version="v2",
    )
    assert "HCP:20" in v2  # A(4)+AKQ(9)+AK(7)=20
    assert "SHAPE:2-0-5-6" in v2
    assert "S(2):A2 H(0):- D(5):AKQT5 C(6):AK9876" in v2
    assert "LAST:3H" in v2
    assert "PRT:3H" in v2

    sample_pbn = """
[Event "Daily IMP 2026-12-06"]
[Board "1"]
[West "Brill"]
[North "Brill"]
[East "Brill"]
[South "Brill"]
[Dealer "N"]
[Vulnerable "None"]
[Deal "N:KT92.T75.864.K63 Q4.Q962.AT7.AT94 A73.3.KQ952.QJ72 J865.AKJ84.J3.85"]
[Scoring "IMP"]
[Auction "N"]
Pass 1C Pass Pass
Pass
"""
    pbn_file = tmp_path / "b.pbn"
    pbn_file.write_text(sample_pbn.strip() + "\n", encoding="utf-8")
    exs = extract_pbn_bidding_examples(pbn_file, system_id="21gf_gib", prompt_version="v2")
    assert len(exs) == 5
    assert "HCP:" in exs[0].prompt
    assert "S(4):KT92" in exs[0].prompt

    # 4 Pass + 1 non-Pass -> rebalancing with max_pass_ratio=0.5 caps Pass to at most 1 (1/(1+1)=0.5)
    balanced = rebalance_examples(exs, max_pass_ratio=0.5, seed=42)
    pass_cnt = sum(1 for e in balanced if e.target_call == "Pass")
    non_pass_cnt = sum(1 for e in balanced if e.target_call != "Pass")
    assert non_pass_cnt == 1
    assert pass_cnt == 1
