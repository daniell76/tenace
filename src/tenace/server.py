from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import hashlib
import hmac
import logging
import os
from pathlib import Path
import random
import threading
from typing import Any, Literal
import zlib

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.api_core import exceptions as gcp_exceptions
from google.genai import errors as genai_errors
from google.genai._gaos.lib import compat_errors
import pyspiel
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)
import uvicorn

logger = logging.getLogger(__name__)

_UPSTREAM_MODEL_ERRORS: tuple[type[Exception], ...] = (
    ValueError,
    genai_errors.APIError,
    compat_errors.GeminiNextGenAPIClientError,
    gcp_exceptions.GoogleAPIError,
)

from tenace.agent import TenaceAgent
from tenace.cli import (
    DEFAULT_STRATEGIST_MODEL,
    ModelProfile,
    ThinkingLevel,
    build_clients_for_profile,
    format_match_report,
    normalize_thinking_level,
)
from tenace.domain.types import (
    BIDDING_ACTION_BASE,
    DBL_ACTION,
    DENOMINATION_CHARS,
    FIRST_CONTRACT_BID_ACTION,
    MAX_ACTION,
    NUM_CARDS,
    PASS_ACTION,
    RDBL_ACTION,
    Seat,
    StrategyState,
    Suit,
    action_label,
    card_rank,
    card_suit,
    hand_hcp,
)
from tenace.harness.duplicate import (
    BridgeSeatBot,
    DuplicateMatchRunner,
    FirstLegalPassBaselineBot,
    MatchSummary,
    wbf_board_params,
)
from tenace.layer1_strategist import ConventionCard
from tenace.layer3_rules import (
    RuleDDSEvaluator,
    RuleFactTracker,
    collapse_equivalent_actions,
    score_bridge_contract,
    solve_exact_remaining_tricks,
    trick_winner,
)
from tenace.models.clients import StructuredModelClient, VertexGeminiClient
from tenace.skills import (
    BiddingSkill,
    BiddingSkillMeta,
    SkillNotFoundError,
    SkillRegistry,
    default_bidding_system_from_env,
    default_skill_registry,
    validate_skill_slug,
)

SERVICE_VERSION = "0.1.0"
_MAX_CACHED_PROFILES = 16
_MAX_INT32 = 2_147_483_647
_MAX_BOARD_NUMBER = 1024
WEB_DIR = Path(__file__).resolve().parent / "web"

SeatName = Literal["NORTH", "EAST", "SOUTH", "WEST"]
StrictToken = StrictInt | StrictStr

_CARD_LABEL_TO_ID: dict[str, int] = {
    action_label(card).upper(): card for card in range(NUM_CARDS)
}
_ACTION_LABEL_TO_ID: dict[str, int] = {
    action_label(action).upper(): action for action in range(MAX_ACTION + 1)
}

__all__ = [
    "InviteAuthRequest",
    "MatchRequest",
    "MatchResponse",
    "SkillDetailResponse",
    "SkillListResponse",
    "StepRequest",
    "StepResponse",
    "TableParRequest",
    "TableParResponse",
    "TableStateRequest",
    "TableStateResponse",
    "compute_table_par",
    "compute_table_state",
    "create_app",
    "default_dds_worlds_from_env",
    "default_profile_from_env",
    "main",
    "parse_action_token",
    "parse_card_token",
    "reconstruct_step_state",
    "resolve_server_bind",
]


def _opt_env(mapping: Mapping[str, str], key: str) -> str | None:
    raw = mapping.get(key)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def parse_card_token(token: int | str) -> int:
    """Parse a canonical card ID (`0..51`) or label (`'C:2'`..`'S:A'`, case-insensitive)."""
    if isinstance(token, bool):
        raise ValueError("Card token cannot be a boolean")
    if isinstance(token, int):
        if 0 <= token < NUM_CARDS:
            return int(token)
        raise ValueError(f"Card token ID must be in [0, {NUM_CARDS - 1}], got {token}")
    if isinstance(token, str):
        key = token.strip().upper()
        card = _CARD_LABEL_TO_ID.get(key)
        if card is not None:
            return card
        raise ValueError(f"Unknown card token: {token!r}")
    raise ValueError(f"Card token must be int or str, got {type(token).__name__}")


def parse_action_token(token: int | str) -> int:
    """Parse an OpenSpiel Bridge action ID (`0..89`) or canonical label (`'Pass'`, `'1NT'`, `'S:A'`)."""
    if isinstance(token, bool):
        raise ValueError("Action token cannot be a boolean")
    if isinstance(token, int):
        if 0 <= token <= MAX_ACTION:
            return int(token)
        raise ValueError(f"Action token ID must be in [0, {MAX_ACTION}], got {token}")
    if isinstance(token, str):
        key = token.strip().upper()
        action = _ACTION_LABEL_TO_ID.get(key)
        if action is not None:
            return action
        raise ValueError(f"Unknown action token: {token!r}")
    raise ValueError(f"Action token must be int or str, got {type(token).__name__}")


def default_profile_from_env(env: Mapping[str, str] | None = None) -> ModelProfile:
    """Build the default `ModelProfile` from Cloud Run environment variables."""
    mapping = os.environ if env is None else env

    mode = _opt_env(mapping, "TENACE_MODE") or "vertex"
    project = _opt_env(mapping, "GOOGLE_CLOUD_PROJECT")
    strategist_location = _opt_env(mapping, "TENACE_STRATEGIST_LOCATION") or "global"
    strategist_model = (
        _opt_env(mapping, "TENACE_STRATEGIST_MODEL") or DEFAULT_STRATEGIST_MODEL
    )
    strategist_thinking_level = normalize_thinking_level(
        _opt_env(mapping, "TENACE_STRATEGIST_THINKING_LEVEL"),
        field_name="TENACE_STRATEGIST_THINKING_LEVEL",
    )
    evaluator_backend = _opt_env(mapping, "TENACE_EVALUATOR_BACKEND") or "decisions"
    evaluator_location = _opt_env(mapping, "TENACE_EVALUATOR_LOCATION")
    evaluator_model = _opt_env(mapping, "TENACE_EVALUATOR_MODEL")
    evaluator_thinking_level = normalize_thinking_level(
        _opt_env(mapping, "TENACE_EVALUATOR_THINKING_LEVEL"),
        field_name="TENACE_EVALUATOR_THINKING_LEVEL",
    )
    evaluator_endpoint_id = _opt_env(mapping, "TENACE_EVALUATOR_ENDPOINT_ID")
    decisions_auth = _opt_env(mapping, "TENACE_DECISIONS_AUTH") or "vertex"

    raw_threshold = _opt_env(mapping, "TENACE_DECISIONS_VIOLATION_THRESHOLD")
    threshold = 0.70 if raw_threshold is None else float(raw_threshold)

    return ModelProfile(
        mode=mode,  # type: ignore[arg-type]
        project=project,
        strategist_location=strategist_location,
        strategist_model=strategist_model,
        strategist_thinking_level=strategist_thinking_level,
        evaluator_backend=evaluator_backend,  # type: ignore[arg-type]
        evaluator_location=evaluator_location,  # type: ignore[arg-type]
        evaluator_model=evaluator_model,  # type: ignore[arg-type]
        evaluator_thinking_level=evaluator_thinking_level,
        evaluator_endpoint_id=evaluator_endpoint_id,
        decisions_auth=decisions_auth,  # type: ignore[arg-type]
        decisions_violation_threshold=threshold,
    )


def default_dds_worlds_from_env(env: Mapping[str, str] | None = None) -> int:
    """Read `TENACE_DDS_WORLDS` from environment variables (default `16`, must be `>= 1`)."""
    mapping = os.environ if env is None else env
    raw = _opt_env(mapping, "TENACE_DDS_WORLDS")
    if raw is None:
        return 16
    worlds = int(raw)
    if worlds < 1:
        raise ValueError(f"TENACE_DDS_WORLDS must be >= 1, got {worlds}")
    return worlds


def default_max_play_replans_from_env(env: Mapping[str, str] | None = None) -> int:
    """Read `TENACE_MAX_PLAY_REPLANS` from environment variables (default `3`, must be `>= 1`)."""
    mapping = os.environ if env is None else env
    raw = _opt_env(mapping, "TENACE_MAX_PLAY_REPLANS")
    if raw is None:
        return 3
    replans = int(raw)
    if replans < 1:
        raise ValueError(f"TENACE_MAX_PLAY_REPLANS must be >= 1, got {replans}")
    return replans


def default_l1_timeout_s_from_env(env: Mapping[str, str] | None = None) -> float | None:
    """Read optional `TENACE_L1_TIMEOUT_SECONDS` (positive float seconds)."""
    mapping = os.environ if env is None else env
    raw = _opt_env(mapping, "TENACE_L1_TIMEOUT_SECONDS")
    if raw is None:
        return None
    timeout_s = float(raw)
    if timeout_s <= 0.0:
        raise ValueError(f"TENACE_L1_TIMEOUT_SECONDS must be > 0, got {timeout_s}")
    return timeout_s


def default_fallback_strategist_from_env(
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, ThinkingLevel | None]:
    """Read optional `TENACE_FALLBACK_STRATEGIST_MODEL` and its thinking level."""
    mapping = os.environ if env is None else env
    model = _opt_env(mapping, "TENACE_FALLBACK_STRATEGIST_MODEL")
    if model is None:
        return None, None
    level = normalize_thinking_level(
        _opt_env(mapping, "TENACE_FALLBACK_STRATEGIST_THINKING_LEVEL") or "LOW",
        field_name="TENACE_FALLBACK_STRATEGIST_THINKING_LEVEL",
    )
    return model, level


def default_play_strategist_from_env(
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, ThinkingLevel | None]:
    """Read optional `TENACE_PLAY_STRATEGIST_MODEL` for fast play-phase strategy."""
    mapping = os.environ if env is None else env
    model = _opt_env(mapping, "TENACE_PLAY_STRATEGIST_MODEL")
    if model is None:
        return None, None
    level = normalize_thinking_level(
        _opt_env(mapping, "TENACE_PLAY_STRATEGIST_THINKING_LEVEL") or "LOW",
        field_name="TENACE_PLAY_STRATEGIST_THINKING_LEVEL",
    )
    return model, level


def resolve_server_bind(env: Mapping[str, str] | None = None) -> tuple[str, int]:
    """Resolve `(host, port)` from `HOST` (default `'0.0.0.0'`) and `PORT` (default `8080`)."""
    mapping = os.environ if env is None else env

    if "HOST" in mapping:
        host = mapping["HOST"].strip()
        if not host:
            raise ValueError("HOST must be a non-blank string")
    else:
        host = "0.0.0.0"

    if "PORT" in mapping:
        raw_port = mapping["PORT"].strip()
        if not raw_port:
            raise ValueError("PORT must be an integer between 1 and 65535")
        port = int(raw_port)
    else:
        port = 8080

    if not (1 <= port <= 65535):
        raise ValueError(f"PORT must be between 1 and 65535, got {port}")
    return host, port


class StepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seat: SeatName
    board_number: int = Field(default=1, ge=1, le=_MAX_BOARD_NUMBER)
    own_hand: list[StrictToken] | None = None
    dummy_hand: list[StrictToken] | None = None
    tournament_seed: int | None = Field(default=None, ge=0, le=_MAX_INT32)
    action_history: list[StrictToken] = Field(default_factory=list)
    prior_strategy: StrategyState | None = None
    profile: ModelProfile | None = None
    bidding_system: StrictStr | None = None
    convention_card: ConventionCard | None = None
    opponent_bidding_system: StrictStr | None = None
    opponent_convention_card: ConventionCard | None = None
    dds_worlds: int | None = Field(default=None, ge=1, le=256)
    seed: int = Field(default=42, ge=0, le=_MAX_INT32)
    scoring_mode: Literal["IMP", "MP"] = "IMP"
    bot: Literal["tenace", "baseline"] = "tenace"

    @field_validator("seat", mode="before")
    @classmethod
    def _normalize_seat(cls, value: Any) -> Any:
        if type(value) is Seat:
            return value.name
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("board_number", "tournament_seed", "dds_worlds", "seed", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean value is not valid for integer field")
        return value

    @model_validator(mode="after")
    def _validate_deal_mode_and_tokens(self) -> StepRequest:
        if (self.own_hand is None) == (self.tournament_seed is None):
            raise ValueError(
                "Provide exactly one of 'own_hand' (imperfect-information mode) "
                "or 'tournament_seed' (benchmark mode)"
            )
        if self.tournament_seed is not None and self.dummy_hand is not None:
            raise ValueError("'dummy_hand' cannot be combined with 'tournament_seed'")
        if self.bidding_system is not None and self.convention_card is not None:
            raise ValueError(
                "Provide at most one of 'bidding_system' or 'convention_card', not both"
            )
        if self.bidding_system is not None:
            self.bidding_system = validate_skill_slug(self.bidding_system)
        if (
            self.opponent_bidding_system is not None
            and self.opponent_convention_card is not None
        ):
            raise ValueError(
                "Provide at most one of 'opponent_bidding_system' or "
                "'opponent_convention_card', not both"
            )
        if self.opponent_bidding_system is not None:
            self.opponent_bidding_system = validate_skill_slug(
                self.opponent_bidding_system
            )

        for tok in self.action_history:
            parse_action_token(tok)

        if self.own_hand is not None:
            own_cards = [parse_card_token(tok) for tok in self.own_hand]
            if len(own_cards) != 13 or len(set(own_cards)) != 13:
                raise ValueError("own_hand must contain exactly 13 unique cards")
            if self.dummy_hand is not None:
                dummy_cards = [parse_card_token(tok) for tok in self.dummy_hand]
                if len(dummy_cards) != 13 or len(set(dummy_cards)) != 13:
                    raise ValueError("dummy_hand must contain exactly 13 unique cards")
                if set(own_cards) & set(dummy_cards):
                    raise ValueError("own_hand and dummy_hand must be disjoint")

        return self


class StepResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: int
    action_label: str
    seat: SeatName
    phase: Literal["auction", "play"]
    strategy: StrategyState | None
    telemetry: dict[str, int]


class TableStateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tournament_seed: int = Field(default=42, ge=0, le=_MAX_INT32)
    board_number: int = Field(default=1, ge=1, le=_MAX_BOARD_NUMBER)
    action_history: list[StrictToken] = Field(default_factory=list)
    viewer_seat: SeatName = "SOUTH"
    reveal_all: StrictBool = False

    @field_validator("viewer_seat", mode="before")
    @classmethod
    def _normalize_viewer_seat(cls, value: Any) -> Any:
        if type(value) is Seat:
            return value.name
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("tournament_seed", "board_number", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean value is not valid for integer field")
        return value

    @model_validator(mode="after")
    def _validate_action_tokens(self) -> TableStateRequest:
        for tok in self.action_history:
            parse_action_token(tok)
        return self


class AuctionCallView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seat: SeatName
    label: str
    action_id: int


class ContractView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: int | None
    trump: Literal["C", "D", "H", "S", "NT"] | None
    doubled: Literal["", "X", "XX"] = ""
    declarer: SeatName | None
    dummy: SeatName | None
    formatted: str


class TrickCardView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seat: SeatName
    card: str
    action_id: int


class CompletedTrickView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trick_number: int
    leader: SeatName
    winner: SeatName
    cards: list[TrickCardView]


class LegalActionView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: int
    label: str


class TerminalResultView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ns_score: int
    ew_score: int
    contract: str
    ns_tricks: int
    ew_tricks: int


class TableStateResponse(BaseModel):
    """Imperfect-information Bridge table snapshot for an interactive viewer seat.

     Visibility & phase invariants:
    - `contract` is `None` while `phase == "auction"`, and populated once the auction
      finishes (`"Passed Out"` or a played contract such as `"3NT by SOUTH"`).
    - `legal_actions` contains public calls during `phase == "auction"`, is redacted to
      `[]` on hidden-seat `phase == "play"` turns when `reveal_all=False` unless
      `current_player == viewer_seat`, and is `[]` when `phase == "terminal"`.
    """

    model_config = ConfigDict(extra="forbid")

    tournament_seed: int
    board_number: int
    dealer: SeatName
    ns_vulnerable: bool
    ew_vulnerable: bool
    phase: Literal["auction", "play", "terminal"]
    viewer_seat: SeatName
    reveal_all: bool
    current_player: SeatName | None
    acting_hand: SeatName | None
    hands: dict[SeatName, list[str] | None]
    hand_hcp: dict[SeatName, int | None]
    remaining_counts: dict[SeatName, int]
    initial_hands: dict[SeatName, list[str]] | None
    auction_calls: list[AuctionCallView]
    contract: ContractView | None
    ns_tricks: int
    ew_tricks: int
    current_trick: list[TrickCardView]
    completed_tricks: list[CompletedTrickView]
    legal_actions: list[LegalActionView]
    terminal_result: TerminalResultView | None


class TableParRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tournament_seed: int = Field(default=42, ge=0, le=_MAX_INT32)
    board_number: int = Field(default=1, ge=1, le=_MAX_BOARD_NUMBER)

    @field_validator("tournament_seed", "board_number", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean value is not valid for integer field")
        return value


class TableParResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tournament_seed: int
    board_number: int
    dealer: SeatName
    ns_vulnerable: bool
    ew_vulnerable: bool
    par_ns_score: int
    par_contract: str
    dd_tricks: dict[SeatName, dict[Literal["C", "D", "H", "S", "NT"], int]]


class TableClaimRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tournament_seed: int = Field(default=42, ge=0, le=_MAX_INT32)
    board_number: int = Field(default=1, ge=1, le=_MAX_BOARD_NUMBER)
    action_history: list[StrictToken] = Field(default_factory=list)
    claimer_seat: SeatName = "SOUTH"
    claimed_tricks: int | None = Field(default=None, ge=0, le=13)

    @field_validator("claimer_seat", mode="before")
    @classmethod
    def _normalize_claimer_seat(cls, value: Any) -> Any:
        if type(value) is Seat:
            return value.name
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("tournament_seed", "board_number", "claimed_tricks", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean value is not valid for integer field")
        return value

    @model_validator(mode="after")
    def _validate_action_tokens(self) -> TableClaimRequest:
        for tok in self.action_history:
            parse_action_token(tok)
        return self


class TableClaimResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accepted: bool
    claimed_remaining: int | None
    max_claimable_remaining: int
    remaining_tricks: int
    all_remaining_guaranteed: bool
    reason: str
    terminal_result: TerminalResultView | None
    initial_hands: dict[SeatName, list[str]] | None
    remaining_hands: dict[SeatName, list[str]] | None


class InviteAuthRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: StrictStr


class MatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    boards: int = Field(default=2, ge=1, le=32)
    seed: int = Field(default=42, ge=0, le=_MAX_INT32)
    dds_worlds: int | None = Field(default=None, ge=1, le=64)
    double_dummy: StrictBool = False
    opponent: Literal["baseline", "tenace"] = "baseline"
    team_a_profile: ModelProfile | None = None
    team_b_profile: ModelProfile | None = None
    team_a_system: StrictStr | None = None
    team_b_system: StrictStr | None = None

    @field_validator("boards", "seed", "dds_worlds", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean value is not valid for integer field")
        return value

    @model_validator(mode="after")
    def _validate_opponent_profile(self) -> MatchRequest:
        if self.opponent != "tenace" and self.team_b_profile is not None:
            raise ValueError("team_b_profile is only allowed when opponent='tenace'")
        if self.opponent != "tenace" and self.team_b_system is not None:
            raise ValueError("team_b_system is only allowed when opponent='tenace'")
        if self.team_a_system is not None:
            self.team_a_system = validate_skill_slug(self.team_a_system)
        if self.team_b_system is not None:
            self.team_b_system = validate_skill_slug(self.team_b_system)
        return self


class SkillListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_system: str
    skills: list[BiddingSkillMeta]


class SkillDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    version: str
    description: str
    nt_range: str | None = None
    slam_control: str | None = None
    opening_style: str | None = None
    is_builtin: bool
    summary_rules: str
    detailed_rules: str


class MatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    team_a_name: str
    team_b_name: str
    team_a_profile: str
    team_b_profile: str | None
    summary: MatchSummary
    report: str


@dataclass(frozen=True)
class _AuctionTrace:
    calls: list[AuctionCallView]
    finished: bool
    passed_out: bool
    declarer: Seat | None
    dummy: Seat | None
    trump_denom: int | None
    contract_view: ContractView | None


def _trace_auction(
    dealer: int,
    auction_actions: list[int],
) -> _AuctionTrace:
    bidder = dealer
    calls: list[AuctionCallView] = []
    last_contract_bid: int | None = None
    last_bidder: int | None = None
    doubled_state: Literal["undoubled", "doubled", "redoubled"] = "undoubled"
    trailing_passes = 0
    first_denom_bidder: dict[tuple[int, int], int] = {}
    finished = False
    passed_out = False

    for idx, call in enumerate(auction_actions):
        if finished:
            raise ValueError(
                f"Auction action {action_label(call)} at index {idx} occurred after auction ended"
            )
        if call == PASS_ACTION:
            trailing_passes += 1
            if last_contract_bid is None and trailing_passes == 4:
                finished = True
                passed_out = True
            elif last_contract_bid is not None and trailing_passes == 3:
                finished = True
        elif call == DBL_ACTION:
            if (
                last_contract_bid is None
                or last_bidder is None
                or doubled_state != "undoubled"
                or (bidder & 1) == (last_bidder & 1)
            ):
                raise ValueError(
                    f"Illegal Dbl by {Seat(bidder).name} at auction index {idx}"
                )
            doubled_state = "doubled"
            trailing_passes = 0
        elif call == RDBL_ACTION:
            if (
                last_contract_bid is None
                or last_bidder is None
                or doubled_state != "doubled"
                or (bidder & 1) != (last_bidder & 1)
            ):
                raise ValueError(
                    f"Illegal RDbl by {Seat(bidder).name} at auction index {idx}"
                )
            doubled_state = "redoubled"
            trailing_passes = 0
        elif FIRST_CONTRACT_BID_ACTION <= call <= MAX_ACTION:
            if last_contract_bid is not None and call <= last_contract_bid:
                raise ValueError(
                    f"Insufficient contract bid {action_label(call)} after "
                    f"{action_label(last_contract_bid)} at auction index {idx}"
                )
            denom = (call - FIRST_CONTRACT_BID_ACTION) % 5
            key = (bidder & 1, denom)
            if key not in first_denom_bidder:
                first_denom_bidder[key] = bidder
            last_contract_bid = call
            last_bidder = bidder
            doubled_state = "undoubled"
            trailing_passes = 0
        else:
            raise ValueError(f"Invalid auction action ID: {call}")

        calls.append(
            AuctionCallView(
                seat=Seat(bidder).name,  # type: ignore[arg-type]
                label=action_label(call),
                action_id=call,
            )
        )
        bidder = (bidder + 1) % 4

    if not finished:
        return _AuctionTrace(
            calls=calls,
            finished=False,
            passed_out=False,
            declarer=None,
            dummy=None,
            trump_denom=None,
            contract_view=None,
        )

    if passed_out:
        return _AuctionTrace(
            calls=calls,
            finished=True,
            passed_out=True,
            declarer=None,
            dummy=None,
            trump_denom=None,
            contract_view=ContractView(
                level=None,
                trump=None,
                doubled="",
                declarer=None,
                dummy=None,
                formatted="Passed Out",
            ),
        )

    assert last_contract_bid is not None and last_bidder is not None
    offset = last_contract_bid - FIRST_CONTRACT_BID_ACTION
    contract_level = 1 + offset // 5
    trump_denom = offset % 5
    trump_str = DENOMINATION_CHARS[trump_denom]
    declarer_seat = Seat(first_denom_bidder[(last_bidder & 1, trump_denom)])
    dummy_seat = declarer_seat.partner
    doubled_suffix: Literal["", "X", "XX"] = (
        "XX"
        if doubled_state == "redoubled"
        else "X"
        if doubled_state == "doubled"
        else ""
    )
    contract_view = ContractView(
        level=contract_level,
        trump=trump_str,  # type: ignore[arg-type]
        doubled=doubled_suffix,
        declarer=declarer_seat.name,  # type: ignore[arg-type]
        dummy=dummy_seat.name,  # type: ignore[arg-type]
        formatted=f"{contract_level}{trump_str}{doubled_suffix} by {declarer_seat.name}",
    )
    return _AuctionTrace(
        calls=calls,
        finished=True,
        passed_out=False,
        declarer=declarer_seat,
        dummy=dummy_seat,
        trump_denom=trump_denom,
        contract_view=contract_view,
    )


def _resolve_auction(
    dealer: int,
    auction_actions: list[int],
) -> tuple[bool, bool, int | None, int | None]:
    trace = _trace_auction(dealer, auction_actions)
    return (
        trace.finished,
        trace.passed_out,
        int(trace.declarer) if trace.declarer is not None else None,
        trace.trump_denom,
    )


def _build_imperfect_info_dealt_state(
    *,
    observer: Seat,
    board_number: int,
    own_cards: list[int],
    dummy_cards: list[int] | None,
    actions: list[int],
    seed: int,
) -> pyspiel.State:
    dealer, dealer_vul, non_dealer_vul = wbf_board_params(board_number)

    seen_play = False
    auction_actions: list[int] = []
    play_actions: list[int] = []
    for idx, act in enumerate(actions):
        if act >= BIDDING_ACTION_BASE:
            if seen_play:
                raise ValueError(
                    f"Bidding action {action_label(act)} at index {idx} cannot appear after card play started"
                )
            auction_actions.append(act)
        else:
            seen_play = True
            play_actions.append(act)

    finished, passed_out, declarer, trump_denom = _resolve_auction(
        dealer, auction_actions
    )
    if passed_out:
        raise ValueError("Cannot step on a terminal passed-out board")

    rng = random.Random(seed)
    own_set = set(own_cards)
    hands: dict[int, list[int]] = {int(observer): sorted(own_cards)}

    if not play_actions:
        if dummy_cards is not None:
            raise ValueError(
                "dummy_hand must not be provided before the opening lead is played"
            )
        unseen = [c for c in range(NUM_CARDS) if c not in own_set]
        rng.shuffle(unseen)
        other_seats = [p for p in range(4) if p != int(observer)]
        for offset, seat_idx in enumerate(other_seats):
            hands[seat_idx] = sorted(unseen[offset * 13 : (offset + 1) * 13])
    else:
        if not finished or declarer is None:
            raise ValueError(
                "Card play actions provided before auction completed with a contract"
            )
        dummy = (declarer + 2) % 4
        if int(observer) == dummy:
            raise ValueError(
                f"Dummy seat {Seat(dummy).name} never acts directly; "
                f"submit declarer {Seat(declarer).name} when playing from dummy"
            )
        if dummy_cards is None:
            raise ValueError(
                "dummy_hand is required once the opening lead has been played"
            )
        if len(play_actions) >= NUM_CARDS:
            raise ValueError("Cannot step on a terminal board")

        dummy_set = set(dummy_cards)
        hands[dummy] = sorted(dummy_cards)

        hidden_seats = [p for p in range(4) if p not in (int(observer), dummy)]
        h1, h2 = hidden_seats
        hidden_pool = set(range(NUM_CARDS)) - own_set - dummy_set

        remaining_known: dict[int, set[int]] = {
            int(observer): set(own_set),
            dummy: set(dummy_set),
        }
        must_hold: dict[int, set[int]] = {h1: set(), h2: set()}
        forbidden_suits: dict[int, set[Suit]] = {h1: set(), h2: set()}
        played_so_far: set[int] = set()

        leader = (declarer + 1) % 4
        for trick_start in range(0, len(play_actions), 4):
            trick_cards = play_actions[trick_start : trick_start + 4]
            led_suit = card_suit(trick_cards[0])
            trick_plays: list[tuple[Seat, int]] = []
            for offset, card in enumerate(trick_cards):
                hand_seat = (leader + offset) % 4
                if card in played_so_far:
                    raise ValueError(
                        f"Duplicate played card {action_label(card)} in action_history"
                    )
                played_so_far.add(card)
                c_suit = card_suit(card)

                if hand_seat in remaining_known:
                    if card not in remaining_known[hand_seat]:
                        raise ValueError(
                            f"Card {action_label(card)} played by {Seat(hand_seat).name} "
                            "is not present in that seat's hand"
                        )
                    if offset > 0 and c_suit != led_suit and any(
                        card_suit(rem) == led_suit for rem in remaining_known[hand_seat]
                    ):
                        raise ValueError(
                            f"Illegal revoke by {Seat(hand_seat).name}: failed to follow "
                            f"{led_suit.name} when playing {action_label(card)}"
                        )
                    remaining_known[hand_seat].remove(card)
                else:
                    if card not in hidden_pool:
                        raise ValueError(
                            f"Card {action_label(card)} played by {Seat(hand_seat).name} "
                            "conflicts with own_hand or dummy_hand"
                        )
                    if c_suit in forbidden_suits[hand_seat]:
                        raise ValueError(
                            f"Illegal revoke by {Seat(hand_seat).name}: played {action_label(card)} "
                            f"after showing out of {c_suit.name}"
                        )
                    must_hold[hand_seat].add(card)
                    if offset > 0 and c_suit != led_suit:
                        forbidden_suits[hand_seat].add(led_suit)

                trick_plays.append((Seat(hand_seat), card))

            if len(trick_plays) == 4:
                leader = int(trick_winner(trick_plays, trump_denom))

        if len(must_hold[h1]) > 13 or len(must_hold[h2]) > 13:
            raise ValueError("Hidden seat played more than 13 cards in action_history")

        unplayed_hidden = sorted(hidden_pool - must_hold[h1] - must_hold[h2])
        forced_h1: list[int] = []
        forced_h2: list[int] = []
        free_cards: list[int] = []

        for card in unplayed_hidden:
            suit = card_suit(card)
            forbid_1 = suit in forbidden_suits[h1]
            forbid_2 = suit in forbidden_suits[h2]
            if forbid_1 and forbid_2:
                raise ValueError(
                    f"Inconsistent action_history: unplayed card {action_label(card)} remains "
                    f"in {suit.name} after both hidden seats showed out"
                )
            if forbid_1:
                forced_h2.append(card)
            elif forbid_2:
                forced_h1.append(card)
            else:
                free_cards.append(card)

        need_h1 = 13 - len(must_hold[h1])
        need_h2 = 13 - len(must_hold[h2])
        if len(forced_h1) > need_h1 or len(forced_h2) > need_h2:
            raise ValueError(
                "Inconsistent action_history: hidden-seat showout constraints exceed 13-card capacity"
            )

        rng.shuffle(free_cards)
        take_h1 = need_h1 - len(forced_h1)
        hands[h1] = sorted([*must_hold[h1], *forced_h1, *free_cards[:take_h1]])
        hands[h2] = sorted([*must_hold[h2], *forced_h2, *free_cards[take_h1:]])

    board_game = pyspiel.load_game(
        "bridge",
        {
            "dealer": dealer,
            "dealer_vul": dealer_vul,
            "non_dealer_vul": non_dealer_vul,
            "use_double_dummy_result": False,
        },
    )
    board_state = board_game.new_initial_state()
    for round_idx in range(13):
        for player_idx in range(4):
            board_state.apply_action(hands[player_idx][round_idx])
    return board_state


def reconstruct_step_state(
    req: StepRequest,
) -> tuple[pyspiel.State, dict[Seat, set[Suit]] | None, bool]:
    """Reconstruct the OpenSpiel state and `prior_strategy` tracking state for `StepRequest`."""
    observer = Seat[req.seat]
    actions = [parse_action_token(tok) for tok in req.action_history]

    if req.tournament_seed is not None:
        runner = DuplicateMatchRunner(
            tournament_seed=req.tournament_seed,
            use_double_dummy_result=False,
        )
        board_state = runner._new_dealt_board_state(req.board_number)
    else:
        assert req.own_hand is not None
        own_cards = [parse_card_token(tok) for tok in req.own_hand]
        dummy_cards = (
            [parse_card_token(tok) for tok in req.dummy_hand]
            if req.dummy_hand is not None
            else None
        )
        board_state = _build_imperfect_info_dealt_state(
            observer=observer,
            board_number=req.board_number,
            own_cards=own_cards,
            dummy_cards=dummy_cards,
            actions=actions,
            seed=req.seed,
        )

    tracker = RuleFactTracker()
    last_decision_voids: dict[Seat, set[Suit]] | None = None
    had_pre_lead_play_decision = False
    had_post_lead_play_decision = False
    played_cards_so_far: set[int] = set()

    for step_idx, action in enumerate(actions):
        if board_state.is_terminal():
            raise ValueError(
                f"Board reached terminal state before action index {step_idx} ({action_label(action)})"
            )
        legal = board_state.legal_actions()
        if action not in legal:
            acting_name = Seat(board_state.current_player()).name
            raise ValueError(
                f"Illegal action {action_label(action)} ({action}) at history index "
                f"{step_idx} for seat {acting_name}"
            )
        if req.prior_strategy is not None and board_state.current_player() == int(observer):
            candidates = collapse_equivalent_actions(
                legal,
                played_cards=played_cards_so_far,
            )
            if len(candidates) > 1:
                snapshot = tracker.extract_facts(board_state, observer)
                last_decision_voids = {
                    seat_k: set(voids) for seat_k, voids in snapshot.known_voids.items()
                }
                if snapshot.phase == "play":
                    if snapshot.dummy_seat is not None:
                        had_post_lead_play_decision = True
                    else:
                        had_pre_lead_play_decision = True

        board_state.apply_action(action)
        if action < BIDDING_ACTION_BASE:
            played_cards_so_far.add(action)

    if board_state.is_terminal():
        raise ValueError("Cannot step on a terminal board")

    current_player = board_state.current_player()
    if current_player != int(observer):
        raise ValueError(
            f"Expected turn for seat {observer.name}, but current player is {Seat(current_player).name}"
        )

    if req.prior_strategy is None:
        return board_state, None, False

    if board_state.current_phase() == 1 and req.prior_strategy.phase == "play":
        raise ValueError(
            "prior_strategy with phase='play' cannot be used during the auction phase"
        )

    if req.prior_strategy.phase == "play":
        if had_post_lead_play_decision:
            return board_state, last_decision_voids, True
        if had_pre_lead_play_decision:
            return board_state, last_decision_voids, False
        dummy_visible = board_state.current_phase() == 2 and len(played_cards_so_far) >= 1
        return board_state, {seat_k: set() for seat_k in Seat}, dummy_visible

    prev_voids = (
        last_decision_voids
        if last_decision_voids is not None
        else {seat_k: set() for seat_k in Seat}
    )
    return board_state, prev_voids, False


def _sort_bridge_hand(card_ids: Iterable[int]) -> list[int]:
    """Sort card IDs in standard Bridge display order: Spades -> Hearts -> Diamonds -> Clubs, A -> 2."""
    return sorted(card_ids, key=lambda cid: (-int(card_suit(cid)), -card_rank(cid)))


def compute_table_state(req: TableStateRequest) -> TableStateResponse:
    """Compute ground-truth OpenSpiel Bridge table state with strict imperfect-information visibility."""
    runner = DuplicateMatchRunner(
        tournament_seed=req.tournament_seed,
        use_double_dummy_result=False,
    )
    board_state = runner._new_dealt_board_state(req.board_number)

    dealer_idx, dealer_vul, non_dealer_vul = wbf_board_params(req.board_number)
    dealer_seat = Seat(dealer_idx)
    dealer_is_ew = (dealer_idx & 1) == 1
    ns_vulnerable = non_dealer_vul if dealer_is_ew else dealer_vul
    ew_vulnerable = dealer_vul if dealer_is_ew else non_dealer_vul

    initial_dealt_ids: dict[Seat, list[int]] = {s: [] for s in Seat}
    for idx, entry in enumerate(board_state.full_history()[:NUM_CARDS]):
        initial_dealt_ids[Seat(idx % 4)].append(entry.action)

    remaining_ids: dict[Seat, set[int]] = {
        s: set(initial_dealt_ids[s]) for s in Seat
    }

    auction_actions: list[int] = []
    auction_trace: _AuctionTrace | None = None

    trick_leader: Seat | None = None
    current_trick_plays: list[tuple[Seat, int]] = []
    completed_tricks: list[CompletedTrickView] = []
    ns_tricks = 0
    ew_tricks = 0
    total_play_actions = 0

    for step_idx, raw_tok in enumerate(req.action_history):
        act = parse_action_token(raw_tok)
        if board_state.is_terminal():
            raise ValueError(
                f"Board reached terminal state before action index {step_idx} ({action_label(act)})"
            )
        legal = board_state.legal_actions()
        if act not in legal:
            acting_name = Seat(board_state.current_player()).name
            raise ValueError(
                f"Illegal action {action_label(act)} ({act}) at history index "
                f"{step_idx} for seat {acting_name}"
            )

        if board_state.current_phase() == 1:
            auction_actions.append(act)
            board_state.apply_action(act)

            if board_state.current_phase() == 2 and auction_trace is None:
                auction_trace = _trace_auction(dealer_idx, auction_actions)
                assert auction_trace.declarer is not None
                trick_leader = Seat((int(auction_trace.declarer) + 1) % 4)
        else:
            assert trick_leader is not None and auction_trace is not None
            hand_seat = Seat((int(trick_leader) + len(current_trick_plays)) % 4)
            if act not in remaining_ids[hand_seat]:
                raise ValueError(
                    f"Card {action_label(act)} played at history index {step_idx} "
                    f"is not in {hand_seat.name}'s hand"
                )
            remaining_ids[hand_seat].remove(act)
            current_trick_plays.append((hand_seat, act))
            total_play_actions += 1
            board_state.apply_action(act)

            if len(current_trick_plays) == 4:
                winner = trick_winner(current_trick_plays, auction_trace.trump_denom)
                if winner in (Seat.NORTH, Seat.SOUTH):
                    ns_tricks += 1
                else:
                    ew_tricks += 1
                completed_tricks.append(
                    CompletedTrickView(
                        trick_number=len(completed_tricks) + 1,
                        leader=trick_leader.name,  # type: ignore[arg-type]
                        winner=winner.name,  # type: ignore[arg-type]
                        cards=[
                            TrickCardView(
                                seat=seat_p.name,  # type: ignore[arg-type]
                                card=action_label(card_c),
                                action_id=card_c,
                            )
                            for seat_p, card_c in current_trick_plays
                        ],
                    )
                )
                trick_leader = winner
                current_trick_plays = []

    if auction_trace is None:
        auction_trace = _trace_auction(dealer_idx, auction_actions)

    contract_view = auction_trace.contract_view
    dummy_seat = auction_trace.dummy

    if board_state.is_terminal():
        phase: Literal["auction", "play", "terminal"] = "terminal"
        show_all = True
        current_player: SeatName | None = None
        acting_hand: SeatName | None = None
        legal_actions_view: list[LegalActionView] = []
        assert contract_view is not None
        returns = board_state.returns()
        terminal_result: TerminalResultView | None = TerminalResultView(
            ns_score=round(returns[0]),
            ew_score=round(returns[1]),
            contract=contract_view.formatted,
            ns_tricks=ns_tricks,
            ew_tricks=ew_tricks,
        )
    elif board_state.current_phase() == 1:
        phase = "auction"
        show_all = req.reveal_all
        current_player = Seat(board_state.current_player()).name  # type: ignore[assignment]
        acting_hand = current_player
        legal_actions_view = [
            LegalActionView(action_id=a, label=action_label(a))
            for a in board_state.legal_actions()
        ]
        terminal_result = None
    else:
        assert trick_leader is not None
        phase = "play"
        show_all = req.reveal_all
        current_player = Seat(board_state.current_player()).name  # type: ignore[assignment]
        acting_hand = Seat(
            (int(trick_leader) + len(current_trick_plays)) % 4
        ).name  # type: ignore[assignment]
        legal_actions_view = (
            [
                LegalActionView(action_id=a, label=action_label(a))
                for a in board_state.legal_actions()
            ]
            if (show_all or current_player == req.viewer_seat)
            else []
        )
        terminal_result = None

    viewer = Seat[req.viewer_seat]
    visible_seats: set[Seat] = set(Seat) if show_all else {viewer}
    if dummy_seat is not None and total_play_actions >= 1:
        visible_seats.add(dummy_seat)

    hands: dict[SeatName, list[str] | None] = {}
    hand_hcp_map: dict[SeatName, int | None] = {}
    remaining_counts: dict[SeatName, int] = {}
    for seat_item in Seat:
        s_name: SeatName = seat_item.name  # type: ignore[assignment]
        remaining_counts[s_name] = len(remaining_ids[seat_item])
        if seat_item in visible_seats:
            hands[s_name] = [
                action_label(cid) for cid in _sort_bridge_hand(remaining_ids[seat_item])
            ]
            hand_hcp_map[s_name] = hand_hcp(initial_dealt_ids[seat_item])
        else:
            hands[s_name] = None
            hand_hcp_map[s_name] = None

    initial_hands: dict[SeatName, list[str]] | None = (
        {
            seat_item.name: [  # type: ignore[misc]
                action_label(cid) for cid in _sort_bridge_hand(initial_dealt_ids[seat_item])
            ]
            for seat_item in Seat
        }
        if show_all
        else None
    )

    current_trick_view = [
        TrickCardView(
            seat=seat_p.name,  # type: ignore[arg-type]
            card=action_label(card_c),
            action_id=card_c,
        )
        for seat_p, card_c in current_trick_plays
    ]

    return TableStateResponse(
        tournament_seed=req.tournament_seed,
        board_number=req.board_number,
        dealer=dealer_seat.name,  # type: ignore[arg-type]
        ns_vulnerable=ns_vulnerable,
        ew_vulnerable=ew_vulnerable,
        phase=phase,
        viewer_seat=req.viewer_seat,
        reveal_all=req.reveal_all,
        current_player=current_player,
        acting_hand=acting_hand,
        hands=hands,
        hand_hcp=hand_hcp_map,
        remaining_counts=remaining_counts,
        initial_hands=initial_hands,
        auction_calls=auction_trace.calls,
        contract=contract_view,
        ns_tricks=ns_tricks,
        ew_tricks=ew_tricks,
        current_trick=current_trick_view,
        completed_tricks=completed_tricks,
        legal_actions=legal_actions_view,
        terminal_result=terminal_result,
    )


_DENOM_KEYS: tuple[Literal["C", "D", "H", "S", "NT"], ...] = (
    "C",
    "D",
    "H",
    "S",
    "NT",
)
_SEAT_SHORT = ("N", "E", "S", "W")
_INVITE_COOKIE_NAME = "tenace_invite"
_UNSET: Any = object()


def _invite_cookie_token(secret: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        b"tenace-web-invite-v1",
        hashlib.sha256,
    ).hexdigest()


def _is_invite_exempt_path(path: str) -> bool:
    if _is_seat_api_path(path):
        return True
    if path.startswith("/static/"):
        return True
    return path in (
        "/",
        "/mobile",
        "/admin",
        "/manifest.webmanifest",
        "/sw.js",
        "/health",
        "/healthz",
        "/v1/auth/status",
        "/v1/auth/invite",
        "/v1/admin/config",
    )


def compute_table_claim(req: TableClaimRequest) -> TableClaimResponse:
    """Verify a declarer/defender trick claim via exact C++ double-dummy solving."""
    runner = DuplicateMatchRunner(
        tournament_seed=req.tournament_seed,
        use_double_dummy_result=False,
    )
    board_state = runner._new_dealt_board_state(req.board_number)
    dealer_idx, dealer_vul, non_dealer_vul = wbf_board_params(req.board_number)
    dealer_is_ew = (dealer_idx & 1) == 1
    ns_vulnerable = non_dealer_vul if dealer_is_ew else dealer_vul
    ew_vulnerable = dealer_vul if dealer_is_ew else non_dealer_vul

    initial_dealt_ids: dict[Seat, list[int]] = {s: [] for s in Seat}
    for idx, entry in enumerate(board_state.full_history()[:NUM_CARDS]):
        initial_dealt_ids[Seat(idx % 4)].append(entry.action)
    remaining_ids: dict[Seat, set[int]] = {s: set(initial_dealt_ids[s]) for s in Seat}

    auction_actions: list[int] = []
    auction_trace: _AuctionTrace | None = None
    trick_leader: Seat | None = None
    current_trick_plays: list[tuple[Seat, int]] = []
    ns_tricks = 0
    ew_tricks = 0

    for step_idx, raw_tok in enumerate(req.action_history):
        act = parse_action_token(raw_tok)
        if board_state.is_terminal():
            raise ValueError(f"Board already terminal before action index {step_idx}")
        if act not in board_state.legal_actions():
            raise ValueError(f"Illegal action {action_label(act)} at history index {step_idx}")
        if board_state.current_phase() == 1:
            auction_actions.append(act)
            board_state.apply_action(act)
            if board_state.current_phase() == 2 and auction_trace is None:
                auction_trace = _trace_auction(dealer_idx, auction_actions)
                assert auction_trace.declarer is not None
                trick_leader = Seat((int(auction_trace.declarer) + 1) % 4)
        else:
            assert trick_leader is not None and auction_trace is not None
            hand_seat = Seat((int(trick_leader) + len(current_trick_plays)) % 4)
            remaining_ids[hand_seat].remove(act)
            current_trick_plays.append((hand_seat, act))
            board_state.apply_action(act)
            if len(current_trick_plays) == 4:
                winner = trick_winner(current_trick_plays, auction_trace.trump_denom)
                if winner in (Seat.NORTH, Seat.SOUTH):
                    ns_tricks += 1
                else:
                    ew_tricks += 1
                trick_leader = winner
                current_trick_plays = []

    if board_state.is_terminal() or board_state.current_phase() != 2 or auction_trace is None:
        raise ValueError("Claims are only valid during active play phase")
    assert auction_trace.contract_view is not None
    assert auction_trace.declarer is not None
    assert auction_trace.contract_view.level is not None
    assert auction_trace.contract_view.trump is not None

    claimer = Seat[req.claimer_seat]
    solved = solve_exact_remaining_tricks(board_state, claimer)
    if solved is None:
        raise ValueError("Double-dummy solver unavailable for claim verification")
    max_rem, remaining_tricks = solved
    all_guaranteed = remaining_tricks > 0 and max_rem == remaining_tricks

    if req.claimed_tricks is None:
        return TableClaimResponse(
            accepted=False,
            claimed_remaining=None,
            max_claimable_remaining=max_rem,
            remaining_tricks=remaining_tricks,
            all_remaining_guaranteed=all_guaranteed,
            reason=(
                f"All {remaining_tricks} remaining trick(s) are guaranteed double-dummy."
                if all_guaranteed
                else f"Up to {max_rem} of {remaining_tricks} remaining trick(s) are guaranteed."
            ),
            terminal_result=None,
            initial_hands=None,
            remaining_hands=None,
        )

    if req.claimed_tricks > remaining_tricks:
        raise ValueError(
            f"Cannot claim {req.claimed_tricks} tricks when only {remaining_tricks} remain"
        )

    if req.claimed_tricks > max_rem:
        opp_min = remaining_tricks - max_rem
        return TableClaimResponse(
            accepted=False,
            claimed_remaining=req.claimed_tricks,
            max_claimable_remaining=max_rem,
            remaining_tricks=remaining_tricks,
            all_remaining_guaranteed=all_guaranteed,
            reason=(
                f"Opponents can win at least {opp_min} trick(s); "
                f"maximum valid claim is {max_rem} of {remaining_tricks}."
            ),
            terminal_result=None,
            initial_hands=None,
            remaining_hands=None,
        )

    claimer_is_ns = claimer in (Seat.NORTH, Seat.SOUTH)
    if claimer_is_ns:
        final_ns_tricks = ns_tricks + req.claimed_tricks
        final_ew_tricks = 13 - final_ns_tricks
    else:
        final_ew_tricks = ew_tricks + req.claimed_tricks
        final_ns_tricks = 13 - final_ew_tricks

    cv = auction_trace.contract_view
    decl_is_ns = auction_trace.declarer in (Seat.NORTH, Seat.SOUTH)
    decl_total = final_ns_tricks if decl_is_ns else final_ew_tricks
    decl_vul = ns_vulnerable if decl_is_ns else ew_vulnerable
    denom_int = _DENOM_KEYS.index(cv.trump)
    doubled_int = 0 if cv.doubled == "" else (1 if cv.doubled == "X" else 2)
    decl_score = score_bridge_contract(cv.level, denom_int, doubled_int, decl_vul, decl_total)
    ns_score = decl_score if decl_is_ns else -decl_score
    ew_score = -ns_score

    initial_hands: dict[SeatName, list[str]] = {
        s.name: [action_label(cid) for cid in _sort_bridge_hand(initial_dealt_ids[s])]  # type: ignore[misc]
        for s in Seat
    }
    remaining_hands: dict[SeatName, list[str]] = {
        s.name: [action_label(cid) for cid in _sort_bridge_hand(remaining_ids[s])]  # type: ignore[misc]
        for s in Seat
    }
    return TableClaimResponse(
        accepted=True,
        claimed_remaining=req.claimed_tricks,
        max_claimable_remaining=max_rem,
        remaining_tricks=remaining_tricks,
        all_remaining_guaranteed=all_guaranteed,
        reason=f"Claim accepted ({req.claimed_tricks} of {remaining_tricks} remaining tricks).",
        terminal_result=TerminalResultView(
            ns_score=ns_score,
            ew_score=ew_score,
            contract=cv.formatted,
            ns_tricks=final_ns_tricks,
            ew_tricks=final_ew_tricks,
        ),
        initial_hands=initial_hands,
        remaining_hands=remaining_hands,
    )


def compute_table_par(req: TableParRequest) -> TableParResponse:
    """Compute exact Double-Dummy makeable tricks and WBF minimax Par for a dealt board."""
    runner = DuplicateMatchRunner(tournament_seed=req.tournament_seed)
    state = runner._new_dealt_board_state(req.board_number)
    dealer, dealer_vul, non_dealer_vul = wbf_board_params(req.board_number)
    dealer_seat = Seat(dealer)
    ns_vul = dealer_vul if dealer in (0, 2) else non_dealer_vul
    ew_vul = non_dealer_vul if dealer in (0, 2) else dealer_vul

    # OpenSpiel contract index layout (421 total):
    #   0 = Passed Out
    #   1 + bid_idx * 12 + declarer * 3 + doubled
    #   where bid_idx in 0..34 ((level - 1) * 5 + denom), declarer in 0..3 (N,E,S,W),
    #   doubled in 0..2 (undoubled, X, XX). Scores are from NS (player 0) perspective.
    scores = state.score_for_contracts(0, list(range(421)))

    def _contract_idx(bid_idx: int, declarer: int, doubled: int) -> int:
        return 1 + bid_idx * 12 + declarer * 3 + doubled

    # 1. Derive exact makeable DD tricks (0..13) for every (seat, denom).
    dd_tricks: dict[SeatName, dict[Literal["C", "D", "H", "S", "NT"], int]] = {}
    for dec in range(4):
        is_ns = dec in (0, 2)
        vul = ns_vul if is_ns else ew_vul
        seat_map: dict[Literal["C", "D", "H", "S", "NT"], int] = {}
        for denom_idx, denom_key in enumerate(_DENOM_KEYS):
            max_made_level = 0
            for level in range(1, 8):
                bid_idx = (level - 1) * 5 + denom_idx
                sc = scores[_contract_idx(bid_idx, dec, 0)]
                made = (sc > 0) if is_ns else (sc < 0)
                if made:
                    max_made_level = level
                else:
                    break
            if max_made_level > 0:
                tricks = 6 + max_made_level
            else:
                # 1-level failed: recover exact tricks (0..6) from undoubled undertrick penalty.
                sc1 = scores[_contract_idx(denom_idx, dec, 0)]
                unit = 100 if vul else 50
                down = abs(sc1) // unit
                tricks = max(0, min(6, 7 - down))
            seat_map[denom_key] = int(tricks)
        dd_tricks[Seat(dec).name] = seat_map  # type: ignore[index]

    def _format_par_contract(
        bid_idx: int,
        dec: int,
        doubled: bool,
    ) -> str:
        level = 1 + bid_idx // 5
        denom_key = _DENOM_KEYS[bid_idx % 5]
        seat_short = _SEAT_SHORT[dec]
        tricks = dd_tricks[Seat(dec).name][denom_key]  # type: ignore[index]
        target = 6 + level
        if doubled:
            down = max(1, target - tricks)
            return f"{level}{denom_key}X-{down} by {seat_short}"
        # Canonical WBF/DDS Par label: show exact level for partscore/slam,
        # or game level (+overtricks) when making game with overtricks.
        make_level = max(level, tricks - 6)
        game_level = 3 if denom_key == "NT" else 4 if denom_key in ("H", "S") else 5
        if make_level >= 6 or make_level <= game_level:
            return f"{make_level}{denom_key} by {seat_short}"
        disp_level = max(level, game_level)
        over = tricks - (6 + disp_level)
        over_str = f"+{over}" if over > 0 else ""
        return f"{disp_level}{denom_key}{over_str} by {seat_short}"

    # 2. Compute exact dealer-aware WBF minimax Double-Dummy Par via backward induction.
    # For each (bid_idx, side), side selects the better declarer and defenders double iff failing.
    val_ns: list[tuple[int, str]] = []
    val_ew: list[tuple[int, str]] = []
    for bid_idx in range(35):
        best_ns_score = -10**9
        best_ns_label = ""
        for dec in (0, 2):
            s_u = int(scores[_contract_idx(bid_idx, dec, 0)])
            s_x = int(scores[_contract_idx(bid_idx, dec, 1)])
            eff = min(s_u, s_x)
            if eff > best_ns_score:
                best_ns_score = eff
                best_ns_label = _format_par_contract(bid_idx, dec, s_x < s_u)
        val_ns.append((best_ns_score, best_ns_label))

        best_ew_score = 10**9
        best_ew_label = ""
        for dec in (1, 3):
            s_u = int(scores[_contract_idx(bid_idx, dec, 0)])
            s_x = int(scores[_contract_idx(bid_idx, dec, 1)])
            eff = max(s_u, s_x)
            if eff < best_ew_score:
                best_ew_score = eff
                best_ew_label = _format_par_contract(bid_idx, dec, s_x > s_u)
        val_ew.append((best_ew_score, best_ew_label))

    # dp_ns[b] = (score, label) once NS holds bid b and EW chooses pass vs higher overbid.
    # dp_ew[b] = (score, label) once EW holds bid b and NS chooses pass vs higher overbid.
    dp_ns: list[tuple[int, str]] = [(0, "")] * 35
    dp_ew: list[tuple[int, str]] = [(0, "")] * 35
    for b in range(34, -1, -1):
        # EW minimizes NS score after NS bids b
        cur_sc, cur_lbl = val_ns[b]
        for b_next in range(b + 1, 35):
            if dp_ew[b_next][0] < cur_sc:
                cur_sc, cur_lbl = dp_ew[b_next]
        dp_ns[b] = (cur_sc, cur_lbl)

        # NS maximizes NS score after EW bids b
        cur_sc, cur_lbl = val_ew[b]
        for b_next in range(b + 1, 35):
            if dp_ns[b_next][0] > cur_sc:
                cur_sc, cur_lbl = dp_ns[b_next]
        dp_ew[b] = (cur_sc, cur_lbl)

    # Root decision: dealer's side opens any bid or passes to the other side.
    # Scanning b from 0..34 with strict improvement prefers the lowest contract on ties.
    best_ns_open = (0, "Passed Out")
    for b in range(35):
        if dp_ns[b][0] > best_ns_open[0]:
            best_ns_open = dp_ns[b]

    best_ew_open = (0, "Passed Out")
    for b in range(35):
        if dp_ew[b][0] < best_ew_open[0]:
            best_ew_open = dp_ew[b]

    if dealer in (0, 2):
        # NS acts first: pass hands opening choice to EW (value = best_ew_open), or open any b.
        par_score, par_contract = best_ew_open
        for b in range(35):
            if dp_ns[b][0] > par_score:
                par_score, par_contract = dp_ns[b]
    else:
        # EW acts first: pass hands opening choice to NS (value = best_ns_open), or open any b.
        par_score, par_contract = best_ns_open
        for b in range(35):
            if dp_ew[b][0] < par_score:
                par_score, par_contract = dp_ew[b]

    return TableParResponse(
        tournament_seed=req.tournament_seed,
        board_number=req.board_number,
        dealer=dealer_seat.name,  # type: ignore[arg-type]
        ns_vulnerable=ns_vul,
        ew_vulnerable=ew_vul,
        par_ns_score=int(par_score),
        par_contract=par_contract,
        dd_tricks=dd_tricks,
    )


class AdminConfigResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_profile: str
    dds_worlds: int
    default_system: str
    fast_auction: bool = False
    profile: dict[str, Any]
    admin_auth_required: bool


class AdminConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategist_model: StrictStr | None = None
    strategist_location: StrictStr | None = None
    strategist_thinking_level: ThinkingLevel | None = None
    evaluator_backend: Literal["decisions", "diffusion-gemma", "gemini"] | None = None
    evaluator_model: StrictStr | None = None
    evaluator_location: StrictStr | None = None
    evaluator_thinking_level: ThinkingLevel | None = None
    evaluator_endpoint_id: StrictStr | None = None
    decisions_auth: Literal["vertex", "api-key"] | None = None
    decisions_violation_threshold: float | None = None
    dds_worlds: int | None = Field(default=None, ge=1, le=256)
    default_system: StrictStr | None = None
    fast_auction: StrictBool | None = None

    @field_validator("strategist_thinking_level", "evaluator_thinking_level", mode="before")
    @classmethod
    def _normalize_thinking_levels(cls, value: Any, info: Any) -> ThinkingLevel | None:
        return normalize_thinking_level(value, field_name=info.field_name)

    @field_validator("dds_worlds", mode="before")
    @classmethod
    def _reject_bool_dds(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean value is not valid for dds_worlds")
        return value


def _profile_cache_key(profile: ModelProfile) -> tuple[Any, ...]:
    return (
        profile.mode,
        profile.project,
        profile.strategist_location,
        profile.strategist_model,
        profile.strategist_thinking_level,
        profile.evaluator_backend,
        profile.evaluator_location,
        profile.evaluator_model,
        profile.evaluator_thinking_level,
        profile.evaluator_endpoint_id,
        profile.decisions_auth,
        profile.decisions_violation_threshold,
    )


def _is_seat_api_path(path: str) -> bool:
    return path in ("/seat", "/seat/", "/bid", "/lead", "/play") or path.startswith("/seat/")


def create_app(
    default_profile: ModelProfile | None = None,
    default_dds_worlds: int | None = None,
    skill_registry: SkillRegistry | None = None,
    default_system: str | None = None,
    admin_token: str | None = None,
    seat_api_token: str | None = None,
    seat_api_only: bool | None = None,
    web_invite_code: str | None = _UNSET,
    fast_auction: bool | None = None,
    max_play_replans: int | None = None,
    l1_timeout_s: float | None = None,
    fallback_strategist_model: str | None = None,
    fallback_strategist_thinking_level: ThinkingLevel | None = None,
    play_strategist_model: str | None = None,
    play_strategist_thinking_level: ThinkingLevel | None = None,
) -> FastAPI:
    """Create the stateless FastAPI service for Tenace on Google Cloud Run."""
    initial_profile = (
        default_profile if default_profile is not None else default_profile_from_env()
    )
    resolved_registry = (
        skill_registry if skill_registry is not None else default_skill_registry()
    )
    raw_default_system = (
        default_system
        if default_system is not None
        else default_bidding_system_from_env()
    )
    initial_default_system = validate_skill_slug(raw_default_system)
    # Fail fast at startup if the configured default bidding system does not exist.
    resolved_registry.load(initial_default_system, allow_file_path=False)

    if default_dds_worlds is None:
        initial_dds_worlds = default_dds_worlds_from_env()
    else:
        if (
            isinstance(default_dds_worlds, bool)
            or not isinstance(default_dds_worlds, int)
            or default_dds_worlds < 1
        ):
            raise ValueError(
                f"default_dds_worlds must be an integer >= 1, got {default_dds_worlds!r}"
            )
        initial_dds_worlds = default_dds_worlds

    resolved_admin_token = (
        admin_token
        if admin_token is not None
        else _opt_env(os.environ, "TENACE_ADMIN_TOKEN")
    )
    resolved_seat_api_token = (
        seat_api_token
        if seat_api_token is not None
        else _opt_env(os.environ, "TENACE_SEAT_API_TOKEN")
    )
    if seat_api_only is not None:
        resolved_seat_api_only = bool(seat_api_only)
    else:
        raw_seat_only = _opt_env(os.environ, "TENACE_SEAT_API_ONLY")
        resolved_seat_api_only = (raw_seat_only or "").lower() in ("1", "true", "yes")

    if fast_auction is not None:
        resolved_fast_auction = bool(fast_auction)
    else:
        raw_fast_auc = _opt_env(os.environ, "TENACE_FAST_AUCTION")
        resolved_fast_auction = (raw_fast_auc or "").lower() in ("1", "true", "yes")

    if max_play_replans is not None:
        if (
            isinstance(max_play_replans, bool)
            or not isinstance(max_play_replans, int)
            or max_play_replans < 1
        ):
            raise ValueError(
                f"max_play_replans must be an integer >= 1, got {max_play_replans!r}"
            )
        resolved_max_play_replans = int(max_play_replans)
    else:
        resolved_max_play_replans = default_max_play_replans_from_env()

    resolved_l1_timeout_s = (
        float(l1_timeout_s)
        if l1_timeout_s is not None
        else default_l1_timeout_s_from_env()
    )
    if resolved_l1_timeout_s is not None and resolved_l1_timeout_s <= 0.0:
        raise ValueError(f"l1_timeout_s must be > 0, got {resolved_l1_timeout_s!r}")

    env_fb_model, env_fb_thinking = default_fallback_strategist_from_env()
    resolved_fallback_model = (
        fallback_strategist_model.strip()
        if isinstance(fallback_strategist_model, str) and fallback_strategist_model.strip()
        else env_fb_model
    )
    resolved_fallback_thinking: ThinkingLevel | None = (
        normalize_thinking_level(
            fallback_strategist_thinking_level,
            field_name="fallback_strategist_thinking_level",
        )
        if fallback_strategist_thinking_level is not None
        else (env_fb_thinking if resolved_fallback_model else None)
    )

    env_play_model, env_play_thinking = default_play_strategist_from_env()
    resolved_play_strat_model = (
        play_strategist_model.strip()
        if isinstance(play_strategist_model, str) and play_strategist_model.strip()
        else env_play_model
    )
    resolved_play_strat_thinking: ThinkingLevel | None = (
        normalize_thinking_level(
            play_strategist_thinking_level,
            field_name="play_strategist_thinking_level",
        )
        if play_strategist_thinking_level is not None
        else (env_play_thinking if resolved_play_strat_model else None)
    )

    if web_invite_code is _UNSET:
        resolved_web_invite_code = _opt_env(os.environ, "TENACE_WEB_INVITE_CODE")
    elif web_invite_code is None:
        resolved_web_invite_code = None
    else:
        stripped_invite = web_invite_code.strip()
        resolved_web_invite_code = stripped_invite if stripped_invite else None
    expected_invite_token = (
        _invite_cookie_token(resolved_web_invite_code)
        if resolved_web_invite_code
        else None
    )

    def _has_valid_invite_cookie(request: Request) -> bool:
        if not expected_invite_token:
            return True
        cookie_val = request.cookies.get(_INVITE_COOKIE_NAME) or ""
        return bool(cookie_val) and hmac.compare_digest(cookie_val, expected_invite_token)

    table_par_lock = threading.Lock()
    table_par_cache: OrderedDict[tuple[int, int], TableParResponse] = OrderedDict()
    max_table_par_entries = 256

    config_lock = threading.Lock()
    runtime_config: dict[str, Any] = {
        "profile": initial_profile,
        "dds_worlds": initial_dds_worlds,
        "default_system": initial_default_system,
        "fast_auction": resolved_fast_auction,
    }

    def get_runtime_config() -> tuple[ModelProfile, int, str]:
        with config_lock:
            return (
                runtime_config["profile"],
                runtime_config["dds_worlds"],
                runtime_config["default_system"],
            )

    def get_fast_auction() -> bool:
        with config_lock:
            return bool(runtime_config["fast_auction"])

    client_cache_lock = threading.Lock()
    client_cache: OrderedDict[
        tuple[Any, ...], tuple[StructuredModelClient, StructuredModelClient]
    ] = OrderedDict()
    play_client_cache: dict[tuple[Any, ...], StructuredModelClient] = {}

    # Fair-play per-(board, seat, own_hand) play-phase strategy cache for the
    # stateless Seat Robot API (/seat/play). Keyed strictly by public auction +
    # acting seat + acting seat's own hand so Tricks 2-13 reuse Trick 1's plan
    # and preserve `_play_strategist_calls` across stateless HTTP calls.
    seat_strategy_lock = threading.Lock()
    seat_strategy_cache: OrderedDict[tuple[Any, ...], tuple[StrategyState, int]] = (
        OrderedDict()
    )
    max_seat_strategies = 256

    # Fair-play exact-request determinism cache for /seat/bid, /seat/lead, /seat/play.
    # Guarantees 100% identical answers when the exact same position is replayed.
    seat_response_lock = threading.Lock()
    seat_response_cache: OrderedDict[tuple[Any, ...], StepResponse] = OrderedDict()
    max_seat_responses = 512

    def get_cached_clients(
        profile: ModelProfile,
        *,
        is_caller_override: bool,
    ) -> tuple[StructuredModelClient, StructuredModelClient]:
        key = _profile_cache_key(profile)
        with client_cache_lock:
            cached = client_cache.get(key)
            if cached is not None:
                client_cache.move_to_end(key)
                return cached
            try:
                strategist_client, evaluator_client = build_clients_for_profile(profile)
                if (
                    profile.mode == "vertex"
                    and isinstance(strategist_client, VertexGeminiClient)
                    and (
                        resolved_l1_timeout_s is not None
                        or resolved_fallback_model is not None
                    )
                ):
                    fb_client: StructuredModelClient | None = None
                    if resolved_fallback_model is not None and (
                        resolved_fallback_model != profile.strategist_model
                        or resolved_fallback_thinking != profile.strategist_thinking_level
                    ):
                        fb_timeout = (
                            max(resolved_l1_timeout_s, 15.0)
                            if resolved_l1_timeout_s is not None
                            else 20.0
                        )
                        fb_client = VertexGeminiClient(
                            project=profile.project,
                            location=profile.strategist_location,
                            model=resolved_fallback_model,
                            thinking_level=resolved_fallback_thinking,
                            request_timeout_s=fb_timeout,
                        )
                    strategist_client = VertexGeminiClient(
                        project=profile.project,
                        location=profile.strategist_location,
                        model=profile.strategist_model,
                        thinking_level=profile.strategist_thinking_level,
                        request_timeout_s=resolved_l1_timeout_s,
                        fallback_client=fb_client,
                    )
                built = (strategist_client, evaluator_client)
            except ValueError as exc:
                status_code = 422 if is_caller_override else 500
                raise HTTPException(status_code=status_code, detail=str(exc)) from exc
            client_cache[key] = built
            client_cache.move_to_end(key)
            while len(client_cache) > _MAX_CACHED_PROFILES:
                client_cache.popitem(last=False)
            return built

    def get_cached_play_strategist(
        profile: ModelProfile,
    ) -> StructuredModelClient | None:
        if profile.mode != "vertex" or resolved_play_strat_model is None:
            return None
        key = (
            profile.project,
            profile.strategist_location,
            resolved_play_strat_model,
            resolved_play_strat_thinking,
            resolved_l1_timeout_s,
        )
        with client_cache_lock:
            cached = play_client_cache.get(key)
            if cached is not None:
                return cached
            built_play = VertexGeminiClient(
                project=profile.project,
                location=profile.strategist_location,
                model=resolved_play_strat_model,
                thinking_level=resolved_play_strat_thinking,
                request_timeout_s=(
                    max(resolved_l1_timeout_s, 15.0)
                    if resolved_l1_timeout_s is not None
                    else 20.0
                ),
            )
            play_client_cache[key] = built_play
            return built_play

    app = FastAPI(
        title="Tenace Bridge Service",
        version=SERVICE_VERSION,
        description="Stateless 3-Layer Neuro-Symbolic Contract Bridge HTTP API.",
    )

    @app.middleware("http")
    async def seat_api_cors_and_auth_middleware(request: Request, call_next: Any) -> Response:
        path = request.url.path
        is_seat = _is_seat_api_path(path)

        if is_seat and request.method.upper() == "OPTIONS":
            return Response(
                status_code=204,
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Headers": "Authorization",
                    "Access-Control-Allow-Methods": "GET",
                },
            )

        if is_seat and resolved_seat_api_token:
            auth_header = request.headers.get("authorization") or ""
            parts = auth_header.strip().split(None, 1)
            if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
                return JSONResponse(
                    {"error": "Missing or invalid Authorization Bearer token"},
                    status_code=401,
                    headers={"Access-Control-Allow-Origin": "*"},
                )
            if not hmac.compare_digest(parts[1].strip(), resolved_seat_api_token):
                return JSONResponse(
                    {"error": "Invalid bearer token"},
                    status_code=403,
                    headers={"Access-Control-Allow-Origin": "*"},
                )

        if not is_seat and resolved_seat_api_only:
            if path not in ("/health", "/healthz", "/v1/admin/config"):
                return JSONResponse(
                    {"error": "Endpoint disabled in seat-API-only mode"},
                    status_code=403,
                    headers={"Access-Control-Allow-Origin": "*"},
                )

        if (
            resolved_web_invite_code
            and not _is_invite_exempt_path(path)
            and request.method.upper() != "OPTIONS"
            and not _has_valid_invite_cookie(request)
        ):
            return JSONResponse(
                {"error": "Invite passcode required"},
                status_code=401,
                headers={"Access-Control-Allow-Origin": "*"},
            )

        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception("Unhandled server error on %s", path)
            return JSONResponse(
                {"error": f"Internal server error: {exc}"},
                status_code=500,
                headers={"Access-Control-Allow-Origin": "*"},
            )
        response.headers["Access-Control-Allow-Origin"] = "*"
        return response

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index_page() -> FileResponse:
        return FileResponse(
            WEB_DIR / "index.html",
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/mobile", include_in_schema=False)
    async def mobile_page() -> FileResponse:
        return FileResponse(
            WEB_DIR / "mobile.html",
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/admin", include_in_schema=False)
    async def admin_page() -> FileResponse:
        return FileResponse(
            WEB_DIR / "admin.html",
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/manifest.webmanifest", include_in_schema=False)
    async def web_manifest() -> FileResponse:
        return FileResponse(
            WEB_DIR / "manifest.webmanifest",
            media_type="application/manifest+json",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/sw.js", include_in_schema=False)
    async def service_worker_js() -> FileResponse:
        return FileResponse(
            WEB_DIR / "sw.js",
            media_type="application/javascript; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Service-Worker-Allowed": "/",
            },
        )

    @app.get("/v1/auth/status")
    async def auth_status_endpoint(request: Request) -> dict[str, bool]:
        if not resolved_web_invite_code:
            return {"invite_required": False, "authenticated": True}
        return {
            "invite_required": True,
            "authenticated": _has_valid_invite_cookie(request),
        }

    @app.post("/v1/auth/invite")
    async def auth_invite_endpoint(
        req: InviteAuthRequest,
        request: Request,
    ) -> JSONResponse:
        if not resolved_web_invite_code or not expected_invite_token:
            return JSONResponse({"authenticated": True})
        if not hmac.compare_digest(req.code.strip(), resolved_web_invite_code):
            raise HTTPException(status_code=403, detail="Invalid invite passcode")
        resp = JSONResponse({"authenticated": True})
        is_https = (
            request.url.scheme == "https"
            or (request.headers.get("x-forwarded-proto") or "").lower() == "https"
        )
        resp.set_cookie(
            key=_INVITE_COOKIE_NAME,
            value=expected_invite_token,
            max_age=30 * 24 * 3600,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )
        return resp

    def resolve_skill_or_http_error(
        skill_id: str,
        *,
        is_caller_override: bool,
    ) -> BiddingSkill:
        try:
            return resolved_registry.load(skill_id, allow_file_path=False)
        except SkillNotFoundError as exc:
            status_code = 404 if is_caller_override else 500
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        except ValueError as exc:
            status_code = 422 if is_caller_override else 500
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc

    @app.get("/health")
    @app.get("/healthz")
    async def health() -> dict[str, Any]:
        from tenace.models.clients import GLOBAL_USAGE_TRACKER

        active_profile, active_dds_worlds, _ = get_runtime_config()
        return {
            "status": "ok",
            "service": "tenace",
            "version": SERVICE_VERSION,
            "default_profile": active_profile.short_label(),
            "mode": active_profile.mode,
            "dds_worlds": active_dds_worlds,
            "profile": active_profile.model_dump(mode="json"),
            "usage_since_start": GLOBAL_USAGE_TRACKER.snapshot(),
        }

    def _verify_admin_token(
        x_admin_token: str | None,
        authorization: str | None,
    ) -> None:
        if not resolved_admin_token:
            return
        candidate = x_admin_token
        if candidate is None and authorization:
            parts = authorization.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                candidate = parts[1].strip()
        if not candidate or not hmac.compare_digest(candidate, resolved_admin_token):
            raise HTTPException(
                status_code=403,
                detail="Invalid or missing admin token",
            )

    @app.get("/v1/admin/config", response_model=AdminConfigResponse)
    def get_admin_config_endpoint() -> AdminConfigResponse:
        active_profile, active_dds_worlds, active_system = get_runtime_config()
        return AdminConfigResponse(
            default_profile=active_profile.short_label(),
            dds_worlds=active_dds_worlds,
            default_system=active_system,
            fast_auction=get_fast_auction(),
            profile=active_profile.model_dump(mode="json"),
            admin_auth_required=bool(resolved_admin_token),
        )

    @app.patch("/v1/admin/config", response_model=AdminConfigResponse)
    def update_admin_config_endpoint(
        req: AdminConfigUpdateRequest,
        x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> AdminConfigResponse:
        _verify_admin_token(x_admin_token, authorization)
        fields_set = req.model_fields_set
        with config_lock:
            current_profile: ModelProfile = runtime_config["profile"]
            current_dds_worlds: int = runtime_config["dds_worlds"]
            current_system: str = runtime_config["default_system"]

            profile_data = current_profile.model_dump()
            for field in (
                "strategist_model",
                "strategist_location",
                "strategist_thinking_level",
                "evaluator_backend",
                "evaluator_model",
                "evaluator_location",
                "evaluator_thinking_level",
                "evaluator_endpoint_id",
                "decisions_auth",
                "decisions_violation_threshold",
            ):
                if field in fields_set:
                    profile_data[field] = getattr(req, field)

            try:
                next_profile = ModelProfile.model_validate(profile_data)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            next_dds_worlds = (
                req.dds_worlds
                if ("dds_worlds" in fields_set and req.dds_worlds is not None)
                else current_dds_worlds
            )
            if "default_system" in fields_set and req.default_system is not None:
                try:
                    slug = validate_skill_slug(req.default_system)
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                resolve_skill_or_http_error(slug, is_caller_override=True)
                next_system = slug
            else:
                next_system = current_system

            next_fast_auction = (
                bool(req.fast_auction)
                if ("fast_auction" in fields_set and req.fast_auction is not None)
                else bool(runtime_config["fast_auction"])
            )

            runtime_config["profile"] = next_profile
            runtime_config["dds_worlds"] = next_dds_worlds
            runtime_config["default_system"] = next_system
            runtime_config["fast_auction"] = next_fast_auction

        return AdminConfigResponse(
            default_profile=next_profile.short_label(),
            dds_worlds=next_dds_worlds,
            default_system=next_system,
            fast_auction=next_fast_auction,
            profile=next_profile.model_dump(mode="json"),
            admin_auth_required=bool(resolved_admin_token),
        )

    @app.get("/v1/skills", response_model=SkillListResponse)
    def list_skills_endpoint() -> SkillListResponse:
        _, _, active_system = get_runtime_config()
        try:
            skills = resolved_registry.list_skills()
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return SkillListResponse(
            default_system=active_system,
            skills=skills,
        )

    @app.get("/v1/skills/{skill_id}", response_model=SkillDetailResponse)
    def get_skill_endpoint(skill_id: str) -> SkillDetailResponse:
        try:
            slug = validate_skill_slug(skill_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        skill = resolve_skill_or_http_error(slug, is_caller_override=True)
        return SkillDetailResponse(
            id=skill.meta.id,
            name=skill.meta.name,
            version=skill.meta.version,
            description=skill.meta.description,
            nt_range=skill.meta.nt_range,
            slam_control=skill.meta.slam_control,
            opening_style=skill.meta.opening_style,
            is_builtin=skill.meta.is_builtin,
            summary_rules=skill.summary_rules,
            detailed_rules=skill.detailed_rules,
        )

    @app.post("/v1/table/state", response_model=TableStateResponse)
    def table_state_endpoint(req: TableStateRequest) -> TableStateResponse:
        try:
            return compute_table_state(req)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/table/par", response_model=TableParResponse)
    def table_par_endpoint(req: TableParRequest) -> TableParResponse:
        cache_key = (req.tournament_seed, req.board_number)
        with table_par_lock:
            cached = table_par_cache.get(cache_key)
            if cached is not None:
                table_par_cache.move_to_end(cache_key)
                return cached
        try:
            computed = compute_table_par(req)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        with table_par_lock:
            table_par_cache[cache_key] = computed
            table_par_cache.move_to_end(cache_key)
            while len(table_par_cache) > max_table_par_entries:
                table_par_cache.popitem(last=False)
        return computed

    @app.post("/v1/table/claim", response_model=TableClaimResponse)
    def table_claim_endpoint(req: TableClaimRequest) -> TableClaimResponse:
        try:
            return compute_table_claim(req)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _execute_step(
        req: StepRequest,
        *,
        prior_play_strategist_calls: int = 0,
    ) -> tuple[StepResponse, int]:
        try:
            state, prev_voids, dummy_seen = reconstruct_step_state(req)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        observer = Seat[req.seat]
        phase: Literal["auction", "play"] = (
            "auction" if state.current_phase() == 1 else "play"
        )

        if req.bot == "baseline":
            if req.bidding_system is not None:
                resolve_skill_or_http_error(req.bidding_system, is_caller_override=True)
            chosen_action = FirstLegalPassBaselineBot(observer).step(state)
            baseline_strategy = (
                req.prior_strategy
                if (req.prior_strategy is not None and req.prior_strategy.phase == phase)
                else None
            )
            return (
                StepResponse(
                    action_id=chosen_action,
                    action_label=action_label(chosen_action),
                    seat=req.seat,
                    phase=phase,
                    strategy=baseline_strategy,
                    telemetry={
                        "strategist_calls": 0,
                        "evaluator_calls": 0,
                        "forced_moves": 1 if len(state.legal_actions()) == 1 else 0,
                    },
                ),
                prior_play_strategist_calls,
            )

        default_prof, default_worlds, default_sys = get_runtime_config()
        active_profile = req.profile if req.profile is not None else default_prof
        active_dds_worlds = (
            req.dds_worlds if req.dds_worlds is not None else default_worlds
        )
        strategist_client, evaluator_client = get_cached_clients(
            active_profile,
            is_caller_override=req.profile is not None,
        )
        play_strategist_client = get_cached_play_strategist(active_profile)
        if req.convention_card is not None:
            active_card = req.convention_card
        elif req.bidding_system is not None:
            active_card = resolve_skill_or_http_error(
                req.bidding_system,
                is_caller_override=True,
            ).to_convention_card()
        else:
            active_card = resolve_skill_or_http_error(
                default_sys,
                is_caller_override=False,
            ).to_convention_card()

        if req.opponent_convention_card is not None:
            opponent_card: ConventionCard | None = req.opponent_convention_card
        elif req.opponent_bidding_system is not None:
            opponent_card = resolve_skill_or_http_error(
                req.opponent_bidding_system,
                is_caller_override=True,
            ).to_convention_card()
        else:
            opponent_card = None

        agent = TenaceAgent(
            seat=observer,
            strategist_client=strategist_client,
            play_strategist_client=play_strategist_client,
            evaluator_client=evaluator_client,
            dds_evaluator=RuleDDSEvaluator(
                num_worlds=active_dds_worlds,
                rng_seed=req.seed,
            ),
            convention_card=active_card,
            opponent_convention_card=opponent_card,
            max_play_replans=resolved_max_play_replans,
            scoring_mode=req.scoring_mode,
            fast_auction=get_fast_auction(),
        )
        if req.prior_strategy is not None:
            agent.strategy = req.prior_strategy
            agent.strategy_history = [req.prior_strategy]
            agent._prev_voids = prev_voids
            agent._dummy_seen = dummy_seen
            agent._play_strategist_calls = max(0, int(prior_play_strategist_calls))

        try:
            chosen_action = agent.step(state)
        except _UPSTREAM_MODEL_ERRORS as exc:
            logger.warning("Upstream model evaluation error on /v1/step: %s", exc)
            raise HTTPException(
                status_code=502,
                detail=f"Upstream model evaluation error: {exc}",
            ) from exc

        return (
            StepResponse(
                action_id=chosen_action,
                action_label=action_label(chosen_action),
                seat=req.seat,
                phase=phase,
                strategy=agent.strategy,
                telemetry={
                    "strategist_calls": agent.strategist_calls,
                    "evaluator_calls": agent.evaluator_calls,
                    "forced_moves": agent.forced_moves,
                },
            ),
            agent._play_strategist_calls,
        )

    @app.post("/v1/step", response_model=StepResponse)
    def step_endpoint(req: StepRequest) -> StepResponse:
        step_resp, _ = _execute_step(req)
        return step_resp

    @app.post("/v1/match", response_model=MatchResponse)
    def match_endpoint(req: MatchRequest) -> MatchResponse:
        default_prof, default_worlds, default_sys = get_runtime_config()
        active_dds_worlds = (
            req.dds_worlds if req.dds_worlds is not None else default_worlds
        )
        profile_a = (
            req.team_a_profile
            if req.team_a_profile is not None
            else default_prof
        )
        strategist_a, evaluator_a = get_cached_clients(
            profile_a,
            is_caller_override=req.team_a_profile is not None,
        )

        skill_a = resolve_skill_or_http_error(
            req.team_a_system if req.team_a_system is not None else default_sys,
            is_caller_override=req.team_a_system is not None,
        )
        card_a = skill_a.to_convention_card()
        team_a_system_label = f"{skill_a.meta.name} [{skill_a.meta.id}]"
        team_b_system_label: str | None = None
        opponent_card_for_a: ConventionCard | None = None

        if req.opponent == "tenace":
            profile_b = (
                req.team_b_profile if req.team_b_profile is not None else profile_a
            )
            skill_b = (
                resolve_skill_or_http_error(
                    req.team_b_system,
                    is_caller_override=True,
                )
                if req.team_b_system is not None
                else skill_a
            )
            card_b = skill_b.to_convention_card()
            opponent_card_for_a = card_b
            team_b_system_label = f"{skill_b.meta.name} [{skill_b.meta.id}]"
            team_a_name = "Tenace-A"
            team_b_name = "Tenace-B"
            team_b_profile_label: str | None = profile_b.short_label()
            strategist_b, evaluator_b = get_cached_clients(
                profile_b,
                is_caller_override=req.team_b_profile is not None,
            )

            def team_b_factory(seat: Seat) -> BridgeSeatBot:
                return TenaceAgent(
                    seat=seat,
                    strategist_client=strategist_b,
                    evaluator_client=evaluator_b,
                    dds_evaluator=RuleDDSEvaluator(
                        num_worlds=active_dds_worlds,
                        rng_seed=(req.seed * 37) + int(seat) + 100,
                    ),
                    convention_card=card_b,
                    opponent_convention_card=card_a,
                )
        else:
            team_a_name = "Tenace"
            team_b_name = "Baseline"
            team_b_profile_label = None
            team_b_factory = FirstLegalPassBaselineBot

        def team_a_factory(seat: Seat) -> BridgeSeatBot:
            return TenaceAgent(
                seat=seat,
                strategist_client=strategist_a,
                evaluator_client=evaluator_a,
                dds_evaluator=RuleDDSEvaluator(
                    num_worlds=active_dds_worlds,
                    rng_seed=(req.seed * 31) + int(seat),
                ),
                convention_card=card_a,
                opponent_convention_card=opponent_card_for_a,
            )

        runner = DuplicateMatchRunner(
            tournament_seed=req.seed,
            use_double_dummy_result=req.double_dummy,
        )
        try:
            summary = runner.play_match(
                team_a_factory=team_a_factory,
                team_b_factory=team_b_factory,
                num_boards=req.boards,
            )
        except _UPSTREAM_MODEL_ERRORS as exc:
            logger.warning("Upstream model evaluation error on /v1/match: %s", exc)
            raise HTTPException(
                status_code=502,
                detail=f"Upstream model evaluation error: {exc}",
            ) from exc

        report = format_match_report(
            summary,
            team_a_name=team_a_name,
            team_b_name=team_b_name,
            team_a_profile=profile_a.short_label(),
            team_b_profile=team_b_profile_label,
            team_a_system=team_a_system_label,
            team_b_system=team_b_system_label,
        )

        return MatchResponse(
            team_a_name=team_a_name,
            team_b_name=team_b_name,
            team_a_profile=profile_a.short_label(),
            team_b_profile=team_b_profile_label,
            summary=summary,
            report=report,
        )

    # -------------------------------------------------------------------------
    # BEN / Brill Bridge Challenge Stateless Seat Robot API
    # Mounted both at top-level (/bid, /lead, /play) and under /seat
    # (/seat, /seat/bid, /seat/lead, /seat/play) so external tournament hosts
    # can probe GET /seat for capabilities without colliding with the Web UI.
    # -------------------------------------------------------------------------
    from fastapi.responses import JSONResponse
    from tenace.seat_api import (
        SeatApiBadRequest,
        build_seat_capabilities,
        dealer_vul_to_board_number,
        map_our_seat_system_name,
        map_seat_system_name,
        parse_ctx_to_tenace_calls,
        parse_pbn_hand,
        parse_played_cards,
        parse_scoring_mode,
        parse_seat_letter,
        parse_vuln,
        tenace_call_to_seat_bid,
        tenace_card_to_seat_card,
    )

    def _run_seat_step(
        *,
        expected_phase: Literal["auction", "play"],
        hand: str | None,
        seat: str | None,
        dealer: str | None,
        vul: str | None,
        ctx: str | None,
        dummy: str | None = None,
        played: str | None = None,
        ourSystem: str | None = None,
        theirSystem: str | None = None,
        matchtype: str | None = None,
        scoring: str | None = None,
        thinkingLevel: str | None = None,
        details: str | None = None,
    ) -> JSONResponse:
        try:
            seat_enum = parse_seat_letter(seat)
            dealer_enum = parse_seat_letter(dealer)
            vul_ns, vul_ew = parse_vuln(vul)
            board_num = dealer_vul_to_board_number(dealer_enum, vul_ns, vul_ew)
            calls = parse_ctx_to_tenace_calls(ctx)
            played_tokens = parse_played_cards(played) if expected_phase == "play" else []

            if expected_phase == "play":
                if len(played_tokens) >= 52:
                    return JSONResponse(
                        {"message": "Game is over, no cards to play", "boardOver": True}
                    )
                if not played_tokens and len(calls) >= 4 and all(c == "Pass" for c in calls):
                    return JSONResponse(
                        {"message": "Board passed out, no cards to play", "boardOver": True}
                    )

            own_tokens = parse_pbn_hand(hand)
            dummy_tokens = parse_pbn_hand(dummy) if (expected_phase == "play" and dummy is not None) else None
            default_prof, _, default_sys = get_runtime_config()
            our_sys = map_our_seat_system_name(ourSystem, default=default_sys)
            their_sys = map_seat_system_name(theirSystem, default=None)
            scoring_mode = parse_scoring_mode(matchtype, scoring)

            override_profile: ModelProfile | None = None
            if thinkingLevel is not None:
                lvl = normalize_thinking_level(thinkingLevel, field_name="thinkingLevel")
                override_profile = default_prof.model_copy(
                    update={"strategist_thinking_level": lvl}
                )

            effective_prof = override_profile if override_profile is not None else default_prof
            prof_key = _profile_cache_key(effective_prof)

            # Seat-rotation-invariant keys: rotating all 4 seats + dealer + vul by
            # 90/180/270 degrees preserves (rel_seat, our_vul, their_vul, calls,
            # own_hand, dummy_hand, played_cards), ensuring 100% deterministic
            # answers across rotated tables in teams matches.
            rel_seat = (int(seat_enum) - int(dealer_enum)) % 4
            is_ns = seat_enum in (Seat.NORTH, Seat.SOUTH)
            our_vul = vul_ns if is_ns else vul_ew
            their_vul = vul_ew if is_ns else vul_ns
            sorted_own = tuple(sorted(own_tokens))
            sorted_dummy = tuple(sorted(dummy_tokens)) if dummy_tokens is not None else None

            exact_req_key = (
                expected_phase,
                rel_seat,
                our_vul,
                their_vul,
                tuple(calls),
                sorted_own,
                sorted_dummy,
                tuple(played_tokens),
                our_sys,
                their_sys,
                scoring_mode,
                prof_key,
            )
            with seat_response_lock:
                cached_resp = seat_response_cache.get(exact_req_key)
                if cached_resp is not None:
                    seat_response_cache.move_to_end(exact_req_key)

            if cached_resp is not None:
                step_resp = cached_resp.model_copy(
                    update={
                        "seat": seat_enum.name,
                        "telemetry": {
                            "strategist_calls": 0,
                            "evaluator_calls": 0,
                            "forced_moves": 0,
                            "cache_hit": 1,
                        },
                    }
                )
            else:
                seat_cache_key: tuple[Any, ...] | None = None
                cached_prior_strategy: StrategyState | None = None
                cached_play_calls = 0
                if expected_phase == "play" and sorted_dummy is not None:
                    seat_cache_key = (
                        rel_seat,
                        our_vul,
                        their_vul,
                        tuple(calls),
                        sorted_own,
                        our_sys,
                        their_sys,
                        scoring_mode,
                        prof_key,
                    )
                    with seat_strategy_lock:
                        cached_entry = seat_strategy_cache.get(seat_cache_key)
                        if cached_entry is not None:
                            cached_prior_strategy, cached_play_calls = cached_entry
                            seat_strategy_cache.move_to_end(seat_cache_key)

                det_seed_payload = repr(
                    (rel_seat, our_vul, their_vul, tuple(calls), sorted_own)
                ).encode("utf-8")
                det_seed = zlib.crc32(det_seed_payload) & 0x7FFFFFFF

                req_obj = StepRequest(
                    seat=seat_enum.name,  # type: ignore[arg-type]
                    board_number=board_num,
                    own_hand=own_tokens,
                    dummy_hand=dummy_tokens,
                    action_history=calls + played_tokens,
                    prior_strategy=cached_prior_strategy,
                    profile=override_profile,
                    bidding_system=our_sys,
                    opponent_bidding_system=their_sys,
                    scoring_mode=scoring_mode,
                    seed=det_seed,
                    bot="tenace",
                )
                step_resp, updated_play_calls = _execute_step(
                    req_obj,
                    prior_play_strategist_calls=cached_play_calls,
                )
                if seat_cache_key is not None and step_resp.strategy is not None:
                    with seat_strategy_lock:
                        seat_strategy_cache[seat_cache_key] = (
                            step_resp.strategy,
                            updated_play_calls,
                        )
                        seat_strategy_cache.move_to_end(seat_cache_key)
                        while len(seat_strategy_cache) > max_seat_strategies:
                            seat_strategy_cache.popitem(last=False)
                with seat_response_lock:
                    seat_response_cache[exact_req_key] = step_resp
                    seat_response_cache.move_to_end(exact_req_key)
                    while len(seat_response_cache) > max_seat_responses:
                        seat_response_cache.popitem(last=False)
        except SeatApiBadRequest as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except HTTPException as exc:
            return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        include_details = (details or "").strip().lower() in ("true", "1", "yes")
        if expected_phase == "auction":
            payload: dict[str, Any] = {
                "bid": tenace_call_to_seat_bid(step_resp.action_label),
                "who": "Tenace",
                "quality": "Good",
            }
        else:
            payload = {
                "card": tenace_card_to_seat_card(step_resp.action_label),
                "who": "Tenace",
                "quality": "Good",
            }
        if include_details and step_resp.strategy is not None:
            payload["explanation"] = step_resp.strategy.plan_summary
            payload["telemetry"] = step_resp.telemetry
        return JSONResponse(payload)

    @app.get("/seat")
    @app.get("/seat/")
    def seat_capabilities_endpoint() -> dict[str, Any]:
        _, _, active_system = get_runtime_config()
        return build_seat_capabilities(active_system)

    @app.get("/bid")
    @app.get("/seat/bid")
    def seat_bid_endpoint(
        hand: str | None = None,
        seat: str | None = None,
        dealer: str | None = None,
        vul: str | None = "",
        ctx: str | None = "",
        ourSystem: str | None = None,
        theirSystem: str | None = None,
        ourCarding: str | None = None,
        theirCarding: str | None = None,
        matchtype: str | None = None,
        tournament: str | None = None,
        scoring: str | None = None,
        board: str | None = None,
        dealno: str | None = None,
        thinkingLevel: str | None = None,
        details: str | None = None,
    ) -> JSONResponse:
        del ourCarding, theirCarding, tournament, board, dealno
        return _run_seat_step(
            expected_phase="auction",
            hand=hand,
            seat=seat,
            dealer=dealer,
            vul=vul,
            ctx=ctx,
            ourSystem=ourSystem,
            theirSystem=theirSystem,
            matchtype=matchtype,
            scoring=scoring,
            thinkingLevel=thinkingLevel,
            details=details,
        )

    @app.get("/lead")
    @app.get("/seat/lead")
    def seat_lead_endpoint(
        hand: str | None = None,
        seat: str | None = None,
        dealer: str | None = None,
        vul: str | None = "",
        ctx: str | None = "",
        ourSystem: str | None = None,
        theirSystem: str | None = None,
        ourCarding: str | None = None,
        theirCarding: str | None = None,
        matchtype: str | None = None,
        tournament: str | None = None,
        scoring: str | None = None,
        board: str | None = None,
        dealno: str | None = None,
        thinkingLevel: str | None = None,
        details: str | None = None,
    ) -> JSONResponse:
        del ourCarding, theirCarding, tournament, board, dealno
        return _run_seat_step(
            expected_phase="play",
            hand=hand,
            seat=seat,
            dealer=dealer,
            vul=vul,
            ctx=ctx,
            dummy=None,
            played="",
            ourSystem=ourSystem,
            theirSystem=theirSystem,
            matchtype=matchtype,
            scoring=scoring,
            thinkingLevel=thinkingLevel,
            details=details,
        )

    @app.get("/play")
    @app.get("/seat/play")
    def seat_play_endpoint(
        hand: str | None = None,
        dummy: str | None = None,
        seat: str | None = None,
        dealer: str | None = None,
        vul: str | None = "",
        ctx: str | None = "",
        played: str | None = "",
        ourSystem: str | None = None,
        theirSystem: str | None = None,
        ourCarding: str | None = None,
        theirCarding: str | None = None,
        matchtype: str | None = None,
        tournament: str | None = None,
        scoring: str | None = None,
        board: str | None = None,
        dealno: str | None = None,
        thinkingLevel: str | None = None,
        details: str | None = None,
    ) -> JSONResponse:
        del ourCarding, theirCarding, tournament, board, dealno
        return _run_seat_step(
            expected_phase="play",
            hand=hand,
            seat=seat,
            dealer=dealer,
            vul=vul,
            ctx=ctx,
            dummy=dummy,
            played=played,
            ourSystem=ourSystem,
            theirSystem=theirSystem,
            matchtype=matchtype,
            scoring=scoring,
            thinkingLevel=thinkingLevel,
            details=details,
        )

    return app


def main() -> None:
    host, port = resolve_server_bind()
    uvicorn.run("tenace.server:create_app", factory=True, host=host, port=port)


if __name__ == "__main__":
    main()
