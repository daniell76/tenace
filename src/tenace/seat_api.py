"""Stateless BEN / Brill Bridge Challenge Seat Robot API translation helpers.

Translates standard Seat Robot API query parameters (`hand`, `dummy`, `seat`, `dealer`,
`vul`, `ctx`, `played`, `ourSystem`, `theirSystem`, `ourCarding`, `theirCarding`) into
Tenace's canonical imperfect-information `StepRequest` fields, and formats Tenace's
actions back into BEN-compatible JSON (`{"bid": ...}` / `{"card": ...}`).
"""
from __future__ import annotations

from typing import Literal

from tenace.domain.types import Seat

__all__ = [
    "SEAT_API_CARDINGS",
    "SEAT_API_PLAYS_SYSTEMS",
    "SEAT_API_READS_SYSTEMS",
    "SeatApiBadRequest",
    "build_seat_capabilities",
    "dealer_vul_to_board_number",
    "map_our_seat_system_name",
    "map_seat_system_name",
    "parse_ctx_to_tenace_calls",
    "parse_pbn_hand",
    "parse_played_cards",
    "parse_scoring_mode",
    "parse_seat_letter",
    "parse_vuln",
    "tenace_call_to_seat_bid",
    "tenace_card_to_seat_card",
]

_SUIT_LETTERS = ("S", "H", "D", "C")
_VALID_RANKS = frozenset("AKQJT98765432")

SEAT_API_PLAYS_SYSTEMS: tuple[str, ...] = (
    "21GF",
    "21GF-GIB",
)

_OUR_SYSTEM_ALIASES: dict[str, str] = {
    "21GF": "ccba",
    "2/1": "ccba",
    "2/1GF": "ccba",
    "21GF-GIB": "21gf_gib",
    "GIB-BBO": "21gf_gib",
    "CCBA": "ccba",
}

SEAT_API_READS_SYSTEMS: tuple[str, ...] = (
    "CCBA",
    "21GF",
    "21GF-GIB",
    "GIB-BBO",
    "Brill",
    "SAYC",
    "PRECISION",
    "ACOL",
    "POLISH_CLUB",
    "WBridge5-21GF",
    "WBridge5-SAYC",
    "BEN-21GF",
    "BEN-SAYC",
    "QPlus-21GF",
    "Lia-21GF",
    "BEN:WBRIDGE5-SAYC",
    "BEN:QPLUS-21GF",
    "BEN:LIA-21GF",
    "BEN:BLUECHIP-SAYC",
    "BEN:SHARK-SAYC",
    "BEN:ROBO-SAYC",
    "BEN:MBRIDGE",
)

SEAT_API_CARDINGS: tuple[str, ...] = (
    "STANDARD",
    "STANDARD-35",
    "CCBA",
    "21GF",
    "21GF-GIB",
    "GIB-BBO",
    "SAYC",
)

_SYSTEM_ALIASES: dict[str, str] = {
    "CCBA": "ccba",
    "21GF": "21gf",
    "2/1": "21gf",
    "2/1GF": "21gf",
    "21GF-GIB": "21gf_gib",
    "GIB-BBO": "21gf_gib",
    "GIB": "21gf_gib",
    "BRILL": "21gf_gib",
    "BRILL:OWN": "21gf_gib",
    "SAYC": "sayc",
    "PRECISION": "precision",
    "MECKWELL": "precision",
    "ACOL": "acol",
    "POLISH_CLUB": "polish_club",
    "POLISHCLUB": "polish_club",
    "POLISH": "polish_club",
    "WJ": "polish_club",
    "WBRIDGE5-21GF": "21gf",
    "WBRIDGE5-SAYC": "sayc",
    "WBRIDGE5:OWN": "sayc",
    "BEN-21GF": "21gf",
    "BEN-SAYC": "sayc",
    "BEN-GIB": "21gf_gib",
    "QPLUS-21GF": "21gf",
    "LIA-21GF": "21gf",
    "BLUECHIP-SAYC": "sayc",
    "SHARK-SAYC": "sayc",
    "ROBO-SAYC": "sayc",
    "MBRIDGE": "sayc",
    "BEN:WBRIDGE5-SAYC": "sayc",
    "BEN:BLUECHIP-SAYC": "sayc",
    "BEN:SHARK-SAYC": "sayc",
    "BEN:ROBO-SAYC": "sayc",
    "BEN:QPLUS-21GF": "21gf",
    "BEN:LIA-21GF": "21gf",
    "BEN:MBRIDGE": "sayc",
}

# Exact WBF 16-board bijection: (dealer, vul_ns, vul_ew) -> board_number (1..16)
_BOARD_BY_DEALER_VUL: dict[tuple[Seat, bool, bool], int] = {
    (Seat.NORTH, False, False): 1,
    (Seat.EAST, True, False): 2,
    (Seat.SOUTH, False, True): 3,
    (Seat.WEST, True, True): 4,
    (Seat.NORTH, True, False): 5,
    (Seat.EAST, False, True): 6,
    (Seat.SOUTH, True, True): 7,
    (Seat.WEST, False, False): 8,
    (Seat.NORTH, False, True): 9,
    (Seat.EAST, True, True): 10,
    (Seat.SOUTH, False, False): 11,
    (Seat.WEST, True, False): 12,
    (Seat.NORTH, True, True): 13,
    (Seat.EAST, False, False): 14,
    (Seat.SOUTH, True, False): 15,
    (Seat.WEST, False, True): 16,
}


class SeatApiBadRequest(ValueError):
    """Raised when a Seat Robot API caller passes an invalid or missing parameter."""


def build_seat_capabilities(default_system: str = "ccba") -> dict[str, object]:
    """Return the BEN / Brill Seat Robot API capability advertisement."""
    del default_system
    return {
        "name": "Tenace",
        "playsSystems": list(SEAT_API_PLAYS_SYSTEMS),
        "readsSystems": list(SEAT_API_READS_SYSTEMS),
        "cardings": list(SEAT_API_CARDINGS),
        "defaults": {
            "ourSystem": "21GF",
            "theirSystem": "21GF-GIB",
            "ourCarding": "STANDARD",
            "theirCarding": "STANDARD",
        },
    }


def parse_seat_letter(seat: str | None) -> Seat:
    if seat is None or not seat.strip():
        raise SeatApiBadRequest("Missing 'seat' or 'dealer' parameter")
    s = seat.strip().upper()
    mapping = {
        "N": Seat.NORTH,
        "NORTH": Seat.NORTH,
        "E": Seat.EAST,
        "EAST": Seat.EAST,
        "S": Seat.SOUTH,
        "SOUTH": Seat.SOUTH,
        "W": Seat.WEST,
        "WEST": Seat.WEST,
    }
    if s not in mapping:
        raise SeatApiBadRequest(f"Unknown seat '{seat}'. Expected N, E, S, or W")
    return mapping[s]


def parse_pbn_hand(hand: str | None) -> list[str]:
    """Parse PBN hand (`S.H.D.C` with `.` or `_` separators) into 13 Tenace tokens (`S:A`)."""
    if hand is None or not hand.strip():
        raise SeatApiBadRequest("Missing hand parameter")
    normalized = hand.strip().replace("_", ".").upper()
    suits = normalized.split(".")
    if len(suits) != 4:
        raise SeatApiBadRequest(f"Hand '{hand}' must have 4 suits delimited by '.' or '_'")
    cards: list[str] = []
    seen: set[str] = set()
    for suit_ch, holding in zip(_SUIT_LETTERS, suits):
        for ch in holding:
            if ch not in _VALID_RANKS:
                raise SeatApiBadRequest(f"Invalid card rank '{ch}' in hand '{hand}'")
            tok = f"{suit_ch}:{ch}"
            if tok in seen:
                raise SeatApiBadRequest(f"Duplicate card '{tok}' in hand '{hand}'")
            seen.add(tok)
            cards.append(tok)
    if len(cards) != 13:
        raise SeatApiBadRequest(f"Hand '{hand}' must contain 13 cards, got {len(cards)}")
    return cards


def parse_vuln(vul: str | None) -> tuple[bool, bool]:
    """Parse BEN/Brill absolute vulnerability string into `(vul_ns, vul_ew)`."""
    raw = (vul or "").strip()
    if raw == "":
        return False, False
    # Support legacy @v/@V markers as well as canonical None/NS/EW/All/Both
    if "@" in raw:
        v_ns = "@v" in raw
        v_ew = "@V" in raw
        return v_ns, v_ew
    up = raw.upper()
    if up in ("NONE", "-", "LOVE", "O"):
        return False, False
    if up in ("NS", "N-S"):
        return True, False
    if up in ("EW", "E-W"):
        return False, True
    if up in ("ALL", "BOTH"):
        return True, True
    raise SeatApiBadRequest(f"Unknown vul '{vul}'. Use None, NS, EW, or All")


def dealer_vul_to_board_number(dealer: Seat, vul_ns: bool, vul_ew: bool) -> int:
    return _BOARD_BY_DEALER_VUL[(Seat(dealer), bool(vul_ns), bool(vul_ew))]


def _normalize_single_bid(tok: str) -> str:
    t = tok.strip().upper()
    if t in ("--", "P", "PA", "PASS"):
        return "Pass"
    if t in ("X", "DB", "DBL", "DOUBLE"):
        return "Dbl"
    if t in ("XX", "RD", "RDBL", "REDOUBLE"):
        return "Rdbl"
    if len(t) == 2 and t[0] in "1234567" and t[1] in "CDHSN":
        return f"{t[0]}NT" if t[1] == "N" else t
    if len(t) == 3 and t[0] in "1234567" and t[1:] == "NT":
        return t
    raise SeatApiBadRequest(f"Invalid auction bid token '{tok}'")


def parse_ctx_to_tenace_calls(ctx: str | None) -> list[str]:
    """Parse BEN/Brill `ctx` string into Tenace auction tokens (`Pass`, `Dbl`, `1NT`, ...)."""
    if not ctx or not ctx.strip():
        return []
    raw = ctx.strip()
    if "--" in raw:
        clean = raw.replace(" ", "")
        if len(clean) % 2 != 0:
            raise SeatApiBadRequest(f"Malformed 2-char auction ctx '{ctx}'")
        tokens = [clean[i : i + 2] for i in range(0, len(clean), 2)]
    elif "-" in raw:
        tokens = [p.strip() for p in raw.split("-") if p.strip()]
    elif " " in raw:
        tokens = [p.strip() for p in raw.split() if p.strip()]
    else:
        if len(raw) % 2 != 0:
            raise SeatApiBadRequest(f"Malformed concatenated auction ctx '{ctx}'")
        tokens = [raw[i : i + 2] for i in range(0, len(raw), 2)]
    return [_normalize_single_bid(tok) for tok in tokens]


def parse_played_cards(played: str | None) -> list[str]:
    """Parse concatenated 2-char cards (`SJSQSKSA`) into Tenace card tokens (`S:J`, ...)."""
    if not played or not played.strip():
        return []
    clean = played.strip().replace(" ", "").replace(",", "").replace("-", "").upper()
    if len(clean) % 2 != 0:
        raise SeatApiBadRequest(f"Malformed played cards string '{played}'")
    out: list[str] = []
    for i in range(0, len(clean), 2):
        suit_ch, rank_ch = clean[i], clean[i + 1]
        if suit_ch not in _SUIT_LETTERS or rank_ch not in _VALID_RANKS:
            raise SeatApiBadRequest(f"Invalid played card '{clean[i:i+2]}'")
        out.append(f"{suit_ch}:{rank_ch}")
    return out


def map_our_seat_system_name(name: str | None, *, default: str | None = "ccba") -> str | None:
    """Map Seat Robot API `ourSystem` to Tenace's 2/1 GF (`ccba`) engine, rejecting others."""
    if name is None or not name.strip():
        return default
    key = name.strip().upper()
    if key in _OUR_SYSTEM_ALIASES:
        return _OUR_SYSTEM_ALIASES[key]
    raise SeatApiBadRequest(
        f"Unsupported ourSystem '{name}'. Tenace plays 2/1 Game Forcing only: "
        f"{', '.join(SEAT_API_PLAYS_SYSTEMS)}"
    )


def map_seat_system_name(name: str | None, *, default: str | None = None) -> str | None:
    """Map Seat Robot API `theirSystem` card name to a Tenace skill slug.

    Supports both legacy BEN/Brill labels (`21GF-GIB`, `BEN:WBRIDGE5-SAYC`) and
    Brill's convention-card naming scheme (`GIB-BBO`, `Brill`, `WBridge5-21GF`,
    `BEN-21GF`, etc.), falling back gracefully to `default` for unrecognized
    future opponent card names so live tournament boards never forfeit with 400.
    """
    if name is None or not name.strip():
        return default
    key = name.strip().upper()
    if key in _SYSTEM_ALIASES:
        return _SYSTEM_ALIASES[key]
    if "GIB" in key or "BRILL" in key:
        return "21gf_gib"
    if "21GF" in key or "2/1" in key:
        return "21gf"
    if "SAYC" in key:
        return "sayc"
    if "PREC" in key or "MECKWELL" in key:
        return "precision"
    if "ACOL" in key:
        return "acol"
    if "POLISH" in key or "WJ" in key:
        return "polish_club"
    return default


def tenace_call_to_seat_bid(label: str) -> str:
    up = label.strip().upper()
    if up == "PASS":
        return "PASS"
    if up in ("DBL", "X"):
        return "X"
    if up in ("RDBL", "XX"):
        return "XX"
    if up.endswith("NT") and len(up) == 3:
        return f"{up[0]}N"
    return up


def tenace_card_to_seat_card(label: str) -> str:
    return label.strip().replace(":", "").upper()


def parse_scoring_mode(
    matchtype: str | None = None,
    scoring: str | None = None,
) -> Literal["IMP", "MP"]:
    """Normalize BEN/Brill `matchtype` or `scoring` query parameter to `'IMP'` or `'MP'`."""
    raw = matchtype if (matchtype is not None and matchtype.strip()) else scoring
    if raw is None or not raw.strip():
        return "IMP"
    norm = raw.strip().upper()
    if norm in ("MP", "MP%", "MATCHPOINTS", "MATCHPOINT", "PAIRS"):
        return "MP"
    return "IMP"
