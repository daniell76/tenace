from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re

_SEAT_ORDER: tuple[str, ...] = ("NORTH", "EAST", "SOUTH", "WEST")
_SEAT_LETTER_TO_NAME: dict[str, str] = {
    "N": "NORTH",
    "E": "EAST",
    "S": "SOUTH",
    "W": "WEST",
    "NORTH": "NORTH",
    "EAST": "EAST",
    "SOUTH": "SOUTH",
    "WEST": "WEST",
}
_TAG_RE = re.compile(r'^\[([A-Za-z0-9_]+)\s+"(.*)"\]\s*$')
_COMMENT_RE = re.compile(r"\{[^}]*\}")
_NOTE_MARKER_RE = re.compile(r"=\d+=")
_CONTRACT_BID_RE = re.compile(r"^([1-7])(C|D|H|S|NT|N)$")


@dataclass(frozen=True)
class BiddingExample:
    """Single compact auction decision example for supervised LoRA fine-tuning."""

    system_id: str
    board_id: str
    seat: str
    scoring_mode: str
    prompt: str
    target_call: str
    source_player: str = ""
    deal_key: str = ""


def _normalize_seat(raw: str) -> str:
    cleaned = raw.strip().upper()
    if cleaned not in _SEAT_LETTER_TO_NAME:
        raise ValueError(f"Unknown seat token: {raw!r}")
    return _SEAT_LETTER_TO_NAME[cleaned]


def _normalize_vul(raw: str) -> tuple[bool, bool]:
    v = raw.strip().upper()
    if v in ("NONE", "-", "LOVE", "O", ""):
        return False, False
    if v in ("NS", "N-S", "N/S"):
        return True, False
    if v in ("EW", "E-W", "E/W"):
        return False, True
    if v in ("ALL", "BOTH", "B"):
        return True, True
    return False, False


def _normalize_scoring(raw: str) -> str:
    s = raw.strip().upper()
    if re.search(r"\bIMPS?\b", s):
        return "IMP"
    if re.search(r"\bMPS?\b", s) or "MATCHPOINT" in s:
        return "MP"
    return "IMP"


def _normalize_call(token: str) -> str | None:
    cleaned = token.strip().upper().rstrip("!?")
    if not cleaned or cleaned in ("*", "+", "-"):
        return None
    if cleaned in ("PASS", "P", "--"):
        return "Pass"
    if cleaned in ("X", "DBL", "DOUBLE"):
        return "Dbl"
    if cleaned in ("XX", "RDBL", "REDOUBLE"):
        return "RDbl"
    if cleaned == "AP":
        return "AP"
    m = _CONTRACT_BID_RE.match(cleaned)
    if m is not None:
        lvl, denom = m.group(1), m.group(2)
        return f"{lvl}{'NT' if denom in ('N', 'NT') else denom}"
    return None


def _parse_deal_hands(deal_tag: str) -> dict[str, str]:
    raw = deal_tag.strip()
    if ":" not in raw:
        raise ValueError(f"Invalid PBN Deal tag (missing ':'): {deal_tag!r}")
    first_seat_raw, hands_str = raw.split(":", 1)
    first_seat = _normalize_seat(first_seat_raw)
    parts = hands_str.strip().split()
    if len(parts) != 4:
        raise ValueError(f"Expected 4 hands in PBN Deal tag, got {len(parts)}: {deal_tag!r}")
    start_idx = _SEAT_ORDER.index(first_seat)
    return {
        _SEAT_ORDER[(start_idx + offset) % 4]: parts[offset].strip().upper()
        for offset in range(4)
    }


def format_compact_auction_prompt(
    *,
    system_id: str,
    scoring_mode: str,
    dealer: str,
    ns_vulnerable: bool,
    ew_vulnerable: bool,
    seat: str,
    hand_pbn: str,
    auction_calls: Sequence[tuple[str, str]],
) -> str:
    """Format a compact (~90-120 token) deterministic auction prompt for LoRA training/serving."""
    if ns_vulnerable and ew_vulnerable:
        vul_str = "Both"
    elif ns_vulnerable:
        vul_str = "NS"
    elif ew_vulnerable:
        vul_str = "EW"
    else:
        vul_str = "None"

    dealer_letter = _normalize_seat(dealer)[0]
    seat_letter = _normalize_seat(seat)[0]
    score_norm = _normalize_scoring(scoring_mode)
    if auction_calls:
        auct_str = " ".join(
            f"{_normalize_seat(s)[0]}:{call}" for s, call in auction_calls
        )
    else:
        auct_str = "(opening)"

    return (
        f"SYS:{system_id.strip()} | VUL:{vul_str} | SCORE:{score_norm} | "
        f"DLR:{dealer_letter} | SEAT:{seat_letter} | HAND:{hand_pbn.strip().upper()} | "
        f"AUCT:{auct_str}"
    )


def _player_matches_filter(
    player_name: str,
    include_players: Sequence[str] | None,
    exclude_players: Sequence[str] | None,
) -> bool:
    norm = player_name.strip().lower()
    if include_players:
        if not any(pat.strip().lower() in norm for pat in include_players if pat.strip()):
            return False
    if exclude_players:
        if any(pat.strip().lower() in norm for pat in exclude_players if pat.strip()):
            return False
    return True


def _emit_board_examples(
    tags: dict[str, str],
    auction_tokens: list[str],
    *,
    system_id: str,
    include_players: Sequence[str] | None,
    exclude_players: Sequence[str] | None,
    fallback_board_idx: int,
) -> list[BiddingExample]:
    deal_raw = tags.get("Deal", "").strip()
    if not deal_raw or not auction_tokens:
        return []
    try:
        hands = _parse_deal_hands(deal_raw)
        dealer = _normalize_seat(tags.get("AuctionSeat") or tags.get("Dealer", "N"))
    except ValueError:
        return []

    ns_vul, ew_vul = _normalize_vul(tags.get("Vulnerable", "None"))
    scoring_mode = _normalize_scoring(
        tags.get("Scoring") or tags.get("Event") or "IMP"
    )
    board_id = tags.get("Board") or str(fallback_board_idx)
    players_by_seat = {
        "NORTH": tags.get("North", ""),
        "EAST": tags.get("East", ""),
        "SOUTH": tags.get("South", ""),
        "WEST": tags.get("West", ""),
    }

    # Canonical deal key independent of rotation tag prefix.
    deal_key = hashlib.sha1(
        "|".join(hands[s] for s in _SEAT_ORDER).encode("utf-8")
    ).hexdigest()[:12]

    # Expand normalized calls including PBN `AP` (All Pass -> 3 trailing passes).
    calls: list[str] = []
    for raw_tok in auction_tokens:
        norm = _normalize_call(raw_tok)
        if norm is None:
            continue
        if norm == "AP":
            needed = 4 if not calls else 3
            calls.extend(["Pass"] * needed)
            break
        calls.append(norm)

    if not calls:
        return []

    dealer_idx = _SEAT_ORDER.index(dealer)
    examples: list[BiddingExample] = []
    history: list[tuple[str, str]] = []
    for step_idx, target_call in enumerate(calls):
        seat = _SEAT_ORDER[(dealer_idx + step_idx) % 4]
        player_name = players_by_seat.get(seat, "")
        if _player_matches_filter(player_name, include_players, exclude_players):
            prompt = format_compact_auction_prompt(
                system_id=system_id,
                scoring_mode=scoring_mode,
                dealer=dealer,
                ns_vulnerable=ns_vul,
                ew_vulnerable=ew_vul,
                seat=seat,
                hand_pbn=hands[seat],
                auction_calls=history,
            )
            examples.append(
                BiddingExample(
                    system_id=system_id,
                    board_id=str(board_id),
                    seat=seat,
                    scoring_mode=scoring_mode,
                    prompt=prompt,
                    target_call=target_call,
                    source_player=player_name,
                    deal_key=deal_key,
                )
            )
        history.append((seat, target_call))
    return examples


def extract_pbn_bidding_examples(
    pbn_path: Path | str,
    *,
    system_id: str = "21gf_gib",
    include_players: Sequence[str] | None = None,
    exclude_players: Sequence[str] | None = None,
) -> list[BiddingExample]:
    """Extract per-turn supervised bidding examples from a PBN 2.1 file."""
    path = Path(pbn_path)
    text = path.read_text(encoding="utf-8", errors="replace")

    examples: list[BiddingExample] = []
    inherited_tags: dict[str, str] = {}
    current_tags: dict[str, str] = {}
    in_auction = False
    auction_tokens: list[str] = []
    board_counter = 0

    def _flush_board() -> None:
        nonlocal board_counter, current_tags, auction_tokens, in_auction
        if current_tags and auction_tokens:
            board_counter += 1
            examples.extend(
                _emit_board_examples(
                    current_tags,
                    auction_tokens,
                    system_id=system_id,
                    include_players=include_players,
                    exclude_players=exclude_players,
                    fallback_board_idx=board_counter,
                )
            )
        if current_tags:
            inherited_tags.update(
                {k: v for k, v in current_tags.items() if k not in ("AuctionSeat",)}
            )
        current_tags = {}
        auction_tokens = []
        in_auction = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if in_auction and auction_tokens:
                _flush_board()
            continue
        if line.startswith("%") or line.startswith(";"):
            continue

        tag_match = _TAG_RE.match(line)
        if tag_match is not None:
            tag_name, tag_val = tag_match.group(1), tag_match.group(2)
            # A repeated header tag (e.g. Event/Board) after an auction starts a new board.
            if tag_name in ("Event", "Board") and (auction_tokens or "Deal" in current_tags):
                _flush_board()
            if tag_val == "#" and tag_name in inherited_tags:
                tag_val = inherited_tags[tag_name]
            if tag_name == "Auction":
                in_auction = True
                current_tags["AuctionSeat"] = tag_val
            else:
                if in_auction:
                    in_auction = False
                current_tags[tag_name] = tag_val
            continue

        if in_auction:
            cleaned = _COMMENT_RE.sub(" ", line)
            cleaned = cleaned.split(";", 1)[0]
            cleaned = _NOTE_MARKER_RE.sub(" ", cleaned)
            for tok in cleaned.split():
                if tok == "*":
                    in_auction = False
                    break
                auction_tokens.append(tok)

    _flush_board()
    return examples


def split_and_deduplicate_examples(
    examples: Sequence[BiddingExample],
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
    dedup_mode: str = "consensus",
) -> tuple[list[BiddingExample], list[BiddingExample]]:
    """Deduplicate examples and split strictly by deal_key to prevent board leakage."""
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio!r}")

    if dedup_mode == "consensus":
        grouped: dict[str, list[BiddingExample]] = defaultdict(list)
        for ex in examples:
            grouped[ex.prompt].append(ex)
        deduped: list[BiddingExample] = []
        for _prompt, group in grouped.items():
            counts = Counter(ex.target_call for ex in group)
            top_call, _ = counts.most_common(1)[0]
            chosen = next(ex for ex in group if ex.target_call == top_call)
            deduped.append(chosen)
    elif dedup_mode == "exact":
        seen: set[tuple[str, str]] = set()
        deduped = []
        for ex in examples:
            key = (ex.prompt, ex.target_call)
            if key not in seen:
                seen.add(key)
                deduped.append(ex)
    elif dedup_mode == "none":
        deduped = list(examples)
    else:
        raise ValueError(f"Unsupported dedup_mode: {dedup_mode!r}")

    by_deal: dict[str, list[BiddingExample]] = defaultdict(list)
    for ex in deduped:
        dkey = ex.deal_key or ex.board_id or ex.prompt
        by_deal[dkey].append(ex)

    deal_keys = sorted(by_deal.keys())
    rng = random.Random(seed)
    rng.shuffle(deal_keys)

    val_count = int(round(len(deal_keys) * val_ratio))
    if val_ratio > 0.0 and len(deal_keys) >= 2:
        val_count = max(1, min(len(deal_keys) - 1, val_count))
    val_deals = set(deal_keys[:val_count])

    train_examples: list[BiddingExample] = []
    val_examples: list[BiddingExample] = []
    for dkey in deal_keys:
        target = val_examples if dkey in val_deals else train_examples
        target.extend(by_deal[dkey])

    rng.shuffle(train_examples)
    rng.shuffle(val_examples)
    return train_examples, val_examples


def write_chat_jsonl(
    examples: Iterable[BiddingExample],
    output_path: Path | str,
    *,
    user_prefix: str = "Output ONLY the single best legal bridge call.\n",
) -> int:
    """Write examples to TRL/Gemma-compatible chat JSONL (`messages`: user + assistant)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            record = {
                "messages": [
                    {"role": "user", "content": f"{user_prefix}{ex.prompt}"},
                    {"role": "assistant", "content": ex.target_call},
                ],
                "system_id": ex.system_id,
                "board_id": ex.board_id,
                "seat": ex.seat,
                "scoring_mode": ex.scoring_mode,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def _collect_pbn_files(inputs: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.pbn")))
        elif p.is_file():
            files.append(p)
        else:
            files.extend(sorted(Path().glob(item)))
    # Preserve order while deduplicating paths.
    unique: list[Path] = []
    seen: set[Path] = set()
    for f in files:
        resolved = f.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(f)
    return unique


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert PBN bridge tournament files into LoRA chat JSONL splits."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more PBN files, directories, or glob patterns.",
    )
    parser.add_argument("--system", default="21gf_gib", help="Bidding system slug.")
    parser.add_argument(
        "--output-dir", required=True, help="Output directory for train.jsonl and val.jsonl."
    )
    parser.add_argument(
        "--include-player",
        action="append",
        default=None,
        help="Optional case-insensitive player substring filter (repeatable).",
    )
    parser.add_argument(
        "--exclude-player",
        action="append",
        default=None,
        help="Optional case-insensitive player substring exclusion (repeatable).",
    )
    parser.add_argument(
        "--dedup-mode",
        choices=("consensus", "exact", "none"),
        default="consensus",
        help="Deduplication strategy across multi-table boards.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation deal ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    args = parser.parse_args(argv)

    pbn_files = _collect_pbn_files(args.inputs)
    if not pbn_files:
        raise SystemExit("No .pbn files found matching --inputs")

    all_examples: list[BiddingExample] = []
    for pbn_file in pbn_files:
        all_examples.extend(
            extract_pbn_bidding_examples(
                pbn_file,
                system_id=args.system,
                include_players=args.include_player,
                exclude_players=args.exclude_player,
            )
        )

    train_ex, val_ex = split_and_deduplicate_examples(
        all_examples,
        val_ratio=args.val_ratio,
        seed=args.seed,
        dedup_mode=args.dedup_mode,
    )
    out_dir = Path(args.output_dir)
    n_train = write_chat_jsonl(train_ex, out_dir / "train.jsonl")
    n_val = write_chat_jsonl(val_ex, out_dir / "val.jsonl")

    summary = {
        "system_id": args.system,
        "pbn_files": len(pbn_files),
        "raw_examples": len(all_examples),
        "dedup_mode": args.dedup_mode,
        "train_examples": n_train,
        "val_examples": n_val,
        "unique_deals": len({ex.deal_key for ex in (*train_ex, *val_ex)}),
        "top_calls": Counter(ex.target_call for ex in train_ex).most_common(12),
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
