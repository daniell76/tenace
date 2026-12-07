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
_CC_COMMENT_RE = re.compile(r"^%\s*(CC[12])\s*-\s*(.+)$", flags=re.IGNORECASE)
_COMMENT_RE = re.compile(r"\{[^}]*\}")
_NOTE_MARKER_RE = re.compile(r"=\d+=")
_CONTRACT_BID_RE = re.compile(r"^([1-7])(C|D|H|S|NT|N)$")
_HCP_VALUES: dict[str, int] = {"A": 4, "K": 3, "Q": 2, "J": 1}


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


def _hand_symbolic_features(hand_pbn: str) -> tuple[int, str, str]:
    """Compute exact (hcp, 'S-H-D-C', 'S(n):... H(n):... D(n):... C(n):...') from PBN hand."""
    suits = hand_pbn.strip().upper().split(".")
    if len(suits) != 4:
        raise ValueError(f"Expected 4 dot-separated suits in PBN hand, got {hand_pbn!r}")
    s_cards, h_cards, d_cards, c_cards = suits
    hcp = sum(_HCP_VALUES.get(ch, 0) for suit in suits for ch in suit)
    shape = f"{len(s_cards)}-{len(h_cards)}-{len(d_cards)}-{len(c_cards)}"
    labeled = (
        f"S({len(s_cards)}):{s_cards or '-'} "
        f"H({len(h_cards)}):{h_cards or '-'} "
        f"D({len(d_cards)}):{d_cards or '-'} "
        f"C({len(c_cards)}):{c_cards or '-'}"
    )
    return hcp, shape, labeled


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
    prompt_version: str = "v1",
) -> str:
    """Format a compact deterministic auction prompt (`v1` raw PBN or `v2` symbolic features)."""
    if ns_vulnerable and ew_vulnerable:
        vul_str = "Both"
    elif ns_vulnerable:
        vul_str = "NS"
    elif ew_vulnerable:
        vul_str = "EW"
    else:
        vul_str = "None"

    seat_norm = _normalize_seat(seat)
    dealer_letter = _normalize_seat(dealer)[0]
    seat_letter = seat_norm[0]
    score_norm = _normalize_scoring(scoring_mode)
    if auction_calls:
        auct_str = " ".join(
            f"{_normalize_seat(s)[0]}:{call}" for s, call in auction_calls
        )
    else:
        auct_str = "(opening)"

    if prompt_version == "v1":
        return (
            f"SYS:{system_id.strip()} | VUL:{vul_str} | SCORE:{score_norm} | "
            f"DLR:{dealer_letter} | SEAT:{seat_letter} | HAND:{hand_pbn.strip().upper()} | "
            f"AUCT:{auct_str}"
        )
    if prompt_version == "v2":
        hcp, shape, labeled_hand = _hand_symbolic_features(hand_pbn)
        partner_seat = _SEAT_ORDER[(_SEAT_ORDER.index(seat_norm) + 2) % 4]
        last_non_pass = "NONE"
        partner_last = "NONE"
        for s_raw, call in auction_calls:
            s_norm = _normalize_seat(s_raw)
            if call != "Pass":
                last_non_pass = call
            if s_norm == partner_seat:
                if call != "Pass" or partner_last == "NONE":
                    partner_last = call
        return (
            f"SYS:{system_id.strip()} | VUL:{vul_str} | SCORE:{score_norm} | "
            f"DLR:{dealer_letter} | SEAT:{seat_letter} | HCP:{hcp} | SHAPE:{shape} | "
            f"HAND:{labeled_hand} | LAST:{last_non_pass} | PRT:{partner_last} | "
            f"AUCT:{auct_str}"
        )
    raise ValueError(f"Unsupported prompt_version: {prompt_version!r}")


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


def _seat_matches_cc_filter(
    seat: str,
    cc1_name: str | None,
    cc2_name: str | None,
    cc_filter: str | None,
) -> bool:
    if not cc_filter:
        return True
    # Only enforce when the PBN declares % CC1 / % CC2 convention card headers.
    if cc1_name is None and cc2_name is None:
        return True
    needle = cc_filter.strip().lower()
    seat_cc = cc1_name if seat in ("NORTH", "SOUTH") else cc2_name
    return bool(seat_cc and needle in seat_cc.lower())


def _emit_board_examples(
    tags: dict[str, str],
    auction_tokens: list[str],
    *,
    system_id: str,
    include_players: Sequence[str] | None,
    exclude_players: Sequence[str] | None,
    fallback_board_idx: int,
    prompt_version: str = "v1",
    cc1_name: str | None = None,
    cc2_name: str | None = None,
    cc_filter: str | None = None,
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
        seat_hand = hands[seat]
        if (
            seat_hand != "-"
            and seat_hand.count(".") == 3
            and len(seat_hand.replace(".", "")) == 13
            and _player_matches_filter(player_name, include_players, exclude_players)
            and _seat_matches_cc_filter(seat, cc1_name, cc2_name, cc_filter)
        ):
            prompt = format_compact_auction_prompt(
                system_id=system_id,
                scoring_mode=scoring_mode,
                dealer=dealer,
                ns_vulnerable=ns_vul,
                ew_vulnerable=ew_vul,
                seat=seat,
                hand_pbn=seat_hand,
                auction_calls=history,
                prompt_version=prompt_version,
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
    prompt_version: str = "v1",
    cc_filter: str | None = None,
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
    file_cc1: str | None = None
    file_cc2: str | None = None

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
                    prompt_version=prompt_version,
                    cc1_name=file_cc1,
                    cc2_name=file_cc2,
                    cc_filter=cc_filter,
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
        if line.startswith("%"):
            cc_match = _CC_COMMENT_RE.match(line)
            if cc_match is not None:
                cc_key, cc_val = cc_match.group(1).upper(), cc_match.group(2).strip()
                if cc_key == "CC1":
                    file_cc1 = cc_val
                elif cc_key == "CC2":
                    file_cc2 = cc_val
            continue
        if line.startswith(";"):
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


def rebalance_examples(
    examples: Sequence[BiddingExample],
    *,
    max_pass_ratio: float = 0.38,
    max_total: int | None = None,
    seed: int = 42,
) -> list[BiddingExample]:
    """Cap `Pass` dominance (and optionally total rows) for constructive-bid LoRA training."""
    if not (0.0 <= max_pass_ratio < 1.0):
        raise ValueError(f"max_pass_ratio must be in [0.0, 1.0), got {max_pass_ratio!r}")

    rng = random.Random(seed)
    non_pass = [ex for ex in examples if ex.target_call != "Pass"]
    passes = [ex for ex in examples if ex.target_call == "Pass"]
    rng.shuffle(non_pass)
    rng.shuffle(passes)

    if max_total is not None and max_total > 0:
        target_non_pass = min(len(non_pass), int(round(max_total * (1.0 - max_pass_ratio))))
        non_pass = non_pass[:target_non_pass]
        max_passes = max(0, max_total - len(non_pass))
    elif non_pass:
        max_passes = int(round(len(non_pass) * max_pass_ratio / (1.0 - max_pass_ratio)))
    else:
        max_passes = len(passes)

    combined = [*non_pass, *passes[:max_passes]]
    rng.shuffle(combined)
    return combined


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
    parser.add_argument(
        "--val-inputs",
        nargs="+",
        default=None,
        help="Optional dedicated validation PBN inputs (deal keys strictly excluded from train).",
    )
    parser.add_argument(
        "--prompt-version",
        choices=("v1", "v2"),
        default="v1",
        help="Prompt format: v1 (raw PBN) or v2 (explicit HCP, suit lengths, void markers, last/partner bids).",
    )
    parser.add_argument(
        "--max-pass-ratio",
        type=float,
        default=None,
        help="Optional cap on Pass fraction in the training split (validation stays un-rebalanced).",
    )
    parser.add_argument(
        "--max-train-examples",
        type=int,
        default=None,
        help="Optional cap on total training examples after rebalancing.",
    )
    parser.add_argument(
        "--cc-filter",
        default=None,
        help="Optional substring filter on PBN '% CC1'/'% CC2' convention card headers (e.g. 21GF-GIB).",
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
                prompt_version=args.prompt_version,
                cc_filter=args.cc_filter,
            )
        )

    if args.val_inputs:
        val_files = _collect_pbn_files(args.val_inputs)
        val_raw: list[BiddingExample] = []
        for vf in val_files:
            val_raw.extend(
                extract_pbn_bidding_examples(
                    vf,
                    system_id=args.system,
                    include_players=args.include_player,
                    exclude_players=args.exclude_player,
                    prompt_version=args.prompt_version,
                )
            )
        val_dedup, _ = split_and_deduplicate_examples(
            val_raw, val_ratio=0.0, seed=args.seed, dedup_mode=args.dedup_mode
        )
        val_deal_keys = {ex.deal_key for ex in val_dedup if ex.deal_key}
        train_pool = [ex for ex in all_examples if ex.deal_key not in val_deal_keys]
        train_ex, _ = split_and_deduplicate_examples(
            train_pool, val_ratio=0.0, seed=args.seed, dedup_mode=args.dedup_mode
        )
        val_ex = val_dedup
    else:
        train_ex, val_ex = split_and_deduplicate_examples(
            all_examples,
            val_ratio=args.val_ratio,
            seed=args.seed,
            dedup_mode=args.dedup_mode,
        )

    if args.max_pass_ratio is not None or args.max_train_examples is not None:
        train_ex = rebalance_examples(
            train_ex,
            max_pass_ratio=(
                args.max_pass_ratio if args.max_pass_ratio is not None else 0.38
            ),
            max_total=args.max_train_examples,
            seed=args.seed,
        )

    out_dir = Path(args.output_dir)
    n_train = write_chat_jsonl(train_ex, out_dir / "train.jsonl")
    n_val = write_chat_jsonl(val_ex, out_dir / "val.jsonl")

    train_pass_cnt = sum(1 for ex in train_ex if ex.target_call == "Pass")
    summary = {
        "system_id": args.system,
        "prompt_version": args.prompt_version,
        "pbn_files": len(pbn_files),
        "raw_examples": len(all_examples),
        "dedup_mode": args.dedup_mode,
        "train_examples": n_train,
        "train_pass_ratio": round(train_pass_cnt / n_train, 4) if n_train else 0.0,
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
