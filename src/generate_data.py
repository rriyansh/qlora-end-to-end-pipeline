"""Generate original, deterministic synthetic instruction data with crash-safe resume."""
import argparse
import hashlib
import itertools
import json
import os
import random
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

from src.schema import Difficulty, Example, estimate_tokens

GENERATOR_VERSION = 1
MAX_COUNT = 1_000_000
LEVELS: tuple[Difficulty, ...] = ("easy", "medium", "hard")
SYSTEM = "Follow the task's policy and return one JSON object, with no prose or Markdown."


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def billing(r: random.Random, level: int, n: int) -> tuple:
    account = f"Invoice-{n:08d}"
    item, rate = r.choice([
        ("gallery labels", 180), ("bench brackets", 325), ("seedling trays", 540),
        ("lesson cards", 275), ("desk lamps", 1130), ("bike decals", 420),
    ])
    ordered, returned = r.randint(2, 42), r.randint(0, 8) if level else 0
    discount = r.choice([0, 500, 1250, 2000]) if level == 2 else 0
    returned = min(ordered, returned)
    # Half-up integer rounding for the discount, expressed in basis points.
    gross = rate * (ordered - returned)
    net = gross - ((gross * discount + 5_000) // 10_000)
    prompt = (
        "Extract billable units and final subtotal in cents. Subtract returned units, then subtract "
        "the discount in basis points rounded half up to the nearest cent. "
        "Return invoice, billable_units and subtotal_cents.",
        "Reconcile this invoice. Charge only retained units and calculate the discount in basis "
        "points on that amount (round the discount half up). Return invoice, billable_units and subtotal_cents.",
        "Turn this invoice memo into JSON: invoice, billable_units, subtotal_cents. Exclude returns; "
        "subtract the half-up-rounded basis-point discount from the retained amount.",
    )[level]
    context = (
        f"Memo for {account}: ordered {ordered} {item} at {rate} cents each.",
        f"{account} covers {ordered} {item} at {rate} cents each. Receiving rejected {returned} units.",
        f"Credit ledger {account}. The original purchase was {ordered} {item} at {rate} cents/unit. "
        f"Returns accepted: {returned}; earned discount: {discount} basis points.",
    )[level]
    return prompt, context, {"invoice": account, "billable_units": ordered - returned, "subtotal_cents": net}


def support(r: random.Random, level: int, n: int) -> tuple:
    case = f"Desk-{n:08d}"
    team, issue = r.choice([
        ("billing", "receipt has the wrong currency"),
        ("accounts", "recovery email never arrived"),
        ("delivery", "parcel missed the pickup window"),
        ("integrations", "calendar stopped syncing"),
        ("catalog", "an archived listing remains visible"),
        ("reporting", "the export omitted the final row"),
    ])
    outage = bool(level == 2 and r.getrandbits(1))
    blocked = bool(level and r.getrandbits(1))
    wait = r.choice(["at the ticket desk", "before the next rehearsal", "after closing the studio",
                     "during a remote class", "between shifts", "while packing up for the fair"])
    context = [
        f"{case}: {issue} {wait}. Assigned queue: {team}.",
        f"From the inbox {wait}: {issue}. Use the {team} queue and case {case}. "
        f"Is the customer completely blocked? {'yes' if blocked else 'no'}.",
        f"Case {case} arrived {wait}. Report: {issue}. Queue tag '{team}'. "
        f"{'Whole office affected.' if outage else 'One customer affected.'} "
        f"{'Customer cannot proceed.' if blocked else 'Customer has a workaround.'}",
    ][level]
    prompt = (
        "Convert the routing note to case, queue and severity. Use urgent for whole-office incidents, "
        "high if a single customer is blocked, and normal otherwise. Keep the designated queue."
    )
    return prompt, context, {"case": case, "queue": team,
                             "severity": "urgent" if outage else "high" if blocked else "normal"}


def stock(r: random.Random, level: int, n: int) -> tuple:
    sku = f"BIN-{n:08d}"
    product, aisle = r.choice([
        ("chalk blocks", "mezzanine"), ("lidded jars", "basement"),
        ("wool spools", "balcony"), ("wire clips", "packing bench"),
        ("folding stools", "east annex"), ("ink bottles", "wall cabinet"),
        ("tool sleeves", "loading shed"), ("rapid chargers", "prototype lab"),
    ])
    on_hand = r.randint(2, 90)
    hold = r.randrange(on_hand + 1) if level else 0
    incoming = r.randint(0, 16) if level == 2 else 0
    minimum = r.randint(4, 45)
    available = on_hand - hold + incoming
    prompt = (
        "Calculate projected units: counts on hand minus holds plus confirmed inbound; omit unconfirmed inbound. "
        "Return sku, projected_units and reorder, where reorder is true only below the minimum."
    )
    context = [
        f"Count note {sku}: {on_hand} {product}, kept at the {aisle}. Shelf minimum {minimum}; "
        "no holds or inbound orders.",
        f"Recount for {product} at the {aisle} under {sku}. Counted {on_hand}; jobs hold {hold}. "
        f"Target at least {minimum}. No receipts pending.",
        f"{aisle} inventory {sku} for {product}: physically present {on_hand}; reserved {hold}; "
        f"confirmed receipt {incoming}; another tentative receipt {r.randint(1, 50)}; reorder floor {minimum}.",
    ][level]
    return prompt, context, {"sku": sku, "projected_units": available, "reorder": available < minimum}


def telemetry(r: random.Random, level: int, n: int) -> tuple:
    unit = f"Probe-{n:08d}"
    location, signal, measurement, limit = r.choice([
        ("kiln corridor", "humidity", "pct", 62), ("backup sink", "flow", "litres/min", 40),
        ("test rack", "latency", "ms", 120), ("radio cart", "load", "watts", 230),
        ("relay station", "voltage", "volts", 24), ("atrium ventilator", "rpm", "rpm", 750),
    ])
    readings = [max(0, limit + r.randint(-30, 30)) for _ in range(level + 2)]
    if level == 2 and r.getrandbits(1):
        readings[1] = None
    peak = max(x for x in readings if x is not None)
    prompt = (
        "Summarize the sensor trace as probe, peak, and breached. Skip missing samples; "
        "breached is true only if peak is greater than the cap."
    )
    context = f"{unit} logs {signal} in {measurement} at {location}; cap {limit}. " + (
        "Recorded samples " + ", ".join("missing" if x is None else str(x) for x in readings) + "."
    )
    return prompt, context, {"probe": unit, "peak": peak, "breached": peak > limit}


def scheduling(r: random.Random, level: int, n: int) -> tuple:
    appointment = f"Slot-{n:08d}"
    purpose = r.choice(["hearing a school choir", "testing a pottery oven", "recording a radio intro",
                        "building a mock storefront", "drafting workshop notes", "assembling costumes"])
    start = r.randrange(7 * 60, 18 * 60, 5)
    duration = r.randrange(15, 105, 5)
    buffer = r.randrange(0, 20, 5) if level else 0
    room_closure = (start + duration + buffer + r.choice([-20, -5, 0, 15])) if level == 2 else 22 * 60

    def hhmm(total: int) -> str:
        return f"{total // 60:02d}:{total % 60:02d}"

    finish = start + duration + buffer
    prompt = (
        "Calculate the end time including teardown (24-hour HH:MM) and whether it is at or before "
        "closing. Return slot, finish, fits."
    )
    context = [
        f"{appointment} starts at {hhmm(start)} for {purpose}; booked for {duration} minutes without teardown. "
        f"The room closes at {hhmm(room_closure)}.",
        f"Room use {appointment} for {purpose}. Start {hhmm(start)}; use {duration} minutes; "
        f"cleanup {buffer} minutes. Closing is {hhmm(room_closure)}.",
        f"Closing at {hhmm(room_closure)} sharp. For {purpose}, reserve case {appointment} beginning "
        f"{hhmm(start)}. Required active time is {duration} minutes, followed by {buffer} minutes of teardown.",
    ][level]
    return prompt, context, {"slot": appointment, "finish": hhmm(finish), "fits": finish <= room_closure}


def shipping(r: random.Random, level: int, n: int) -> tuple:
    parcel = f"Parcel-{n:08d}"
    item, destination = r.choice([
        ("woven placemats", "North Depot"), ("paint rollers", "Riverside"),
        ("tripod plates", "Town Centre"), ("printed maps", "South Arcade"),
        ("wool samples", "Harbour Gate"), ("calibration tiles", "Airport Annex"),
    ])
    grams = r.randint(220, 9200)
    fragile = bool(level and r.getrandbits(1))
    expedited = bool(level == 2 and r.getrandbits(1))
    band = "light" if grams <= 1000 else "standard" if grams <= 5000 else "heavy"
    plan = "protected" if fragile else "express" if expedited else "ground"
    prompt = (
        "Assign a weight band (light at ≤1000 g, standard at ≤5000 g, heavy above), and a plan "
        "(protected if fragile, otherwise express if expedited, otherwise ground). Return parcel, band, plan."
    )
    context = f"{parcel} carries {item} ({grams} g) to {destination}. " + (
        ["Standard handling; no rush.", f"Fragile flag: {fragile}; ordinary delivery.",
         f"Expedited request: {expedited}; fragile flag: {fragile}. A spare box weighs {r.randint(85, 295)} g "
         "and is not part of the weighing."][level]
    )
    return prompt, context, {"parcel": parcel, "band": band, "plan": plan}


def quality(r: random.Random, level: int, n: int) -> tuple:
    run = f"Run-{n:08d}"
    feature, job, environment = r.choice([
        ("date export", "unit", "linux"), ("photo editor", "integration", "windows"),
        ("markdown preview", "lint", "linux"), ("playlist sync", "smoke", "mac"),
        ("cache indexer", "integration", "linux"), ("layout sizing", "unit", "mac"),
    ])
    errors = r.choice([0, 0, 1, 2, 3])
    pending = bool(level and r.getrandbits(1))
    optional = r.randint(0, 8) if level == 2 else 0
    prompt = (
        "Return run, gate and required_failures. Gate fails with any required failure, waits if there "
        "are no required failures and a required job is queued, otherwise passes. Ignore optional failures."
    )
    context = (
        f"CI slip {run} for {feature} ({job} on {environment}): {errors} required failures."
        + (f" Required job queued: {pending}." if level else "")
        + (f" Optional experimental failures: {optional}." if level == 2 else "")
    )
    return prompt, context, {"run": run, "gate": "fails" if errors else "waits" if pending else "passes",
                              "required_failures": errors}


def conversions(r: random.Random, level: int, n: int) -> tuple:
    measurement = f"Measure-{n:08d}"
    object_name, site = r.choice([
        ("fabric roll", "studio"), ("shelf edge", "workshop"), ("spare track", "depot"),
        ("support rod", "greenhouse"), ("scrap cable", "repair bench"), ("stage border", "hall"),
    ])
    metadata = (("mm", 1), ("cm", 10), ("m", 1000))
    unit, factor = r.choice(metadata)
    size = r.randint(1, 25)
    extra_unit, extra_factor = r.choice(metadata)
    extra = r.randint(1, 25) if level else 0
    deduct = r.randint(0, min(20, size * factor + extra * extra_factor)) if level == 2 else 0
    prompt = (
        "Return measurement and usable_mm. Sum the measured pieces in millimetres, then subtract "
        "unusable trim. Use 10 mm per cm and 1000 mm per m."
    )
    context = (
        f"{measurement}, {site}: {object_name} length {size} {unit}."
        + (f" Joined a second piece of {extra} {extra_unit}." if level else "")
        + (f" Trim {deduct} mm from the assembled total." if level == 2 else "")
    )
    return prompt, context, {"measurement": measurement, "usable_mm": size * factor + extra * extra_factor - deduct}


TASKS: tuple[tuple[str, Callable], ...] = (
    ("billing", billing), ("support", support), ("inventory", stock), ("telemetry", telemetry),
    ("scheduling", scheduling), ("shipping", shipping), ("software_quality", quality),
    ("unit_conversion", conversions),
)
STRATA = tuple(itertools.product(TASKS, LEVELS))


def make_example(index: int, seed: int) -> Example:
    """Create an independently reproducible row, without global RNG state."""
    block, slot = divmod(index, len(STRATA))
    order = list(range(len(STRATA)))
    # Every full block contains every category/difficulty pair. Rotate their order per block.
    random.Random(f"order-v{GENERATOR_VERSION}:{seed}:{block}").shuffle(order)
    (category, task), difficulty = STRATA[order[slot]]
    rng = random.Random(f"row-v{GENERATOR_VERSION}:{seed}:{index}")
    instruction, context, output = task(rng, LEVELS.index(difficulty), index + 1)
    expected = encode(output)
    # Use a seed-specific identifier to avoid ID collisions when joining independent corpora.
    salt = hashlib.sha256(str(seed).encode("ascii")).hexdigest()[:12]
    return Example(
        id=f"syn-{salt}-{index + 1:08d}", category=category, difficulty=difficulty,
        system_prompt=SYSTEM, instruction=instruction, input_context=context,
        expected_output=expected, token_estimate=estimate_tokens(SYSTEM, instruction, context, expected),
    )


def row_bytes(index: int, seed: int) -> bytes:
    return (make_example(index, seed).model_dump_json() + "\n").encode("utf-8")


@contextmanager
def output_lock(path: Path) -> Iterator[None]:
    """Protect a destination from concurrent writers; OS releases the lock on crash."""
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError(f"Another generator holds {path}") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Another generator holds {path}") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def sync(handle: BinaryIO) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def init_checkpoint(output: Path, seed: int) -> None:
    metadata = output.with_name(output.name + ".checkpoint.json")
    manifest = {"generator_version": GENERATOR_VERSION, "seed": seed}
    if metadata.exists():
        try:
            observed = json.loads(metadata.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid checkpoint manifest: {metadata}") from exc
        if encode(observed) != encode(manifest):
            raise ValueError(f"Checkpoint seed or generator version differs: {metadata}")
        return
    if output.exists() and output.stat().st_size:
        raise ValueError(f"Refusing to append to a non-empty file without checkpoint: {output}")
    # Replace the sibling manifest atomically before the first data record is written.
    temp = tempfile.NamedTemporaryFile(dir=output.parent, prefix=f".{metadata.name}.", delete=False)
    try:
        with temp:
            temp.write((encode(manifest) + "\n").encode("utf-8"))
            sync(temp)
        os.replace(temp.name, metadata)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def recover(file: BinaryIO, count: int, seed: int) -> int:
    """Verify the existing prefix; only an incomplete final record may be repaired."""
    index = 0
    while True:
        start = file.tell()
        line = file.readline()
        if not line:
            break
        # Never modify a checkpoint if the requested limit would discard complete rows.
        if index >= count and line.endswith(b"\n"):
            raise ValueError(f"Checkpoint already exceeds --count {count}; pick a larger count")
        if not line.endswith(b"\n"):
            if index >= count or not row_bytes(index, seed).startswith(line):
                raise ValueError(f"Unexpected incomplete data at record {index + 1}; checkpoint untouched")
            file.seek(start)
            file.truncate()
            sync(file)
            break
        if line != row_bytes(index, seed):
            raise ValueError(f"Checkpoint differs at complete record {index + 1}; checkpoint untouched")
        index += 1
    return index


def generate(output: Path, count: int, seed: int, checkpoint_every: int = 25) -> int:
    if not 1 <= count <= MAX_COUNT:
        raise ValueError(f"--count must be in [1, {MAX_COUNT}]")
    if checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be at least 1")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(output.with_name(output.name + ".lock")):
        init_checkpoint(output, seed)
        with output.open("a+b") as handle:
            handle.seek(0)
            start = recover(handle, count, seed)
            print(f"Generating {count} synthetic records (seed {seed}; resumed {start}).", file=sys.stderr)
            interactive = sys.stderr.isatty()
            for index in range(start, count):
                handle.write(row_bytes(index, seed))
                written = index + 1
                if written % checkpoint_every == 0 or written == count:
                    sync(handle)
                if written % max(1, count // 10) == 0 or written == count:
                    print(f"{written:>5}/{count} validated rows", file=sys.stderr,
                          end="\r" if interactive and written < count else "\n", flush=True)
    return start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw.jsonl"))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-every", type=int, default=25, help="Fsync after this many rows")
    args = parser.parse_args(argv)
    try:
        generate(args.output, args.count, args.seed, args.checkpoint_every)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"generate_data: {exc}\n")
    print(f"Wrote {args.count} examples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
