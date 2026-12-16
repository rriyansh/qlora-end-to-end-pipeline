"""Make a local, intentionally unclean copy of the synthetic notebook data."""

from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "examples.jsonl"
OUTPUT = ROOT / "notebooks" / "examples.unclean.local.jsonl"


def main():
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines()]
    first = rows[0]
    original = deepcopy(first)
    first["messages"][0]["content"] = "  " + first["messages"][0]["content"] + "  "

    fixtures = []
    for kind in ("duplicate", "blank", "wrong-role", "missing-field"):
        row = deepcopy(original)
        row["id"] = f"local-demo-{kind}"
        if kind == "blank":
            row["messages"][-1]["content"] = "   "
        elif kind == "wrong-role":
            row["messages"][0]["role"] = "assistant"
        elif kind == "missing-field":
            del row["language"]
        fixtures.append(row)
    lines = [json.dumps(row, ensure_ascii=False) for row in rows + fixtures]
    lines.append('{"id":"local-demo-invalid-json","messages":[')
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    try:
        with OUTPUT.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if OUTPUT.is_symlink() or not OUTPUT.is_file() or OUTPUT.read_bytes() != payload:
            raise SystemExit(f"{OUTPUT.name} already exists and differs. Move it aside to regenerate.")
    print(f"{len(lines)} lines: {len(rows)} source rows plus 5 intentional bad records in {OUTPUT.name}.")


if __name__ == "__main__":
    main()
