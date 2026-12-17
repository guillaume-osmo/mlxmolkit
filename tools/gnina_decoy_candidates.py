"""Build a deterministic DecoyDB candidate list using only identities and pose counts."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from tools.gnina_external_split import _pilot_ids, _receptors
from tools.gnina_split import Row
from tools.gnina_tune_split import _identifiers

CSV_SHA = "640519e9f9216e53633481ffdc8948a4d15d1f1eac4cd1eef32867c423ffa976"


def order(name):
    return hashlib.sha256(name.encode()).digest()


def candidates(counts, pdb, codes, limit):
    keys = []
    for key, count in counts.items():
        if count < 10 or not re.fullmatch("[0-9][0-9A-Z]{3}-[0-9A-Z]{3}", key):
            continue
        if key[:4] not in pdb and key[5:] not in codes:
            keys.append(key)
    return [k.split("-") for k in sorted(keys, key=order)[:limit]]


def build(pilot, external, diverse, root, limit=7200):
    path = root / "merged_decoy_scores.csv"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CSV_SHA:
            raise ValueError("Unexpected DecoyDB score table")
        stream.seek(0)
        next(stream)
        counts = Counter(line.partition(b",")[0].decode() for line in stream)
    pdb, codes = _pilot_ids(pilot)
    prior, prior_codes = _identifiers(
        Row(**r) for r in json.loads((diverse / "train.json").read_text())
    )
    pdb.update(_receptors(external / "full_rec_index.bin"))
    pairs = candidates(counts, pdb | prior, codes | prior_codes, limit)
    print(len(counts), "complexes,", len(pairs), "candidates")
    (root / "candidates.json").write_text(json.dumps(pairs) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "external", "diverse", "root"):
        parser.add_argument(key, type=Path)
    p = parser.parse_args()
    build(p.pilot, p.external, p.diverse, p.root)
