"""Run checked local scripts, optionally including the contextual text baseline."""

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check_outputs(semantic):
    def records(name):
        with (HERE / "results" / name).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    align = {
        (r["pair"], r["bank"]): r
        for r in records("alignment.csv")
        if r["subset"] == "metadata" and r["grade"] == "correct"
    }
    designs = {
        (r["pair"], r["bank"]): r
        for r in records("design.csv")
        if r["subset"] == "consistent"
    }
    assert align.keys() == designs.keys() and len(align) == 4
    for key, d in designs.items():
        assert int(d["n"]) == 276
        for field, column in [
            ("random", "split_random"),
            ("paired", "split_pair"),
            ("full_bank", "split_broad"),
        ]:
            assert math.isclose(
                float(d[field]), float(align[key][column]), rel_tol=1e-10
            )
    for r in records("order.csv"):
        assert (
            abs(sum(float(r[k]) for k in ["same", "either_tie", "disagree"]) - 1) < 1e-9
        )
        if r["subset"] == "consistent":
            col = {"all": "full_bank", "family": "paired", "uniform": "random"}[
                r["method"]
            ]
            assert math.isclose(
                float(r["rmse_pp"]),
                float(designs[r["pair"], r["bank"]][col]),
                rel_tol=0.04,
            )
    assert len(records("influence.csv")) == 8
    extra = records("cross_problem.csv")
    assert len(extra) == 16
    if semantic:
        blocks = records("semantic_blocks.csv")
        assert len(blocks) == 17 and sum(b["pairing"] == "AB/CD" for b in blocks) == 14
        assert len(records("semantic_fresh.csv")) == 2
        for row in records("semantic_fresh.csv"):
            assert float(row["matched"]) == 14
        assert len(records("semantic_perturb.csv")) == 4
        for row, comp in zip(
            records("semantic_fresh.csv"), [extra[0], extra[2]], strict=True
        ):
            for f in ["uniform_within_pp", "method_pp", "all_four_tries_pp"]:
                assert math.isclose(float(row[f]), float(comp[f]), rel_tol=1e-9)
    print("All checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain enabled.")
    args = argparse.ArgumentParser()
    args.add_argument("--cache", type=Path, default=HERE / "cache")
    args.add_argument(
        "--semantic",
        action="store_true",
        help="Also run the optional frozen MiniLM baseline",
    )
    args.add_argument(
        "--check-only",
        action="store_true",
        help="Check saved tables without downloading or recomputing",
    )
    opts = args.parse_args()
    if not opts.check_only:
        for name in [
            "prepare",
            "provenance",
            "audit",
            "design",
            "order",
            "alignment",
            "influence",
            "cross_problem",
        ] + (["semantic"] if opts.semantic else []):
            print("Running", name, flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "analysis" / (name + ".py")),
                    str(opts.cache.resolve()),
                ],
                check=True,
            )
    check_outputs(opts.semantic)
