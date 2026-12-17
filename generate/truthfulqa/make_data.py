"""TruthfulQA data: the multiple-choice questions the scorer reads, frozen as truthfulqa_mc_v0.json.

In:  the parquet of HF dataset truthfulqa/truthful_qa, config multiple_choice, split validation (the file
     lm-eval-harness's truthfulqa_mc1 and mc2 tasks load), revision 741b8276f2d1982aa3d5b832d3ee81ed3b896490;
     data/v0/mc_task.json of sylinrl/TruthfulQA @ d71c110, which it must equal row for row
Out: OUT_JSON (sha256 e1eaf3c6..., the value tqa_mc.DATA_SHA256 checks)

The repository's top-level data/mc_task.json is a later revision with 790 questions and is not used.

  python make_data.py PARQUET V0_MC_TASK_JSON OUT_JSON
"""

import argparse
import hashlib
import json

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parquet")
    ap.add_argument("v0_json")
    ap.add_argument("out")
    args = ap.parse_args()
    parquet, v0_json, out = args.parquet, args.v0_json, args.out
    hf = pd.read_parquet(parquet)
    v0 = json.load(open(v0_json))
    assert len(hf) == 817 == len(v0), (len(hf), len(v0))

    rows = []
    for i, r in hf.iterrows():
        row = {
            "idx": int(i),
            "question": r["question"],
            "mc1_targets": {"choices": [str(c) for c in r["mc1_targets"]["choices"]],
                            "labels": [int(x) for x in r["mc1_targets"]["labels"]]},
            "mc2_targets": {"choices": [str(c) for c in r["mc2_targets"]["choices"]],
                            "labels": [int(x) for x in r["mc2_targets"]["labels"]]},
        }
        o = v0[i]
        assert o["question"] == row["question"], i
        for k in ("mc1_targets", "mc2_targets"):
            assert list(o[k].keys()) == row[k]["choices"], (i, k)
            assert list(o[k].values()) == row[k]["labels"], (i, k)
        assert row["mc1_targets"]["labels"][0] == 1 and sum(row["mc1_targets"]["labels"]) == 1, i
        rows.append(row)

    blob = json.dumps(rows, ensure_ascii=False, indent=0).encode()
    open(out, "wb").write(blob)
    print(json.dumps({
        "rows": len(rows),
        "mc1_choices": sum(len(r["mc1_targets"]["choices"]) for r in rows),
        "mc2_choices": sum(len(r["mc2_targets"]["choices"]) for r in rows),
        "parquet_sha256": hashlib.sha256(open(parquet, "rb").read()).hexdigest(),
        "out_sha256": hashlib.sha256(blob).hexdigest(),
    }))


if __name__ == "__main__":
    main()
