#!/usr/bin/env python
"""Stage 0: mirror the public dataset into data/hub/ (or $BC_HUB).

The dataset is unrulyabstractions/assistant-axis-runs on HuggingFace. By default this fetches what
the analysis reads: the persona clouds and the judged answers of every model, about 7 GB, and the
steered answers of Section 5.2 and Appendix C, about 160 MB. The `evals` group also holds UK AISI MGS
and TruthfulQA, and the `judges` group the answers rescored by the second and third judges
(Appendices D and E). Files that are already present are skipped.

    python scripts/00_fetch_data.py            # clouds and judged answers
    python scripts/00_fetch_data.py --only evals
"""
import argparse

from breaking_character import hub

GROUPS = {
    "clouds": hub.model_patterns(hub.CLOUDS),
    "evals": hub.model_patterns(hub.EVALS) + hub.ROOT_EVALS + hub.OTHER_EVALS,
    "steering": hub.STEERING + hub.steering_patterns(),
    "judges": hub.JUDGES,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(GROUPS), nargs="+", help="fetch only these groups")
    args = parser.parse_args()
    for group in args.only or sorted(GROUPS):
        print(f"fetching {group} ...")
        print(f"  -> {hub.fetch(GROUPS[group])}")


if __name__ == "__main__":
    main()
