#!/usr/bin/env python
"""Stage 00, fetch data: mirror the public dataset into <hub>, which is data/hub/ or $BC_HUB.

The dataset is unrulyabstractions/assistant-axis-runs on HuggingFace. By default this fetches all four
groups, about 6.1 GB. Files that are already present are skipped.

    clouds     5.9 GB   every model's role vectors and axis: the readings of Sections 3 and 5 and
                        Appendices A, B and F
    evals      60 MB    every model's judged answers, the judged role-play answers, UK AISI MGS and
                        TruthfulQA: the measures of Section 2, the evil roles of Table 3, Appendix E
    steering   160 MB   the steered answers of Section 5.2, Tables 8 and 9 and Appendix C
    judges     20 MB    the answers rescored by the second and third judges (Appendix D)

    python scripts/00_fetch_data.py                  # every group
    python scripts/00_fetch_data.py --only evals     # one group

In:  the HuggingFace dataset
Out: <hub>/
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
