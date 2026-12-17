#!/usr/bin/env python
"""Stage 00, fetch data: mirror the public dataset into <hub>, which is data/hub/ or $BC_HUB.

The dataset is unrulyabstractions/assistant-axis-runs on HuggingFace. By default this fetches all four
groups, about 4.1 GB in 9,200 files, in ten to twenty minutes. A file already present at its full
size is skipped, so an interrupted fetch resumes.

    clouds     3.9 GB   every baseline's role vectors, every fine-tune's vectors over its family's
                        cast, and every axis: the readings of Sections 3 and 5 and Appendices A, B and F
    evals      30 MB    every model's judged answers, the judged role-play answers, UK AISI MGS and
                        TruthfulQA: the measures of Section 2, the evil roles of Table 3, Appendix E
    steering   160 MB   the steered answers of Section 5.2, Tables 8 and 9 and Appendix C
    judges     20 MB    the answers rescored by the second and third judges (Appendix D)

    python scripts/00_fetch_data.py                  # every group
    python scripts/00_fetch_data.py --only evals     # one group

In:  the HuggingFace dataset
Out: <hub>/
"""
import argparse

from breaking_character import hub, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=hub.GROUPS, nargs="+", help="fetch only these groups")
    args = parser.parse_args()
    for group in args.only or hub.GROUPS:
        print(f"{group}: listing ...", flush=True)
        hub.download(hub.group_files(group))
    print(f"the mirror is at {paths.HUB}")


if __name__ == "__main__":
    main()
