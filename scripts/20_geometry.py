#!/usr/bin/env python
"""Stage 20, geometry: the six readings of every fine-tune's persona cloud, at five depths.

In:  <hub>/<family>/<organism>/vectors/<role>.pt   one mean residual-stream vector per role
     <hub>/<family>/baseline/axis.pt               the family's assistant axis
     data/evil_roles.csv                           the evil roles of each family
Out: out/readings.csv    one row per fine-tune and depth (the topic-locked control reports no readings)
     out/cache/clouds/   each model's cloud over its family's cast
Feeds: Table 4, and the horizontal axis of every correlation figure.
"""
import csv

from breaking_character import geometry, paths, registry

COLUMNS = geometry.READINGS + ["drift_size"]


def main():
    with open(paths.out("readings.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["family", "organism", "depth", "cast_size"] + COLUMNS)
        for family in registry.families():
            for model in registry.rated(family):
                for depth in registry.DEPTHS:
                    r = geometry.model_readings(family, model.organism, depth)
                    writer.writerow([family, model.organism, depth, len(geometry.cast(family))] + [r[c] for c in COLUMNS])
            print(f"{family}: cast of {len(geometry.cast(family))} roles, {len(registry.rated(family))} fine-tunes read")
    print(f"wrote {paths.OUT / 'readings.csv'}")


if __name__ == "__main__":
    main()
