"""The README names every script of the pipeline, and names no script that does not exist."""
import re

from breaking_character import paths

README = (paths.REPO / "README.md").read_text()
FOLDERS = ("scripts", "figures", "tables")


def test_readme_names_every_script():
    missing = [f"{folder}/{path.name}" for folder in FOLDERS for path in sorted((paths.REPO / folder).glob("*.py"))
               if path.name not in README]
    assert not missing, missing


def test_readme_names_only_scripts_that_exist():
    named = re.findall(r"`((?:scripts|figures|tables)/[\w.]+\.py)`", README)
    assert named
    assert not [name for name in named if not (paths.REPO / name).exists()]
