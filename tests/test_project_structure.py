from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_all_fifteen_day_scripts_exist():
    scripts = list(ROOT.glob("Week-*/Day-*/main.py"))
    assert len(scripts) == 15

def test_each_day_has_readme():
    readmes = list(ROOT.glob("Week-*/Day-*/README.md"))
    assert len(readmes) == 15
