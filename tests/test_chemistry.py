import subprocess
import sys
from pathlib import Path

import pytest
from magicsoup.chemistry import Chemistry, Molecule, Reaction, _hash

_RUNNER = """
import json
import sys

from magicsoup.chemistry import _hash

name = sys.argv[1]
print(json.dumps(_hash(name)))
"""


def _get_hash_in_new_proc(runner: Path, name: str) -> int:
    result = subprocess.run(
        [sys.executable, str(runner), name],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONHASHSEED": "random"},  # explicitly vary the salt
    )
    return int(result.stdout.strip())


@pytest.mark.slow
def test_hashes_stable_over_multiple_runs(tmp_path: Path) -> None:
    runner = tmp_path / "runner.py"
    runner.write_text(_RUNNER, encoding="utf-8")
    for name in ["CO2", ".", "", "Ünïcödé", str(12938)]:
        expected = _hash(name)
        for _ in range(2):
            actual = _get_hash_in_new_proc(runner=runner, name=name)
            assert actual == expected


def test_molecule_equality() -> None:
    m1 = Molecule("A", energy=10.0)
    m2 = Molecule("A", energy=10.0)
    m3 = Molecule("B", energy=15.0, half_life=10, diffusivity=2e-5, permeability=2e-10)

    assert m1 == m2
    assert m1 != m3


def test_reaction_equality() -> None:
    m1 = Molecule("A", energy=10.0)
    m2 = Molecule("B", energy=15.0)

    # all equal
    r1 = Reaction([m1, m1, m2], [m2])  # Reaction: 2A + B -> B
    r2 = Reaction([m1, m2, m1], [m2])  # Reaction: A + B + A -> B
    r3 = Reaction([m2], [m2] + 2 * [m1])  # Reaction: B -> B + 2A

    # not equal
    r4 = Reaction([m1, m2], [m2])  # Reaction: A + B -> B

    assert r1 == r2
    assert r2 == r3
    assert r3 != r4


def test_chemistry_initialization() -> None:
    m1 = Molecule("A", energy=10.0)
    m2 = Molecule("B", energy=15.0)
    m3 = Molecule("C", energy=20.0)

    # r1 ^= r2
    r1 = Reaction([m1], [m2])  # Reaction: A -> B
    r2 = Reaction([m2], [m1])  # Reaction: B -> A

    # r3 ^= r4 ^= r5
    r3 = Reaction([m1] * 3 + [m2], [m2])  # Reaction: 3A + B -> B
    r4 = Reaction([m2], [m1] * 3 + [m2])  # Reaction: B -> 3A + B
    r5 = Reaction([m1, m2, m1, m1], [m2])  # Reaction: A + B + 2A -> B

    chem = Chemistry(
        molecules=[m3, m2, m1, m2, m3],
        reactions=[r2, r3, r1, r4, r3, r2, r1, r5],
    )

    assert chem.molecules == [m1, m2, m3]

    # NOTE: order of reactions is not reliable
    #       since A <-> B == B <-> A
    assert set(chem.reactions) == {r1, r3}


def test_chemistry_raises_wrong_duplicate_molecule() -> None:
    m1 = Molecule("A", energy=10.0)
    m2 = Molecule("A", energy=20.0)  # Same name, different energy

    with pytest.raises(ValueError):
        Chemistry(molecules=[m1, m2], reactions=[])


def test_chemistry_raises_missing_molecule() -> None:
    m1 = Molecule("A", energy=10.0)
    m2 = Molecule("B", energy=15.0)
    m3 = Molecule("C", energy=20.0)

    r1 = Reaction([m1], [m2])  # Reaction: A -> B
    r2 = Reaction([m2], [m3])  # Reaction: B -> C

    with pytest.raises(ValueError):
        Chemistry(molecules=[m1, m2], reactions=[r1, r2])


def test_combine_chemistries() -> None:
    m1 = Molecule("A", energy=10.0)
    m2 = Molecule("B", energy=15.0)
    m3 = Molecule("C", energy=20.0)
    r1 = Reaction([m1], [m2])  # Reaction: A -> B
    r2 = Reaction([m2], [m3])  # Reaction: B -> C
    chem0 = Chemistry(molecules=[m1, m2, m3], reactions=[r1, r2])

    m1 = Molecule("A", energy=10.0)
    m2 = Molecule("B", energy=15.0)
    m4 = Molecule("D", energy=20.0)
    r1 = Reaction([m1], [m2])  # Reaction: A -> B
    r3 = Reaction([m1], [m4])  # Reaction: A -> D
    chem1 = Chemistry(molecules=[m1, m2, m4], reactions=[r1, r3])

    chem = chem0 + chem1
    assert set(chem.reactions) == {r1, r2, r3}
    assert set(chem.molecules) == {m1, m2, m3, m4}
