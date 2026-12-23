"""Regression tests for scientific, parsing, and lifecycle audit fixes (v0.1.4)."""

import numpy as np
import pytest

from trajectory_analysis import analysis, formats


def test_pdb_trjconv_layout_keeps_cryst1_and_time_per_frame(tmp_path):
    """TITLE/CRYST1 before MODEL must belong to that MODEL, not the previous frame."""
    pdb = tmp_path / "trjconv.pdb"
    pdb.write_text(
        "TITLE     water t= 0.0\n"
        "CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1           1\n"
        "MODEL        1\n"
        "ATOM      1  OW  SOL     1       1.000   2.000   3.000  1.00  0.00           O\n"
        "ENDMDL\n"
        "TITLE     water t= 5.0\n"
        "CRYST1   12.000   12.000   12.000  90.00  90.00  90.00 P 1           1\n"
        "MODEL        2\n"
        "ATOM      1  OW  SOL     1       1.500   2.000   3.000  1.00  0.00           O\n"
        "ENDMDL\n"
        "TITLE     water t= 10.0\n"
        "CRYST1   14.000   14.000   14.000  90.00  90.00  90.00 P 1           1\n"
        "MODEL        3\n"
        "ATOM      1  OW  SOL     1       2.000   2.000   3.000  1.00  0.00           O\n"
        "ENDMDL\n",
        encoding="utf-8",
    )
    topo, frames = formats.open_pdb(str(pdb))
    try:
        assert topo.n_atoms == 1
        assert frames.n_frames == 3
        assert [frames.time(i) for i in range(3)] == [0.0, 5.0, 10.0]
        boxes = [frames.read_frame(i)[1][0, 0] for i in range(3)]
        assert np.allclose(boxes, [10.0, 12.0, 14.0])
    finally:
        frames.close()


def test_parse_fixed_handles_left_aligned_integers_and_rejects_blank():
    """Left-aligned integer fields must not be multiplied by trailing spaces."""
    line = b" 12      -3      45.5   \n"
    arr = np.frombuffer(line, dtype=np.uint8)
    vals = formats.parse_fixed(arr, np.array([0]), 8, 3)
    assert np.allclose(vals[0], [12.0, -3.0, 45.5])

    blank = b"         1.000   2.000  \n"
    arr_blank = np.frombuffer(blank, dtype=np.uint8)
    with pytest.raises(formats.FormatError):
        formats.parse_fixed(arr_blank, np.array([0]), 8, 3)


def test_parse_time_ignores_uppercase_temperature():
    """Uppercase T=300.0 (temperature) must not be misparsed as time."""
    assert formats.parse_time("T=300.0 E=-76.3") is None
    assert formats.parse_time("t= 12.5 E=-76.3") == 12.5
    assert formats.parse_time("Time=4.0") == 4.0


def test_rmsd_unwrap_matches_reference_frame_across_pbc():
    """With unwrap=True and rmsd_ref > first, RMSD at the reference frame must be 0."""
    box = np.diag([10.0, 10.0, 10.0])
    # Atom moves +4 A per frame along x, crossing the 10 A boundary between frames 2 and 3.
    coords = [
        np.array([[2.0, 5.0, 5.0], [3.0, 5.0, 5.0], [2.0, 6.0, 5.0]]),
        np.array([[6.0, 5.0, 5.0], [7.0, 5.0, 5.0], [6.0, 6.0, 5.0]]),
        np.array([[0.0, 5.0, 5.0], [1.0, 5.0, 5.0], [0.0, 6.0, 5.0]]),  # wrapped +10 -> 0
        np.array([[4.0, 5.0, 5.0], [5.0, 5.0, 5.0], [4.0, 6.0, 5.0]]),
    ]
    topo = formats.Topology(["O", "H", "H"])
    frames = formats.ArrayFrames(coords, [box] * 4)
    res = analysis.run_rmsd(
        topo,
        frames,
        {"rmsd_ref": 3, "rmsd_align": False, "unwrap": True, "rmsd_sel": "all"},
    )
    assert res.rows[2, 2] == pytest.approx(0.0, abs=1e-9)
    # Frame 4 moved +4 A rigidly relative to frame 3.
    assert res.rows[3, 2] == pytest.approx(4.0, abs=1e-9)


def test_rmsf_large_coordinate_offset_precision():
    """RMSF must not suffer catastrophic cancellation at large coordinate offsets."""
    base = np.array([[1e6, 1e6, 1e6], [1e6 + 1.0, 1e6, 1e6], [1e6, 1e6 + 1.0, 1e6]])
    coords = [base + np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
              base - np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])]
    topo = formats.Topology(["O", "H", "H"])
    frames = formats.ArrayFrames(coords, [None, None])
    res = analysis.run_rmsf(
        topo, frames, {"rmsd_align": False, "unwrap": False, "rmsd_sel": "all"}
    )
    assert res.rows[0][-1] == pytest.approx(0.1, abs=1e-9)
    assert res.rows[1][-1] == pytest.approx(0.0, abs=1e-9)


def test_msd_fit_range_validation_and_custom_cell_validation():
    topo = formats.Topology(["O", "H", "H"])
    coords = [np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) + i for i in range(5)]
    frames = formats.ArrayFrames(coords, [None] * 5)
    with pytest.raises(analysis.AnalysisError, match="fit start"):
        analysis.run_msd(topo, frames, {"msd_fit_start": 0.5, "msd_fit_end": 0.5})
    with pytest.raises(analysis.AnalysisError, match="valid 3D cell"):
        analysis.resolve_cell(
            None, {"cell_mode": "custom", "custom_cell": [10, 10, 10, 120, 120, 120]}
        )


def test_mixed_periodic_frames_rejected_symmetrically():
    class _MixedFrames(formats.FrameSource):
        n_frames = 2
        n_atoms = 2

        def __init__(self, coords, boxes):
            self._coords = coords
            self._boxes = boxes

        def read_frame(self, index):
            return self._coords[index], self._boxes[index]

    topo = formats.Topology(["O", "O"])
    coords = [np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])] * 2
    box = np.diag([10.0, 10.0, 10.0])
    # First frame non-periodic, second periodic
    frames = _MixedFrames(coords, [None, box])
    with pytest.raises(analysis.AnalysisError, match="some frames have a cell"):
        analysis.run_density(topo, frames, {"dens_sel": "all"})
    with pytest.raises(analysis.AnalysisError, match="some frames have a cell"):
        analysis.run_rdf(topo, frames, {"rdf_sel_a": "all", "rdf_sel_b": "all", "rdf_rmax": 4.0})


def test_energy_all_nan_raises_analysis_error():
    topo = formats.Topology(["O"])
    frames = formats.ArrayFrames([np.zeros((1, 3))], [None], energies=[float("nan")])
    with pytest.raises(analysis.AnalysisError, match="no per-frame energies"):
        analysis.run_energy(topo, frames, {})


@pytest.mark.parametrize("ref", [4, 6])
def test_rmsd_reference_between_the_analysed_frames_is_unwrapped(ref):
    box = np.diag([10.0, 10.0, 10.0])
    shape = np.array([[8.0, 5.0, 5.0], [9.0, 5.0, 5.0], [8.0, 6.0, 5.0]])
    coords = [(shape + [0.5 * i, 0, 0]) % 10.0 for i in range(8)]
    topo = formats.Topology(["O", "H", "H"])
    frames = formats.ArrayFrames(coords, [box] * len(coords))
    params = {"rmsd_ref": ref, "stride": 2, "rmsd_sel": "all"}
    res = analysis.run_rmsd(topo, frames, params)
    assert np.allclose(np.asarray(res.rows)[:, 2], 0.0, atol=1e-9)
    res = analysis.run_rmsd(topo, frames, {**params, "rmsd_align": False})
    expected = [abs(i - (ref - 1)) * 0.5 for i in (0, 2, 4, 6)]
    assert np.allclose(np.asarray(res.rows)[:, 2], expected, atol=1e-9)


def test_a_changing_cell_does_not_stretch_molecules():
    """A rigid molecule crosses a face many times, one atom after the other."""
    shape = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.5, 0.0]])
    coords, boxes = [], []
    for i in range(200):
        length = 20.0 + np.sin(0.9 * i)
        coords.append((shape + [0.5 + 1.1 * i, 3.0, 3.0]) % length)
        boxes.append(np.eye(3) * length)
    topo = formats.Topology(["C", "O", "H"])
    frames = formats.ArrayFrames(coords, boxes)
    rg = np.asarray(analysis.run_rg(topo, frames, {}).rows)[:, 2]
    assert np.allclose(rg, rg[0], atol=1e-9)
    params = {"rmsd_sel": "all"}
    rmsd = np.asarray(analysis.run_rmsd(topo, frames, params).rows)[:, 2]
    assert np.allclose(rmsd, 0.0, atol=1e-6)
    rmsf = [row[-1] for row in analysis.run_rmsf(topo, frames, params).rows]
    assert np.allclose(rmsf, 0.0, atol=1e-6)


def test_guessed_and_missing_masses_are_noted():
    topo = formats.Topology(["Si", "O", "M"], ["SI", "O1", "MW"], guessed=True)
    coords = np.array([[[0.0, 0, 0], [1.6, 0, 0], [3.0, 0, 0]]] * 3)
    frames = formats.ArrayFrames(coords, default_box=np.eye(3) * 10)
    for kind in ("rg", "density", "msd"):
        text = " ".join(analysis.run(kind, topo, frames, {}).notes)
        if kind != "msd":  # one molecule only: no drift is removed, no mass is used
            assert "1 atoms have no known mass and count as 0: MW" in text
            assert "guessed from the atom names: M 1, O 1, Si 1" in text
    named = formats.Topology(["Si", "O", "O"])
    assert analysis.mass_notes(named, np.arange(3)) == []


def test_energies_keep_their_digits():
    values = [-2500.12345678, -2500.12345612]
    frames = formats.ArrayFrames(np.zeros((2, 1, 3)), energies=values)
    result = analysis.run_energy(formats.Topology(["C"]), frames, {})
    rows = result.csv_text().splitlines()[-2:]
    assert [float(row.split(",")[-1]) for row in rows] == values
    assert "-2500.12345678 (frame 1)" in result.summary
