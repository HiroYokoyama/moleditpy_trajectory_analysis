"""The trajectory open in the Large System Viewer, and RMSF values shown there."""

import time
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from _data import write_gro

from trajectory_analysis import analysis, viewer

N_RESIDUES = 5
N_ATOMS = 2 * N_RESIDUES  # N and CA of each residue


class FakeHub:
    """The public part of the viewer's TrajectoryHub."""

    api_version = 1

    def __init__(self, info=None, accept=True):
        self.info = info
        self.accept = accept
        self.shown = []

    def current(self):
        return self.info

    def set_ribbon_values(self, values, label, unit="", minimum=None, maximum=None):
        self.shown.append((np.array(values), label, unit))
        return self.accept


class FakeReader:
    """Frames of a reader plugin; remembers which ones were read."""

    def __init__(self, coords, n_atoms, times=None):
        if n_atoms != coords.shape[1]:
            raise ValueError("the atom counts differ")
        self.coords = coords
        self.n_frames, self.n_atoms = coords.shape[:2]
        self.times = times
        self.read = []
        self.closed = False

    def read_frame(self, index):
        self.read.append(index)
        return self.coords[index].astype(np.float32), None

    def time(self, index):
        return None if self.times is None else self.times[index]

    def close(self):
        self.closed = True


def _motion():
    """Fitted atoms that vibrate by known amounts, in rotated and shifted frames."""
    rng = np.random.default_rng(3)
    rest = rng.uniform(0, 10, size=(N_ATOMS, 3))
    still = np.repeat(rest[None], 40, axis=0)
    still[:, 9, 0] += np.where(np.arange(40) % 2, 1.0, -1.0)  # the last CA: 1 A
    moved = []
    for frame in still:
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.linalg.det(q))
        moved.append(frame @ q + rng.uniform(-20, 20, 3))
    return still, np.array(moved)


@pytest.fixture
def files(tmp_path):
    """(main window, info, reader) with a structure and a trajectory in the viewer."""
    _still, moved = _motion()
    structure, trajectory = tmp_path / "conf.gro", tmp_path / "run.XTC"
    write_gro(
        structure,
        moved[:1],
        box_nm=[9.0, 9.0, 9.0],
        names=["N", "CA"] * N_RESIDUES,
        resnames=["ALA"] * N_ATOMS,
    )
    trajectory.write_bytes(b"read by the fake reader")
    opened = []

    def reader(path, n_atoms):
        assert path == str(trajectory)
        opened.append(FakeReader(moved, n_atoms, [2.0 * k for k in range(40)]))
        return opened[-1]

    info = {
        "topology": str(structure),
        "trajectory": str(trajectory),
        "n_atoms": N_ATOMS,
        "n_frames": 40,
    }
    mw = SimpleNamespace(
        moleditpy_trajectory=FakeHub(info),
        moleditpy_trajectory_readers={".xtc": reader},
    )
    return mw, info, opened


RMSF = {"rmsd_sel": "name CA", "rmsd_fit_sel": "index 0-8", "unwrap": False}


def test_frames_come_from_the_reader_one_at_a_time(files):
    mw, info, opened = files
    topology, frames = viewer.open_files(mw, info)
    assert (topology.n_atoms, frames.n_frames) == (N_ATOMS, 40)
    assert opened[0].read == []
    positions, box = frames.read_frame(7)
    assert opened[0].read == [7] and positions.dtype == np.float64
    assert box[0, 0] == pytest.approx(90.0)  # the cell of the structure file
    assert frames.time(3) == 6.0 and frames.time_unit(3) == "ps"
    opened[0].times = None
    assert frames.time(3) is None and frames.time_unit(3) is None
    frames.close()
    assert opened[0].closed


def test_rmsf_does_not_depend_on_rotation_and_shift(files):
    """Each frame is turned and moved at random; only the vibration may remain."""
    mw, info, _opened = files
    topology, frames = viewer.open_files(mw, info)
    result = analysis.run("rmsf", topology, frames, RMSF)
    atoms, values = result.atom_values
    assert atoms.tolist() == [1, 3, 5, 7, 9]
    assert values == pytest.approx([0, 0, 0, 0, 1.0], abs=1e-4)


def test_files_that_cannot_be_used_are_explained(files, tmp_path):
    mw, info, opened = files
    with pytest.raises(viewer.ViewerError, match="alternate locations"):
        viewer.open_files(mw, {**info, "n_atoms": N_ATOMS - 1})
    mw.moleditpy_trajectory_readers.clear()
    with pytest.raises(viewer.ViewerError, match="No installed plugin reads .xtc"):
        viewer.open_files(mw, info)
    mw.moleditpy_trajectory_readers[".xtc"] = lambda p, n: FakeReader(
        np.zeros((2, 3, 3)), n
    )
    with pytest.raises(ValueError, match="atom counts differ"):
        viewer.open_files(mw, info)
    empty = FakeReader(np.zeros((0, N_ATOMS, 3)), N_ATOMS)
    mw.moleditpy_trajectory_readers[".xtc"] = lambda p, n: empty
    with pytest.raises(ValueError, match="no frames"):
        viewer.open_files(mw, info)
    assert empty.closed and not opened
    with pytest.raises(viewer.ViewerError, match="not installed"):
        viewer.require_current(SimpleNamespace())
    with pytest.raises(viewer.ViewerError, match="No structure"):
        viewer.require_current(SimpleNamespace(moleditpy_trajectory=FakeHub()))


def _show(mw, topology, key, atoms=(1, 3)):
    values = (np.array(atoms), np.arange(len(atoms), dtype=float))
    viewer.show_atom_values(mw, topology, key, values, "RMSF", "Å")


def test_values_reach_the_atoms_they_belong_to(files):
    mw, info, _opened = files
    topology, frames = viewer.open_files(mw, info)
    frames.close()
    _show(mw, topology, viewer.source_key(info))
    values, label, unit = mw.moleditpy_trajectory.shown[0]
    assert (label, unit, len(values)) == ("RMSF", "Å", N_ATOMS)
    assert values[[1, 3]].tolist() == [0.0, 1.0]
    assert np.isnan(np.delete(values, [1, 3])).all()


def test_values_are_not_shown_on_something_else(files):
    mw, info, _opened = files
    hub = mw.moleditpy_trajectory
    topology, frames = viewer.open_files(mw, info)
    frames.close()
    key = viewer.source_key(info)
    # The same structure with another trajectory, or without one.
    for other in (key[:2] + ("other.xtc",), ("file", info["topology"])):
        with pytest.raises(viewer.ViewerError, match="does not show"):
            _show(mw, topology, other)
    with pytest.raises(viewer.ViewerError, match="Only the values of a file"):
        _show(mw, topology, ("molecule", None))
    with pytest.raises(viewer.ViewerError, match="name CA"):
        _show(mw, topology, key, atoms=(0, 2))
    hub.info = {**info, "n_atoms": 3}
    with pytest.raises(viewer.ViewerError, match="cannot be assigned"):
        _show(mw, topology, key)
    hub.info = None
    with pytest.raises(viewer.ViewerError, match="does not show"):
        _show(mw, topology, key)
    assert hub.shown == []
    hub.info, hub.accept = info, False
    with pytest.raises(viewer.ViewerError, match="status bar"):
        _show(mw, topology, key)
    for old in (None, SimpleNamespace(api_version=1, current=lambda: info)):
        with pytest.raises(viewer.ViewerError, match="1.3.0 or later"):
            _show(SimpleNamespace(moleditpy_trajectory=old), topology, key)


def test_a_file_opened_directly_matches_the_viewer(files):
    mw, info, _opened = files
    topology, frames = viewer.open_files(mw, {**info, "trajectory": None})
    frames.close()
    mw.moleditpy_trajectory.info = {**info, "trajectory": None}
    _show(mw, topology, ("file", info["topology"]))
    assert len(mw.moleditpy_trajectory.shown) == 1


# ------------------------------------------------------------------- the dialog


def _wait(app, dialog):
    end = time.time() + 30
    while dialog.thread is not None and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert dialog.thread is None


@pytest.fixture
def dialog(qapp, files, monkeypatch):
    from trajectory_analysis import main_dialog

    warnings = []
    monkeypatch.setattr(
        main_dialog.QMessageBox, "warning", lambda *a, **k: warnings.append(a[2])
    )
    mw, _info, _opened = files
    dlg = main_dialog.TrajectoryAnalysisDialog(main_window=mw, persistent_settings={})
    dlg.warnings = warnings
    yield dlg
    dlg.close()


def test_dialog_analyses_and_colours_the_open_trajectory(qapp, files, dialog):
    mw, _info, _opened = files
    assert dialog.viewer_radio.isChecked()  # a file is open there and none is chosen
    dialog.load_source()
    _wait(qapp, dialog)
    assert dialog.info_label.text().startswith("conf.gro + run.XTC: 10 atoms, 40 frame")
    assert dialog.read_settings()["source"] == "viewer"
    selection, fit, _reference, _align, unwrap = dialog.rmsd_widgets["rmsf"]
    selection.setText("name CA")
    fit.setText("index 0-8")
    unwrap.setChecked(False)
    for kind, possible in (("rmsd", False), ("rmsf", True)):
        dialog.analysis_combo.setCurrentIndex(dialog.analysis_combo.findData(kind))
        dialog.run_analysis()
        _wait(qapp, dialog)
        assert dialog.show_3d_button.isEnabled() is possible
    dialog.show_3d_button.click()
    values, _label, _unit = mw.moleditpy_trajectory.shown[0]
    assert values[9] == pytest.approx(1.0, abs=1e-4) and not dialog.warnings
    mw.moleditpy_trajectory.info = None
    dialog.show_3d_button.click()
    assert "does not show" in dialog.warnings[-1]
    dialog.run_analysis()  # nothing is open there now
    assert "No structure" in dialog.warnings[-1]


def test_dialog_keeps_a_chosen_source(qapp, files, dialog):
    dialog.apply_settings({"source": "viewer", "path": "a.gro"})
    assert dialog.viewer_radio.isChecked()
    dialog.apply_settings({"source": "file", "path": "a.gro"})
    assert dialog.file_radio.isChecked()
    dialog.apply_settings({"source": "molecule"})
    assert dialog.mol_radio.isChecked()
