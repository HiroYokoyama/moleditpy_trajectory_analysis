"""The trajectory open in the Large System Viewer, through its Trajectory API.

The API is two attributes of MoleditPy's main window (docs/TRAJECTORY_API.md in the
viewer's repository), so nothing is imported from the viewer or from a reader plugin.
The analysis opens the files again with its own frame source: it may run in a worker
thread while the viewer plays.
"""

import os

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is a host dependency
    np = None

from . import formats

HUB_ATTR = "moleditpy_trajectory"
READERS_ATTR = "moleditpy_trajectory_readers"
VIEWER = "Large System Viewer"


class ViewerError(ValueError):
    """What the viewer shows cannot be used; the message is for the user."""


def _hub(mw):
    hub = getattr(mw, HUB_ATTR, None)
    return hub if getattr(hub, "api_version", 0) >= 1 else None


def current(mw):
    """The viewer's description of the open files, or None."""
    hub = _hub(mw)
    return hub.current() if hub is not None else None


def require_current(mw):
    if _hub(mw) is None:
        raise ViewerError(f"The {VIEWER} plugin is not installed or is too old.")
    info = current(mw)
    if info is None:
        raise ViewerError(f"No structure or trajectory file is open in the {VIEWER}.")
    return info


def _path(path):
    return os.path.normcase(os.path.realpath(path)) if path else None


def source_key(info):
    """Identifies the open files: (kind, structure, trajectory or None)."""
    return ("viewer", info["topology"], info.get("trajectory"))


def label(info):
    """The names of the files, as the viewer shows them."""
    paths = (info["topology"], info.get("trajectory"))
    return " + ".join(os.path.basename(p) for p in paths if p)


class ReaderFrames(formats.FrameSource):
    """Frames of a reader registered by another plugin; each is read when needed."""

    def __init__(self, source, n_atoms, fallback_box=None):
        self._source = source
        self.n_atoms = int(n_atoms)
        self.n_frames = int(source.n_frames)
        if int(getattr(source, "n_atoms", n_atoms)) != self.n_atoms:
            raise formats.FormatError(
                f"the trajectory has {source.n_atoms} atoms, the structure {n_atoms}"
            )
        if self.n_frames < 1:
            raise formats.FormatError("the trajectory has no frames")
        own = getattr(source, "default_box", None)
        self.default_box = own if own is not None else fallback_box

    def read_frame(self, index):
        positions, box = self._source.read_frame(index)
        positions = np.array(positions, dtype=np.float64)
        if positions.shape != (self.n_atoms, 3):
            raise formats.FormatError(
                f"frame {index + 1} has the shape {positions.shape}, "
                f"expected ({self.n_atoms}, 3)"
            )
        return positions, box if box is not None else self.default_box

    def time(self, index):
        read = getattr(self._source, "time", None)
        value = read(index) if callable(read) else None
        return float(value) if value is not None and np.isfinite(value) else None

    def time_unit(self, index):
        return "ps" if self.time(index) is not None else None

    def close(self):
        close = getattr(self._source, "close", None)
        if callable(close):
            close()


def open_files(mw, info):
    """(Topology, FrameSource) of the files the viewer shows, opened again."""
    structure, trajectory = info["topology"], info.get("trajectory")
    topology, frames = formats.open_trajectory(structure)
    try:
        if topology.n_atoms != info["n_atoms"]:
            # The viewer keeps one alternate location per residue.
            raise ViewerError(
                f"{os.path.basename(structure)} has {topology.n_atoms} atoms, but the "
                f"{VIEWER} shows {info['n_atoms']} of them (alternate locations are "
                "left out there)."
            )
        if trajectory is None:
            return topology, frames
        readers = getattr(mw, READERS_ATTR, None)
        extension = os.path.splitext(trajectory)[1].lower()
        reader = readers.get(extension) if isinstance(readers, dict) else None
        if not callable(reader):
            raise ViewerError(f"No installed plugin reads {extension} files.")
        source = reader(trajectory, topology.n_atoms)
        try:
            external = ReaderFrames(source, topology.n_atoms, frames.default_box)
        except Exception:
            close = getattr(source, "close", None)
            if callable(close):
                close()
            raise
    except Exception:
        frames.close()
        raise
    frames.close()
    return topology, external


def show_atom_values(mw, topology, loaded_key, atom_values, name, unit):
    """Colour the viewer's ribbon by values of some atoms; ViewerError when impossible.

    loaded_key is the source of the analysis: ("file", path) or a source_key().  The
    viewer must show the same files, so that the atoms are the same ones.
    """
    hub = _hub(mw)
    show = getattr(hub, "set_ribbon_values", None)
    if not callable(show):
        raise ViewerError(f"This needs the {VIEWER} plugin, version 1.3.0 or later.")
    info = hub.current()
    wanted = tuple(_path(p) for p in (*loaded_key[1:], None)[:2])
    if loaded_key[0] not in ("file", "viewer"):
        raise ViewerError("Only the values of a file can be shown in 3D.")
    if info is None or wanted != (_path(info["topology"]), _path(info["trajectory"])):
        names = " + ".join(os.path.basename(p) for p in loaded_key[1:] if p)
        raise ViewerError(
            f"The {VIEWER} does not show the analysed trajectory. Open {names} there."
        )
    if info["n_atoms"] != topology.n_atoms:
        raise ViewerError(
            f"The {VIEWER} shows {info['n_atoms']} atoms, the analysis has "
            f"{topology.n_atoms}, so the values cannot be assigned."
        )
    atoms, values = atom_values
    if not any(topology.names[i] == "CA" for i in atoms):
        raise ViewerError(
            "The ribbon takes the value of the CA atom of each residue, and the "
            "selection has none. Use a selection such as 'name CA' and run again."
        )
    full = np.full(topology.n_atoms, np.nan)
    full[atoms] = values
    if not show(full, name, unit):
        raise ViewerError(
            f"The {VIEWER} could not show the values; its status bar says why."
        )
