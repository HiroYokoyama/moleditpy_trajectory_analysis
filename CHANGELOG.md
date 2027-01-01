# Changelog

## 0.2.0 — 2027-01-01

### Added

- **Trajectory of the Large System Viewer**: the new source "Open in the Large System
  Viewer" analyses the structure and trajectory shown there, including XTC, TRR and DCD
  when the MD Trajectory Viewer plugin is installed. Frames are read one at a time.
- **Show in 3D** after an RMSF run: colours the ribbon in the Large System Viewer
  (version 1.3.0 or later) by the RMSF of the CA atoms, with a colour scale. The viewer
  has to show the analysed files.

## 0.1.8 — 2026-12-23

### Wrong results

- **Rg, RMSD and RMSF from constant-pressure trajectories with broken molecules**: when the
  atoms of a molecule crossed a cell face in different frames, the change of the box was
  added to their distance for good, and the molecule was stretched more with every crossing.
  Atoms are now followed by the faces they have crossed, so molecules stay intact. Run such
  analyses again. NVT runs and trajectories with whole molecules do not change, nor does MSD.
- **RMSD and RMSF with a reference frame that the stride skips** (frames from 1, stride 2,
  reference 4): the reference was not unwrapped, so every value could be off by up to a cell
  length. Run them again; the default reference, frame 1, was right.
- **"Current molecule" was analysed as it was when it was loaded**, not after an edit or an
  optimization. It is read again on every run now.
- **Elements of GRO atoms**: silicon was read as S, iron as F, copper as C, platinum as P, and
  aluminium, gold and silver had no mass. Affected are mass density, mass-weighted Rg, the
  removal of drift, and selections by element, for surfaces, silica, metals and
  metalloproteins. Two-letter symbols with a small second letter, and common metals and Si in
  capitals, are recognised now outside protein, nucleic acid and water residues. Run them
  again. The result lists the elements that were guessed from atom names.
- **XYZ labels such as `Fe1` or `OW`**, elements above Rn, and D had no element and mass 0.
  They are read now, and the label is kept as the atom name. A result that uses masses says
  when an atom has none.
- **Short time steps**: the field "Time per file frame" had 4 decimals in ps, so 0.25 fs
  became 0.2 or 0.3 fs and D was off by about 20 %. It has 6 now. Type such a step again.
- **Energies lost digits**: the table showed 6 and the CSV file 8, so conformers could look
  equal. Both have 12 now.

### Fixed

- An XYZ trajectory with blank lines between the frames is read to the end. When reading
  stops early (another atom count, an incomplete last frame), the file information and the
  results say where and why.
- The columns named in the extended-XYZ `Properties=` field are used, so files that do not
  begin with species and position can be read.
- RMSD, RMSF and Rg pages are each stored in the project; edits on one of them were lost.

## 0.1.7 — 2026-12-23

- **Wrong results, 0.1.6 and earlier: times in CP2K files were read as ps, but CP2K
  writes fs**, so D came out 1000 times too small and the time axes 1000 times too long.
  Affected are MSD and D, and the time axes of RMSD, Rg and energy, from CP2K `*-pos-1.xyz`
  (also extended XYZ and PDB) files when no time per frame was typed in. Run them again,
  or multiply such D values by 1000. A unit written after the number (`t=5.00 fs`) was
  ignored too and is now used. The file information and the results show the unit that
  was read. GROMACS files were correct and do not change.
- **Wrong results, 0.1.6 and earlier: "Remove centre-of-mass drift", on by default, removed
  the diffusion itself for a selection of one or a few molecules.** The drift of the
  selection was subtracted, so D of a single solute was near zero, and D of 3 molecules
  a third too low. The drift of the whole system is subtracted now. When one selected
  molecule holds more than 10 % of the mass in the file, that drift cannot be told from
  its diffusion; nothing is removed then, and the result says so. Run MSD again for such
  selections. The selection `all` in a large system does not change, unless it holds such
  a heavy molecule (a protein in a small water box).

## 0.1.6 — 2026-12-14

- Metadata release: README now carries the Zenodo concept DOI badge, so the
  shipped package README does too, and added `CITATION.cff` so Zenodo records
  list the correct author. No code or behaviour changes.

## 0.1.5 — 2026-12-14

- Metadata release: Zenodo DOI archiving enabled. No code or behaviour changes.
