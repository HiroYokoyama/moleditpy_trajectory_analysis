# Changelog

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
