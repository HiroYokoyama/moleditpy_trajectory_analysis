"""Element symbols, standard atomic masses and element guessing from atom names.

Pure Python so the readers and the analysis core can be tested without RDKit.
The guessing rules follow the Large System Viewer plugin's readers (copied, not
imported, so this plugin works on its own).
"""

import re

# Symbol and standard atomic weight (IUPAC conventional values, amu), Z = 0..103.
# Elements without stable isotopes carry the mass number of the longest-lived one.
_TABLE = (
    ("X", 0.0),
    ("H", 1.008),
    ("He", 4.0026),
    ("Li", 6.94),
    ("Be", 9.0122),
    ("B", 10.81),
    ("C", 12.011),
    ("N", 14.007),
    ("O", 15.999),
    ("F", 18.998),
    ("Ne", 20.180),
    ("Na", 22.990),
    ("Mg", 24.305),
    ("Al", 26.982),
    ("Si", 28.085),
    ("P", 30.974),
    ("S", 32.06),
    ("Cl", 35.45),
    ("Ar", 39.948),
    ("K", 39.098),
    ("Ca", 40.078),
    ("Sc", 44.956),
    ("Ti", 47.867),
    ("V", 50.942),
    ("Cr", 51.996),
    ("Mn", 54.938),
    ("Fe", 55.845),
    ("Co", 58.933),
    ("Ni", 58.693),
    ("Cu", 63.546),
    ("Zn", 65.38),
    ("Ga", 69.723),
    ("Ge", 72.630),
    ("As", 74.922),
    ("Se", 78.971),
    ("Br", 79.904),
    ("Kr", 83.798),
    ("Rb", 85.468),
    ("Sr", 87.62),
    ("Y", 88.906),
    ("Zr", 91.224),
    ("Nb", 92.906),
    ("Mo", 95.95),
    ("Tc", 98.0),
    ("Ru", 101.07),
    ("Rh", 102.91),
    ("Pd", 106.42),
    ("Ag", 107.87),
    ("Cd", 112.41),
    ("In", 114.82),
    ("Sn", 118.71),
    ("Sb", 121.76),
    ("Te", 127.60),
    ("I", 126.90),
    ("Xe", 131.29),
    ("Cs", 132.91),
    ("Ba", 137.33),
    ("La", 138.91),
    ("Ce", 140.12),
    ("Pr", 140.91),
    ("Nd", 144.24),
    ("Pm", 145.0),
    ("Sm", 150.36),
    ("Eu", 151.96),
    ("Gd", 157.25),
    ("Tb", 158.93),
    ("Dy", 162.50),
    ("Ho", 164.93),
    ("Er", 167.26),
    ("Tm", 168.93),
    ("Yb", 173.05),
    ("Lu", 174.97),
    ("Hf", 178.49),
    ("Ta", 180.95),
    ("W", 183.84),
    ("Re", 186.21),
    ("Os", 190.23),
    ("Ir", 192.22),
    ("Pt", 195.08),
    ("Au", 196.97),
    ("Hg", 200.59),
    ("Tl", 204.38),
    ("Pb", 207.2),
    ("Bi", 208.98),
    ("Po", 209.0),
    ("At", 210.0),
    ("Rn", 222.0),
    ("Fr", 223.0),
    ("Ra", 226.0),
    ("Ac", 227.0),
    ("Th", 232.04),
    ("Pa", 231.04),
    ("U", 238.03),
    ("Np", 237.0),
    ("Pu", 244.0),
    ("Am", 243.0),
    ("Cm", 247.0),
    ("Bk", 247.0),
    ("Cf", 251.0),
    ("Es", 252.0),
    ("Fm", 257.0),
    ("Md", 258.0),
    ("No", 259.0),
    ("Lr", 262.0),
)

SYMBOLS = [s for s, _ in _TABLE]
MASSES = [m for _, m in _TABLE]
ATOMIC_NUMBER = {s.upper(): z for z, s in enumerate(SYMBOLS) if z > 0}
ATOMIC_NUMBER["D"] = 1
DEUTERIUM_MASS = 2.0141
# Two-letter symbols an atom name is searched for.  The actinides are left out:
# names such as NO1 or CM2 are far more often nitrogen and carbon.
_NAME_SYMBOLS = {s.upper(): s for s in SYMBOLS[1:87] if len(s) == 2}
# Symbols that are not taken for carbon, nitrogen ... names when written in capitals.
_CAPITAL_SYMBOLS = frozenset(
    [
        "AG",
        "AL",
        "AU",
        "CU",
        "FE",
        "IR",
        "LI",
        "MG",
        "MN",
        "MO",
        "NI",
        "PD",
        "PT",
        "RH",
        "RU",
        "SI",
        "TI",
        "ZN",
        "ZR",
    ]
)

# Residue names that are single-ion residues in MD force fields.
ION_RESIDUES = {
    "NA": "Na",
    "NA+": "Na",
    "SOD": "Na",
    "CL": "Cl",
    "CL-": "Cl",
    "CLA": "Cl",
    "K": "K",
    "K+": "K",
    "POT": "K",
    "MG": "Mg",
    "MG2": "Mg",
    "CA": "Ca",
    "CAL": "Ca",
    "ZN": "Zn",
    "ZN2": "Zn",
    "LI": "Li",
    "RB": "Rb",
    "CS": "Cs",
    "BR": "Br",
    "IOD": "I",
    "F": "F",
}

PROTEIN_RESIDUES = frozenset(
    [
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "HID",
        "HIE",
        "HIP",
        "HSD",
        "HSE",
        "HSP",
        "CYX",
        "ASH",
        "GLH",
        "LYN",
        "NALA",
        "NGLY",
        "CALA",
    ]
)

NUCLEIC_RESIDUES = frozenset(
    base + end
    for base in [
        "A",
        "C",
        "G",
        "U",
        "DA",
        "DC",
        "DG",
        "DT",
        "RA",
        "RC",
        "RG",
        "RU",
        "ADE",
        "CYT",
        "GUA",
        "THY",
        "URA",
    ]
    for end in ("", "5", "3")
)

WATER_RESIDUES = frozenset(
    [
        "HOH",
        "WAT",
        "H2O",
        "SOL",
        "TIP3",
        "TIP4",
        "TIP5",
        "TIP",
        "SPC",
        "DOD",
        "T3P",
        "T4P",
    ]
)


def atomic_number(symbol):
    """Atomic number for an element symbol or number string; 0 when unknown."""
    text = str(symbol).strip()
    if not text:
        return 0
    if text.isdigit():
        z = int(text)
        return z if 0 <= z < len(SYMBOLS) else 0
    return ATOMIC_NUMBER.get(text.upper(), 0)


def symbol(z):
    """Element symbol for an atomic number; 'X' when out of range."""
    return SYMBOLS[z] if 0 <= z < len(SYMBOLS) else "X"


def mass(z):
    """Standard atomic weight in amu; 0 for unknown elements."""
    return MASSES[z] if 0 <= z < len(MASSES) else 0.0


def symbol_mass(text):
    """Mass in amu for an element symbol, D included; 0 when unknown."""
    return DEUTERIUM_MASS if text == "D" else mass(atomic_number(text))


def normalize_symbol(text):
    """'CL' / 'cl' / 'Cl' -> 'Cl'; unknown symbols are returned title-cased."""
    if str(text).strip().upper() == "D":
        return "D"
    z = atomic_number(text)
    if z:
        return SYMBOLS[z]
    text = str(text).strip()
    return text[:1].upper() + text[1:].lower()


def _first_alpha(text):
    for ch in text:
        if ch.isalpha():
            return ch.upper()
    return ""


def label_element(label):
    """Element of a label in an XYZ file: Fe, FE, 26, Fe1, Fe_a, OW; 'X' when unknown."""
    text = str(label).strip()
    z = atomic_number(text)
    if text.isdigit():
        return symbol(z)
    # Capitals such as CM or NO are labels of carbon and nitrogen atoms.
    if z and (z <= 86 or text[1:].islower() or len(text) == 1):
        return normalize_symbol(text)
    run = re.match(r"[A-Za-z]*", text).group()
    if run != text and atomic_number(run):
        return label_element(run)
    if run[1:2].islower():
        found = atomic_number(run[:2])
        return SYMBOLS[found] if found else "X"  # Bq, Du ... are no atoms
    first = run[:1]
    return first if first and first in "HBCNOFPSKI" and run != "BQ" else "X"


def guess_pdb_element(name4, resname="", hetatm=False):
    """Element of a PDB atom from its 4-column name (columns 13-16)."""
    name4 = (name4 or "").ljust(4)[:4]
    stripped = name4.strip()
    if not stripped:
        return "X"
    ion = ION_RESIDUES.get(resname.strip().upper())
    if ion and stripped.upper().rstrip("+-0123456789") == ion.upper():
        return ion
    if name4[0].isdigit():
        return _first_alpha(name4[1:]) or "X"
    if name4[0] != " " and hetatm:
        candidate = name4[:2].strip()
        if (
            len(candidate) == 2
            and candidate.isalpha()
            and candidate.upper() in _NAME_SYMBOLS
            and not (candidate[0].upper() == "H" and len(stripped) == 4)
        ):
            return candidate[0].upper() + candidate[1].lower()
    return _first_alpha(stripped) or "X"


def guess_name_element(name, resname=""):
    """Element of an atom named without column conventions (GRO names)."""
    ion = ION_RESIDUES.get(resname.strip().upper())
    stripped = name.strip()
    if ion and stripped.upper().rstrip("+-0123456789") in (
        ion.upper(),
        resname.strip().upper(),
    ):
        return ion
    letters = "".join(ch for ch in stripped if ch.isalpha())
    if not letters:
        return "X"
    if (
        letters[:2].upper() in ("CL", "BR")
        and resname.strip().upper() not in PROTEIN_RESIDUES
    ):
        return letters[0].upper() + letters[1].lower()
    residue = resname.strip().upper()
    if residue not in PROTEIN_RESIDUES | NUCLEIC_RESIDUES | WATER_RESIDUES:
        run = re.match(r"[^A-Za-z]*([A-Za-z]*)", stripped).group(1)
        found = _NAME_SYMBOLS.get(run[:2].upper())
        if found and (
            run[1].islower()
            or run.upper() in _CAPITAL_SYMBOLS
            or run.upper() == residue.rstrip("+-0123456789")
        ):
            return found
    first = letters[0].upper()
    if first == "D" and len(letters) > 1 and residue not in WATER_RESIDUES:
        return "X"  # DUM and the like, not deuterium
    return first
