SP2, SP3 = "SP2", "SP3"
SINGLE, DOUBLE, AROMATIC = 0, 1, 2


def _atom(hydrogens: int, hybridization: str = SP3, aromatic: bool = False, charge: float = 0.0) -> tuple:
    return hybridization, aromatic, hydrogens, charge


def _path(*names: str) -> tuple:
    return tuple((first, second, AROMATIC) for first, second in zip(names, names[1:]))


def _ring(*names: str) -> tuple:
    return _path(*names, names[0])


BACKBONE_ATOMS = {
    "N": _atom(1, SP2),
    "CA": _atom(1),
    "C": _atom(0, SP2),
    "O": _atom(0, SP2),
    "OXT": _atom(0, SP2),
}
BACKBONE_BONDS = (("N", "CA", SINGLE), ("CA", "C", SINGLE), ("C", "O", DOUBLE), ("C", "OXT", SINGLE))

SIDE_CHAINS = {
    "ALA": ({"CB": _atom(3)}, (("CA", "CB", SINGLE),)),
    "ARG": (
        {
            "CB": _atom(2),
            "CG": _atom(2),
            "CD": _atom(2),
            "NE": _atom(1, SP2, charge=1 / 3),
            "CZ": _atom(0, SP2),
            "NH1": _atom(2, SP2, charge=1 / 3),
            "NH2": _atom(2, SP2, charge=1 / 3),
        },
        (
            ("CA", "CB", SINGLE),
            ("CB", "CG", SINGLE),
            ("CG", "CD", SINGLE),
            ("CD", "NE", SINGLE),
            ("NE", "CZ", SINGLE),
            ("CZ", "NH1", SINGLE),
            ("CZ", "NH2", DOUBLE),
        ),
    ),
    "ASN": (
        {"CB": _atom(2), "CG": _atom(0, SP2), "OD1": _atom(0, SP2), "ND2": _atom(2, SP2)},
        (("CA", "CB", SINGLE), ("CB", "CG", SINGLE), ("CG", "OD1", DOUBLE), ("CG", "ND2", SINGLE)),
    ),
    "ASP": (
        {"CB": _atom(2), "CG": _atom(0, SP2), "OD1": _atom(0, SP2, charge=-0.5), "OD2": _atom(0, SP2, charge=-0.5)},
        (("CA", "CB", SINGLE), ("CB", "CG", SINGLE), ("CG", "OD1", DOUBLE), ("CG", "OD2", SINGLE)),
    ),
    "CYS": ({"CB": _atom(2), "SG": _atom(1)}, (("CA", "CB", SINGLE), ("CB", "SG", SINGLE))),
    "GLN": (
        {"CB": _atom(2), "CG": _atom(2), "CD": _atom(0, SP2), "OE1": _atom(0, SP2), "NE2": _atom(2, SP2)},
        (
            ("CA", "CB", SINGLE),
            ("CB", "CG", SINGLE),
            ("CG", "CD", SINGLE),
            ("CD", "OE1", DOUBLE),
            ("CD", "NE2", SINGLE),
        ),
    ),
    "GLU": (
        {
            "CB": _atom(2),
            "CG": _atom(2),
            "CD": _atom(0, SP2),
            "OE1": _atom(0, SP2, charge=-0.5),
            "OE2": _atom(0, SP2, charge=-0.5),
        },
        (
            ("CA", "CB", SINGLE),
            ("CB", "CG", SINGLE),
            ("CG", "CD", SINGLE),
            ("CD", "OE1", DOUBLE),
            ("CD", "OE2", SINGLE),
        ),
    ),
    "GLY": ({}, ()),
    "HIS": (
        {
            "CB": _atom(2),
            "CG": _atom(0, SP2, True),
            "ND1": _atom(0, SP2, True),
            "CD2": _atom(1, SP2, True),
            "CE1": _atom(1, SP2, True),
            "NE2": _atom(1, SP2, True),
        },
        (("CA", "CB", SINGLE), ("CB", "CG", SINGLE)) + _ring("CG", "ND1", "CE1", "NE2", "CD2"),
    ),
    "ILE": (
        {"CB": _atom(1), "CG1": _atom(2), "CG2": _atom(3), "CD1": _atom(3)},
        (("CA", "CB", SINGLE), ("CB", "CG1", SINGLE), ("CB", "CG2", SINGLE), ("CG1", "CD1", SINGLE)),
    ),
    "LEU": (
        {"CB": _atom(2), "CG": _atom(1), "CD1": _atom(3), "CD2": _atom(3)},
        (("CA", "CB", SINGLE), ("CB", "CG", SINGLE), ("CG", "CD1", SINGLE), ("CG", "CD2", SINGLE)),
    ),
    "LYS": (
        {"CB": _atom(2), "CG": _atom(2), "CD": _atom(2), "CE": _atom(2), "NZ": _atom(3, charge=1.0)},
        (
            ("CA", "CB", SINGLE),
            ("CB", "CG", SINGLE),
            ("CG", "CD", SINGLE),
            ("CD", "CE", SINGLE),
            ("CE", "NZ", SINGLE),
        ),
    ),
    "MET": (
        {"CB": _atom(2), "CG": _atom(2), "SD": _atom(0), "CE": _atom(3)},
        (("CA", "CB", SINGLE), ("CB", "CG", SINGLE), ("CG", "SD", SINGLE), ("SD", "CE", SINGLE)),
    ),
    "PHE": (
        {
            "CB": _atom(2),
            "CG": _atom(0, SP2, True),
            "CD1": _atom(1, SP2, True),
            "CD2": _atom(1, SP2, True),
            "CE1": _atom(1, SP2, True),
            "CE2": _atom(1, SP2, True),
            "CZ": _atom(1, SP2, True),
        },
        (("CA", "CB", SINGLE), ("CB", "CG", SINGLE)) + _ring("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),
    ),
    "PRO": (
        {"CB": _atom(2), "CG": _atom(2), "CD": _atom(2)},
        (("CA", "CB", SINGLE), ("CB", "CG", SINGLE), ("CG", "CD", SINGLE), ("CD", "N", SINGLE)),
    ),
    "SER": ({"CB": _atom(2), "OG": _atom(1)}, (("CA", "CB", SINGLE), ("CB", "OG", SINGLE))),
    "THR": (
        {"CB": _atom(1), "OG1": _atom(1), "CG2": _atom(3)},
        (("CA", "CB", SINGLE), ("CB", "OG1", SINGLE), ("CB", "CG2", SINGLE)),
    ),
    "TRP": (
        {
            "CB": _atom(2),
            "CG": _atom(0, SP2, True),
            "CD1": _atom(1, SP2, True),
            "NE1": _atom(1, SP2, True),
            "CE2": _atom(0, SP2, True),
            "CD2": _atom(0, SP2, True),
            "CE3": _atom(1, SP2, True),
            "CZ2": _atom(1, SP2, True),
            "CZ3": _atom(1, SP2, True),
            "CH2": _atom(1, SP2, True),
        },
        (("CA", "CB", SINGLE), ("CB", "CG", SINGLE))
        + _ring("CG", "CD1", "NE1", "CE2", "CD2")
        + _path("CD2", "CE3", "CZ3", "CH2", "CZ2", "CE2"),
    ),
    "TYR": (
        {
            "CB": _atom(2),
            "CG": _atom(0, SP2, True),
            "CD1": _atom(1, SP2, True),
            "CD2": _atom(1, SP2, True),
            "CE1": _atom(1, SP2, True),
            "CE2": _atom(1, SP2, True),
            "CZ": _atom(0, SP2, True),
            "OH": _atom(1, SP2),
        },
        (("CA", "CB", SINGLE), ("CB", "CG", SINGLE), ("CZ", "OH", SINGLE))
        + _ring("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),
    ),
    "VAL": (
        {"CB": _atom(1), "CG1": _atom(3), "CG2": _atom(3)},
        (("CA", "CB", SINGLE), ("CB", "CG1", SINGLE), ("CB", "CG2", SINGLE)),
    ),
}

HYDROGEN_OVERRIDES = {("GLY", "CA"): 2, ("PRO", "N"): 0}

ATOM_PROPERTIES = {}
BONDS = {}
for _residue, (_atoms, _bonds) in SIDE_CHAINS.items():
    for _name, _properties in {**BACKBONE_ATOMS, **_atoms}.items():
        _hybridization, _aromatic, _hydrogens, _charge = _properties
        _hydrogens = HYDROGEN_OVERRIDES.get((_residue, _name), _hydrogens)
        ATOM_PROPERTIES[_residue, _name] = (_hybridization, _aromatic, _hydrogens, _charge)
    BONDS[_residue] = BACKBONE_BONDS + _bonds