from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from preprocessing.residue_templates import ATOM_PROPERTIES, BONDS, SINGLE

EDGE_TYPES = (
    "covalent_single",
    "covalent_double",
    "covalent_aromatic",
    "hydrogen_bond",
    "salt_bridge",
    "hydrophobic",
    "proximity",
)
HYDROGEN_BOND, SALT_BRIDGE, HYDROPHOBIC, PROXIMITY = range(3, 7)
HYBRIDIZATIONS = ("SP2", "SP3")
HYDROGEN_SCALE = 3.0
PHYSICOCHEMICAL_COLUMNS = 5

COVALENT_MAX_DISTANCE = 2.2
PEPTIDE_MAX_DISTANCE = 2.0
DISULFIDE_MAX_DISTANCE = 2.5
HYDROGEN_BOND_MAX_DISTANCE = 3.5
SALT_BRIDGE_MAX_DISTANCE = 4.0
HYDROPHOBIC_MAX_DISTANCE = 4.5
MIN_BOND_SEPARATION = 3
GASTEIGER_ITERATIONS = 6
GASTEIGER_DAMPING = 0.5

GASTEIGER_PARAMETERS = {
    ("C", False): (7.98, 9.18, 1.88),
    ("C", True): (8.79, 9.32, 1.51),
    ("N", False): (11.54, 10.82, 1.36),
    ("N", True): (12.87, 11.15, 0.85),
    ("O", False): (14.18, 12.92, 1.39),
    ("O", True): (17.07, 13.79, 0.47),
    ("S", False): (10.14, 9.13, 1.38),
}
GASTEIGER_HYDROGEN = (7.17, 6.24, -0.56)
GASTEIGER_HYDROGEN_PLUS = 20.02
BACKBONE_CARBONS = frozenset({"CA", "C"})


@dataclass(frozen=True, slots=True)
class ChemicalAnnotation:
    valid: np.ndarray
    residue_numbers: np.ndarray
    hybridization: np.ndarray
    aromatic: np.ndarray
    hydrogens: np.ndarray
    charge: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    hydrophobic: np.ndarray
    bond_keys: np.ndarray
    bond_types: np.ndarray
    nearby_keys: np.ndarray

    def edge_types(self, first: np.ndarray, second: np.ndarray, distances: np.ndarray) -> np.ndarray:
        count = len(self.residue_numbers)
        low, high = np.minimum(first, second), np.maximum(first, second)
        keys = low.astype(np.int64) * count + high
        eligible = ~np.isin(keys, self.nearby_keys) & (self.residue_numbers[first] != self.residue_numbers[second])

        def both(flag_a, flag_b, limit):
            pair = (flag_a[first] & flag_b[second]) | (flag_b[first] & flag_a[second])
            return eligible & pair & (distances <= limit)

        types = np.full(len(keys), PROXIMITY, dtype=np.int64)
        types[both(self.hydrophobic, self.hydrophobic, HYDROPHOBIC_MAX_DISTANCE)] = HYDROPHOBIC
        types[both(self.donor, self.acceptor, HYDROGEN_BOND_MAX_DISTANCE)] = HYDROGEN_BOND
        types[both(self.positive, self.negative, SALT_BRIDGE_MAX_DISTANCE)] = SALT_BRIDGE
        if len(self.bond_keys):
            position = np.minimum(np.searchsorted(self.bond_keys, keys), len(self.bond_keys) - 1)
            covalent = self.bond_keys[position] == keys
            types[covalent] = self.bond_types[position[covalent]]
        return types


def annotate(
    residue_names: np.ndarray, atom_names: np.ndarray, residue_numbers: np.ndarray, coordinates: np.ndarray
) -> ChemicalAnnotation:
    valid = np.fromiter(
        ((residue, atom) in ATOM_PROPERTIES for residue, atom in zip(residue_names, atom_names)),
        dtype=bool,
        count=len(atom_names),
    )
    if not valid.any():
        raise ValueError("No atoms match the vocabulary")
    residues, names = residue_names[valid], atom_names[valid]
    numbers, positions = residue_numbers[valid], coordinates[valid].astype(np.float64)
    count = len(names)
    properties = [ATOM_PROPERTIES[residue, atom] for residue, atom in zip(residues, names)]
    elements = np.array([atom[0] for atom in names])
    hydrogens = np.array([hydrogens for _, _, hydrogens, _ in properties], dtype=np.int64)
    initial_charge = np.array([charge for *_, charge in properties], dtype=np.float64)

    lookup = {(int(number), atom): index for index, (number, atom) in enumerate(zip(numbers, names))}
    bonds = []
    for number, residue in dict(zip(numbers.tolist(), residues.tolist())).items():
        for first, second, kind in BONDS[residue]:
            pair = (lookup.get((number, first)), lookup.get((number, second)))
            if None not in pair:
                bonds.append((*pair, kind))
    ordered = sorted(set(numbers.tolist()))
    for previous, following in zip(ordered, ordered[1:]):
        pair = (lookup.get((previous, "C")), lookup.get((following, "N")))
        if None not in pair and np.linalg.norm(positions[pair[0]] - positions[pair[1]]) <= PEPTIDE_MAX_DISTANCE:
            bonds.append((*pair, SINGLE))
    sulfurs = np.flatnonzero((residues == "CYS") & (names == "SG"))
    if len(sulfurs) > 1:
        for first, second in cKDTree(positions[sulfurs]).query_pairs(DISULFIDE_MAX_DISTANCE):
            pair = (sulfurs[first], sulfurs[second])
            if numbers[pair[0]] != numbers[pair[1]]:
                bonds.append((*pair, SINGLE))
                hydrogens[list(pair)] = 0

    bond_array = np.array(bonds, dtype=np.int64).reshape(-1, 3)
    lengths = np.linalg.norm(positions[bond_array[:, 0]] - positions[bond_array[:, 1]], axis=1)
    bond_array = bond_array[lengths <= COVALENT_MAX_DISTANCE]
    first, second, kinds = bond_array.T

    pi_bonded = np.bincount(first[kinds > 0], minlength=count) + np.bincount(second[kinds > 0], minlength=count) > 0
    polar_neighbor = np.zeros(count, dtype=bool)
    polar_neighbor[first[np.isin(elements[second], ("N", "O"))]] = True
    polar_neighbor[second[np.isin(elements[first], ("N", "O"))]] = True

    bond_keys = np.minimum(first, second) * count + np.maximum(first, second)
    order = np.argsort(bond_keys)
    adjacency = coo_matrix((np.ones(len(first)), (first, second)), shape=(count, count)).tocsr()
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.float64)
    reach, frontier = adjacency.copy(), adjacency
    for _ in range(MIN_BOND_SEPARATION - 1):
        frontier = (frontier @ adjacency > 0).astype(np.float64)
        reach = reach + frontier
    reach = reach.tocoo()
    upper = reach.row < reach.col

    return ChemicalAnnotation(
        valid=valid,
        residue_numbers=numbers,
        hybridization=np.array([HYBRIDIZATIONS.index(hybridization) for hybridization, *_ in properties]),
        aromatic=np.array([aromatic for _, aromatic, *_ in properties]),
        hydrogens=hydrogens,
        charge=_gasteiger(elements, pi_bonded, hydrogens, initial_charge, first, second)[0],
        donor=np.isin(elements, ("N", "O")) & (hydrogens > 0),
        acceptor=(elements == "O") | ((residues == "HIS") & (names == "ND1")),
        positive=initial_charge > 0,
        negative=initial_charge < 0,
        hydrophobic=(elements == "C") & ~np.isin(names, tuple(BACKBONE_CARBONS)) & ~polar_neighbor,
        bond_keys=bond_keys[order],
        bond_types=kinds[order],
        nearby_keys=np.unique(reach.row[upper].astype(np.int64) * count + reach.col[upper]),
    )


def _gasteiger(
    elements: np.ndarray,
    pi_bonded: np.ndarray,
    hydrogens: np.ndarray,
    initial_charge: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    count = len(elements)
    parameters = np.array([GASTEIGER_PARAMETERS[element, bool(pi)] for element, pi in zip(elements, pi_bonded)])
    a, b, c = parameters.T
    cation = parameters.sum(axis=1)
    charge, hydrogen_charge, damping = initial_charge.copy(), np.zeros(count), GASTEIGER_DAMPING
    for _ in range(GASTEIGER_ITERATIONS):
        negativity = a + b * charge + c * charge**2
        hydrogen_negativity = (
            GASTEIGER_HYDROGEN[0] + GASTEIGER_HYDROGEN[1] * hydrogen_charge + GASTEIGER_HYDROGEN[2] * hydrogen_charge**2
        )
        difference = negativity[second] - negativity[first]
        transfer = difference / np.where(difference > 0, cation[first], cation[second]) * damping
        change = np.bincount(first, transfer, count) - np.bincount(second, transfer, count)
        hydrogen_difference = hydrogen_negativity - negativity
        hydrogen_transfer = (
            hydrogen_difference / np.where(hydrogen_difference > 0, cation, GASTEIGER_HYDROGEN_PLUS) * damping
        )
        charge = charge + change + hydrogens * hydrogen_transfer
        hydrogen_charge = hydrogen_charge - hydrogen_transfer
        damping *= GASTEIGER_DAMPING
    return charge, hydrogen_charge