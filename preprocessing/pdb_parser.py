from dataclasses import dataclass
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser as BioPdbParser
from Bio.PDB.Atom import DisorderedAtom

from preprocessing.vocabulary import ProteinVocabulary

ATOM_ROLES = {"CA": "C_ALPHA", "CB": "C_BETA"}
PREFERRED_CHAINS = ("A", "B")
AMINO_ACIDS = frozenset(ProteinVocabulary.MASTER_AMINO_ACIDS)


@dataclass(frozen=True, slots=True)
class ProteinAtoms:
    atom_names: tuple[str, ...]
    coordinates: np.ndarray
    chain_ids: tuple[str, ...]
    residue_numbers: np.ndarray
    residue_names: tuple[str, ...]
    elements: tuple[str, ...]


class PdbParser:
    def __init__(self) -> None:
        self._parser = BioPdbParser(QUIET=True, PERMISSIVE=True)

    def parse(self, pdb_path: str | Path) -> ProteinAtoms:
        path = Path(pdb_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Protein PDB file not found: {path}")

        model = next(iter(self._parser.get_structure(path.stem, str(path))), None)
        if model is None:
            raise ValueError(f"No structural model found in: {path}")
        chains = list(model)
        if not chains:
            raise ValueError(f"No chains found in model for: {path}")

        chains.sort(key=self._chain_rank)
        chain = next((c for c in chains if any(self._is_amino_acid(r) for r in c)), chains[0])
        chain_id = str(chain.id).strip() or "_"

        atom_names, coordinates, residue_numbers, residue_names, elements = [], [], [], [], []
        for residue in chain:
            if residue.id[0].strip():
                continue
            residue_name = residue.get_resname().strip().upper()
            residue_number = int(residue.id[1])
            for atom in residue.get_list():
                if isinstance(atom, DisorderedAtom):
                    atom = max(
                        atom.disordered_get_list(),
                        key=lambda alt: -1.0 if alt.get_occupancy() is None else alt.get_occupancy(),
                    )
                atom_name = atom.get_name().strip()
                atom_names.append(atom_name)
                coordinates.append(atom.get_coord())
                residue_numbers.append(residue_number)
                residue_names.append(residue_name)
                elements.append(self._normalize_element(atom_name.upper(), atom.element))

        if not coordinates:
            raise ValueError(f"No valid protein atoms found in: {path}")

        return ProteinAtoms(
            atom_names=tuple(atom_names),
            coordinates=np.ascontiguousarray(coordinates, dtype=np.float32),
            chain_ids=(chain_id,) * len(atom_names),
            residue_numbers=np.asarray(residue_numbers, dtype=np.int32),
            residue_names=tuple(residue_names),
            elements=tuple(elements),
        )

    @staticmethod
    def _chain_rank(chain) -> int:
        key = str(chain.id).strip().upper()
        return PREFERRED_CHAINS.index(key) if key in PREFERRED_CHAINS else len(PREFERRED_CHAINS)

    @staticmethod
    def _is_amino_acid(residue) -> bool:
        return not residue.id[0].strip() and residue.get_resname().strip().upper() in AMINO_ACIDS

    @staticmethod
    def _normalize_element(atom_name: str, element: str | None) -> str:
        element = (element or "").strip().upper()
        if element in ("", "C") and atom_name in ATOM_ROLES:
            return ATOM_ROLES[atom_name]
        return element or atom_name[:1] or "UNK"