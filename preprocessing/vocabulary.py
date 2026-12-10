import numpy as np


class ProteinVocabulary:
    MASTER_ELEMENTS = ("C", "N", "O", "S", "C_ALPHA", "C_BETA")
    MASTER_AMINO_ACIDS = (
        "ALA", "ARG", "ASN", "ASP", "CYS",
        "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO",
        "SER", "THR", "TRP", "TYR", "VAL",
    )

    def __init__(
        self,
        disabled_elements: list[str] | None = None,
        disabled_amino_acids: list[str] | None = None,
    ) -> None:
        disabled_elements = {name.upper() for name in disabled_elements or ()}
        disabled_amino_acids = {name.upper() for name in disabled_amino_acids or ()}
        self.active_elements = tuple(name for name in self.MASTER_ELEMENTS if name not in disabled_elements)
        self.active_amino_acids = tuple(name for name in self.MASTER_AMINO_ACIDS if name not in disabled_amino_acids)
        self._element_index = {name: index for index, name in enumerate(self.active_elements)}
        self._amino_acid_index = {name: index for index, name in enumerate(self.active_amino_acids)}

    def encode_elements(self, elements) -> np.ndarray:
        return self._encode(self._element_index, elements)

    def encode_amino_acids(self, amino_acids) -> np.ndarray:
        return self._encode(self._amino_acid_index, amino_acids)

    @staticmethod
    def _encode(index: dict[str, int], values) -> np.ndarray:
        return np.eye(len(index), dtype=np.float32)[[index[value] for value in values]]