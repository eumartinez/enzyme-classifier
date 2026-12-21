"""Class definitions shared by the download client, the pipeline and the app.

The seven official Enzyme Commission classes keep their numbers 1-7. An extra
negative-control class, numbered 8, holds proteins that are **not** enzymes, so
the model can answer "this is not an enzyme" instead of forcing every protein
into one of the EC classes.

`ec_class_num` in `dataset/labels.csv` and `processed_dataset/manifest.csv` is
1-based; the model works with 0-based indices (`ec_class_num - 1`), so the
non-enzyme class is index 7.
"""

EC_CLASSES: dict[int, str] = {
    1: "Oxidoreductases",
    2: "Transferases",
    3: "Hydrolases",
    4: "Lyases",
    5: "Isomerases",
    6: "Ligases",
    7: "Translocases",
}

NON_ENZYME_CLASS_NUM = 8
NON_ENZYME_CLASS_NAME = "Non-enzymes"
NON_ENZYME_INDEX = NON_ENZYME_CLASS_NUM - 1

CLASSES: dict[int, str] = {**EC_CLASSES, NON_ENZYME_CLASS_NUM: NON_ENZYME_CLASS_NAME}
CLASS_NAMES: tuple[str, ...] = tuple(CLASSES[number] for number in sorted(CLASSES))
NUM_CLASSES = len(CLASSES)


def is_non_enzyme(index: int, name: str | None = None) -> bool:
    """True for the negative-control class, by index or by class name."""
    return index == NON_ENZYME_INDEX or name == NON_ENZYME_CLASS_NAME


def class_label(index: int, name: str | None = None, separator: str = " · ") -> str:
    """Readable label for a 0-based class index: 'EC 3 · Hydrolases' or 'Non-enzymes'."""
    name = name or CLASSES.get(index + 1, f"Class {index + 1}")
    return name if is_non_enzyme(index, name) else f"EC {index + 1}{separator}{name}"


def class_labels(names: list[str] | tuple[str, ...] | None = None, separator: str = " · ") -> list[str]:
    """Readable labels for every class, in index order."""
    names = list(CLASS_NAMES if names is None else names)
    return [class_label(index, name, separator) for index, name in enumerate(names)]
