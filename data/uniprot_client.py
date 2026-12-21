import csv
import io
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.classes import CLASSES, EC_CLASSES, NON_ENZYME_CLASS_NUM, class_label

logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)


class UniProtClient:
    SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
    RCSB_URL = "https://files.rcsb.org/download/{}.pdb"
    USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PythonEnzymePipeline/1.0"
    FIELD_NAMES = ("uniprot_id", "ec_class_num", "ec_class_name", "pdb_id", "pdb_filename")
    EC_CLASSES = EC_CLASSES
    CLASSES = CLASSES
    LENGTH_FILTER = "(length:[50 TO 800])"
    # Class 8 is the negative control: reviewed proteins with no EC number and no
    # annotated catalytic activity, i.e. proteins that are not enzymes.
    NON_ENZYME_QUERY = (
        f"(reviewed:true) AND (database:pdb) AND {LENGTH_FILTER} "
        "NOT (ec:*) NOT (cc_catalytic_activity:*)"
    )
    # Same target for every class, including the non-enzyme one, so the dataset
    # stays balanced. EC 6 and EC 7 fall short because UniProt simply has fewer
    # reviewed entries with a PDB structure for them.
    TARGET_PER_CLASS = 700
    TOTAL_TARGET = TARGET_PER_CLASS * len(CLASSES)
    # Be gentle with the public APIs: pause between search pages and PDB downloads.
    SEARCH_DELAY = 0.5
    DOWNLOAD_DELAY = 0.2
    DOWNLOAD_WORKERS = 8

    def __init__(self, dataset_dir="dataset"):
        self.dataset_dir = Path(dataset_dir)
        self.index_file = self.dataset_dir / "labels.csv"
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = self.USER_AGENT
        retry = Retry(total=5, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
        self.session.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retry))

    def load_existing_index(self):
        records, seen_pdbs = [], set()
        class_counts = dict.fromkeys(self.CLASSES, 0)
        if not self.index_file.exists():
            return records, class_counts, seen_pdbs
        with self.index_file.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                pdb_id = row["pdb_id"].lower()
                path = self.dataset_dir / row["pdb_filename"]
                if pdb_id in seen_pdbs or not path.is_file() or path.stat().st_size == 0:
                    continue
                records.append(row)
                seen_pdbs.add(pdb_id)
                class_num = int(row["ec_class_num"])
                if class_num in class_counts:
                    class_counts[class_num] += 1
        return records, class_counts, seen_pdbs

    @staticmethod
    def parse_ec_classes(ec_field):
        return {int(head) for ec in ec_field.split(";") if (head := ec.strip().split(".")[0]).isdigit()}

    @classmethod
    def query_for(cls, class_num: int) -> str:
        if class_num == NON_ENZYME_CLASS_NUM:
            return cls.NON_ENZYME_QUERY
        return (
            f"(reviewed:true) AND (ec:{class_num}.-.-.-) AND (database:pdb) AND {cls.LENGTH_FILTER}"
        )

    @classmethod
    def matches_class(cls, class_num: int, ec_field: str) -> bool:
        ec_classes = cls.parse_ec_classes(ec_field)
        if class_num == NON_ENZYME_CLASS_NUM:
            return not ec_classes
        return ec_classes == {class_num}

    def fetch_entries(self, needed_per_class, seen_pdbs):
        entries = {class_num: [] for class_num in self.CLASSES}
        print("Connecting to the UniProt API...")
        for class_num, needed in needed_per_class.items():
            if needed <= 0:
                continue
            url = self.SEARCH_URL
            params = {
                "query": self.query_for(class_num),
                "format": "tsv",
                "fields": "accession,id,ec,xref_pdb",
                "size": 500,
            }
            try:
                while url and len(entries[class_num]) < needed:
                    response = self.session.get(url, params=params, timeout=30)
                    response.raise_for_status()
                    rows = csv.reader(io.StringIO(response.text), delimiter="\t", quoting=csv.QUOTE_NONE)
                    next(rows, None)
                    for row in rows:
                        if len(entries[class_num]) >= needed:
                            break
                        if len(row) < 4 or not self.matches_class(class_num, row[2]):
                            continue
                        candidates = (pdb.strip().lower() for pdb in row[3].split(";"))
                        pdb_id = next((pdb for pdb in candidates if len(pdb) == 4 and pdb not in seen_pdbs), None)
                        if pdb_id:
                            seen_pdbs.add(pdb_id)
                            entries[class_num].append({
                                "uniprot_id": row[0],
                                "ec_class_num": class_num,
                                "ec_class_name": self.CLASSES[class_num],
                                "pdb_id": pdb_id,
                                "pdb_filename": f"{pdb_id}.pdb",
                            })
                    url, params = response.links.get("next", {}).get("url"), None
                    if url:
                        time.sleep(self.SEARCH_DELAY)
            except requests.RequestException as error:
                print(f"Error fetching class {class_num} ({self.CLASSES[class_num]}): {error}")
        return entries

    def download_pdb(self, entry):
        path = self.dataset_dir / entry["pdb_filename"]
        if path.is_file() and path.stat().st_size > 0:
            return entry
        time.sleep(self.DOWNLOAD_DELAY)
        try:
            response = self.session.get(self.RCSB_URL.format(entry["pdb_id"].upper()), timeout=15)
        except requests.RequestException:
            return None
        if response.status_code != 200 or b"HEADER" not in response.content:
            return None
        temp_path = path.with_suffix(".tmp")
        temp_path.write_bytes(response.content)
        temp_path.replace(path)
        return entry

    def run(self):
        existing, class_counts, seen_pdbs = self.load_existing_index()
        print(f"Initial state: {len(existing)}/{self.TOTAL_TARGET} valid PDB files on disk.")
        if len(existing) >= self.TOTAL_TARGET:
            print(f"Dataset complete ({len(existing)}/{self.TOTAL_TARGET}).")
            return

        needed_per_class = {
            class_num: max(0, self.TARGET_PER_CLASS - class_counts[class_num]) for class_num in self.CLASSES
        }
        entries_by_class = self.fetch_entries(needed_per_class, seen_pdbs)
        for class_num, class_entries in entries_by_class.items():
            label = class_label(class_num - 1, self.CLASSES[class_num])
            print(f"{label}: {len(class_entries)} new PDB files ready to download.")

        entries = [entry for class_entries in entries_by_class.values() for entry in class_entries]
        if not entries:
            print("No new PDB entries found in UniProt.")
            return

        downloaded = 0
        with self.index_file.open("w", encoding="utf-8", newline="") as file, ThreadPoolExecutor(max_workers=self.DOWNLOAD_WORKERS) as executor:
            writer = csv.DictWriter(file, fieldnames=self.FIELD_NAMES)
            writer.writeheader()
            writer.writerows(existing)
            for record in executor.map(self.download_pdb, entries):
                if record:
                    writer.writerow(record)
                    file.flush()
                    downloaded += 1

        print(f"\nDownload finished. Added {downloaded} PDB files.")
        print(f"Total in dataset: {len(existing) + downloaded}/{self.TOTAL_TARGET}")


def main():
    UniProtClient().run()


if __name__ == "__main__":
    main()