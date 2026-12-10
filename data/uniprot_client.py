import csv
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)


class UniProtClient:
    SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
    RCSB_URL = "https://files.rcsb.org/download/{}.pdb"
    USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PythonEnzymePipeline/1.0"
    FIELD_NAMES = ("uniprot_id", "ec_class_num", "ec_class_name", "pdb_id", "pdb_filename")
    EC_CLASSES = {
        1: "Oxidoreductases",
        2: "Transferases",
        3: "Hydrolases",
        4: "Lyases",
        5: "Isomerases",
        6: "Ligases",
        7: "Translocases",
    }
    TOTAL_TARGET = 5000
    TARGET_PER_CLASS = TOTAL_TARGET // len(EC_CLASSES)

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
        class_counts = dict.fromkeys(self.EC_CLASSES, 0)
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
                ec_class = int(row["ec_class_num"])
                if ec_class in class_counts:
                    class_counts[ec_class] += 1
        return records, class_counts, seen_pdbs

    @staticmethod
    def parse_ec_classes(ec_field):
        return {int(head) for ec in ec_field.split(";") if (head := ec.strip().split(".")[0]).isdigit()}

    def fetch_entries(self, needed_per_class, seen_pdbs):
        entries = {ec_class: [] for ec_class in self.EC_CLASSES}
        print("Connecting to the UniProt API...")
        for ec_class, needed in needed_per_class.items():
            if needed <= 0:
                continue
            url = self.SEARCH_URL
            params = {
                "query": f"(reviewed:true) AND (ec:{ec_class}.-.-.-) AND (database:pdb) AND (length:[50 TO 800])",
                "format": "tsv",
                "fields": "accession,id,ec,xref_pdb",
                "size": 500,
            }
            try:
                while url and len(entries[ec_class]) < needed:
                    response = self.session.get(url, params=params, timeout=30)
                    response.raise_for_status()
                    rows = csv.reader(io.StringIO(response.text), delimiter="\t", quoting=csv.QUOTE_NONE)
                    next(rows, None)
                    for row in rows:
                        if len(entries[ec_class]) >= needed:
                            break
                        if len(row) < 4 or self.parse_ec_classes(row[2]) != {ec_class}:
                            continue
                        candidates = (pdb.strip().lower() for pdb in row[3].split(";"))
                        pdb_id = next((pdb for pdb in candidates if len(pdb) == 4 and pdb not in seen_pdbs), None)
                        if pdb_id:
                            seen_pdbs.add(pdb_id)
                            entries[ec_class].append({
                                "uniprot_id": row[0],
                                "ec_class_num": ec_class,
                                "ec_class_name": self.EC_CLASSES[ec_class],
                                "pdb_id": pdb_id,
                                "pdb_filename": f"{pdb_id}.pdb",
                            })
                    url, params = response.links.get("next", {}).get("url"), None
            except requests.RequestException as error:
                print(f"Error fetching EC class {ec_class}: {error}")
        return entries

    def download_pdb(self, entry):
        path = self.dataset_dir / entry["pdb_filename"]
        if path.is_file() and path.stat().st_size > 0:
            return entry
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

        needed_per_class = {ec_class: max(0, self.TARGET_PER_CLASS - class_counts[ec_class]) for ec_class in self.EC_CLASSES}
        entries_by_class = self.fetch_entries(needed_per_class, seen_pdbs)
        for ec_class, class_entries in entries_by_class.items():
            print(f"EC class {ec_class} ({self.EC_CLASSES[ec_class]}): {len(class_entries)} new PDB files ready to download.")

        entries = [entry for class_entries in entries_by_class.values() for entry in class_entries]
        if not entries:
            print("No new PDB entries found in UniProt.")
            return

        downloaded = 0
        with self.index_file.open("w", encoding="utf-8", newline="") as file, ThreadPoolExecutor(max_workers=16) as executor:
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