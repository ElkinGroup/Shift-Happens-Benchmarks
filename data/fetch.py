"""Download the data the benchmarks need into data/, each file checked against its SHA-256 before it is unpacked.

    python data/fetch.py terpenes    # terpene mixtures of Chaux et al., doi 10.5281/zenodo.4897295 (CC BY 4.0, 91 MB)
    python data/fetch.py oprd        # OPRD-Imp of Kim et al., doi 10.6084/m9.figshare.34075524, version 1 (CC BY 4.0, 0.6 MB)
    python data/fetch.py deposit     # spectra of the 25 simulated mixtures, from this paper's data deposit, doi 10.5281/zenodo.25333041 (94 MB)

Data published by others is fetched from where its authors keep it and is not copied into the deposit.

The solvent test needs no download: its shift table (Fulmer et al., doi 10.1021/om100106e) is part of the app.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RAW = DATA_DIR / "raw"
TERPENES = {"name": "Data_bifrost_terpenes_US.zip",
            "url": "https://zenodo.org/records/4897295/files/Data_bifrost_terpenes_US.zip?download=1",
            "sha256": "307d845796b83592177c33ecb8c18d0b140974b4d811c7af34a2cbd143172937"}
OPRD = {"name": "OPRD_imp.json", "url": "https://ndownloader.figshare.com/files/71088777",
        "sha256": "173c121c6d1474f732ec7a32b47607ec567dbf693645d4b8e19bf45a63a4280f"}
DEPOSIT_RECORD = "25333041"   # Zenodo record of this paper's data deposit, doi 10.5281/zenodo.25333041
DEPOSIT_URL = "https://zenodo.org/records/{record}/files/{name}?download=1"
DEPOSIT_FILES = ("simulated_mixtures_spectra.zip",)   # what the benchmarks read of the deposit; unpacks to data/bundles/oprd25/


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checksums(text: str) -> dict[str, str]:
    """{file: SHA-256} from the lines of the deposit's SHA256SUMS.txt, which are those ``sha256sum`` prints: the hash,
    a space, ``*`` (the file was read as bytes) or a second space, and the file's name in the deposit."""
    sums = {}
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(maxsplit=1)
            sums[name.removeprefix("*")] = digest
    return sums


def fetch(name: str, url: str, sha256: str, folder: Path = RAW, unpack_to: Path | None = None) -> None:
    """Download one file into ``folder`` unless it is already there, stop if its SHA-256 is not the recorded one,
    and unpack it if it is an archive."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if not target.is_file():
        print(f"downloading {name} ...", flush=True)
        part = target.with_name(name + ".part")   # an interrupted download is not mistaken for a finished one
        urllib.request.urlretrieve(url, part)
        part.replace(target)
    found = sha256_file(target)
    if found != sha256:
        raise SystemExit(f"{target}: SHA-256 is {found}, expected {sha256}. Delete the file and fetch again.")
    if unpack_to:
        with zipfile.ZipFile(target) as bundle:
            bundle.extractall(unpack_to)
    print(f"{name}: checked, in {unpack_to or folder}")


def fetch_deposit() -> None:
    """The archives of DEPOSIT_FILES, each checked against its line in data/SHA256SUMS.txt and unpacked into data/."""
    sums = checksums((DATA_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8"))
    for name in DEPOSIT_FILES:
        if name not in sums:
            raise SystemExit(f"{name} has no line in data/SHA256SUMS.txt")
        fetch(name, DEPOSIT_URL.format(record=DEPOSIT_RECORD, name=name), sums[name], unpack_to=DATA_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["terpenes", "oprd", "deposit"])
    what = parser.parse_args().what
    if what == "terpenes":
        fetch(**TERPENES, unpack_to=DATA_DIR / "terpenes")
    elif what == "oprd":
        fetch(**OPRD, folder=DATA_DIR / "oprd_imp")
    else:
        fetch_deposit()


if __name__ == "__main__":
    main()
