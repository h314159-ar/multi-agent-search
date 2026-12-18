"""Create the project environment, build both databases and run offline acceptance."""
import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import venv
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def prepare_movielens():
    config = json.loads((ROOT / "configs/datasets/movielens.json").read_text(encoding="utf-8"))
    directory = ROOT / config["root"]
    missing = [name for name in config["sha256"] if not (directory / name).is_file()]
    if not missing:
        return
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        archive = Path(temporary) / "download.zip"
        with urlopen(URL, timeout=60) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with ZipFile(archive) as bundle:
            for name in missing:
                data = bundle.read(f"ml-latest-small/{name}")
                if hashlib.sha256(data).hexdigest() != config["sha256"][name]:
                    raise ValueError(f"MovieLens source version mismatch: {name}")
                (Path(temporary) / name).write_bytes(data)
        for name in missing:
            (Path(temporary) / name).replace(directory / name)


if __name__ == "__main__":
    python = ROOT / "dsp/Scripts/python.exe"
    if not python.exists():
        venv.create(ROOT / "dsp", with_pip=True)
    def run(*args):
        subprocess.run([str(python), *args], cwd=ROOT, check=True)
    run("-m", "pip", "install", "-r", "requirements.txt")
    prepare_movielens()
    for dataset in ("movielens", "books"):
        run("build_dataset.py", dataset)
    run("check_environment.py")
    run("-m", "unittest", "discover", "-s", "tests")
