"""Fetch one missing baseline archive without keeping the archive or the full 3D samples.

Usage:  .venv\\Scripts\\python.exe scripts\\00_fetch_archive.py multi-partial ppca_icm

The .tar.gz is read as it downloads and is never saved (nothing goes to the Hugging Face
cache). Kept:
  - the upstream *_mean.npz files, unchanged, in ../ThousandWorlds/results/models/...
  - the ensemble samples cut to Ts, ASR, OLR, in data/<subset>/<method>/
Each full sample file is held on disk only until it has been cut down. Nothing is moved
into place unless the checksum, test order and released RMSEs all match.
"""

import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import thousandworlds as tw
from huggingface_hub import hf_hub_url

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT.parent / "ThousandWorlds"
DATA = UPSTREAM / "dataset"
FIELDS = ("surface_temperature", "asr", "olr")

# archive member -> (protocol, name of the reduced sample file)
SAMPLES = {"predictions.npz": ("standard", "predictions_samples_3var.npz"),
           "predictions_shared_planets.npz":
               ("shared_planets", "predictions_shared_planets_samples_3var.npz")}
MEANS = {"predictions_mean.npz": "standard",
         "predictions_shared_planets_mean.npz": "shared_planets"}


# Free disk space in decimal gigabytes.
def free_gb():
    return shutil.disk_usage(PROJECT).free / 1e9


class HashingReader:
    """Pass bytes through to tarfile while hashing them and reporting progress."""

    def __init__(self, raw):
        self.raw, self.sha, self.count, self.next_report = raw, hashlib.sha256(), 0, 0

    def read(self, size=-1):
        block = self.raw.read(size)
        self.sha.update(block)
        self.count += len(block)
        if self.count >= self.next_report:
            print(f"  downloaded {self.count / 1e9:.2f} GB, free disk {free_gb():.2f} GB", flush=True)
            self.next_report += 250_000_000
        return block


def slice_samples(source, target):
    """Cut a (samples, sims, fields, lat, lon) file to FIELDS, reading one sample at a time."""
    with np.load(source, allow_pickle=False) as npz:
        ids, names = npz["simulation_id"], [tw.public_name(n) for n in npz["field_names"].tolist()]
    # Find Ts, ASR and OLR by name; their positions differ between subsets.
    columns = [names.index(f) for f in FIELDS]
    with zipfile.ZipFile(source) as archive, archive.open("predictions.npy") as f:
        version = np.lib.format.read_magic(f)
        read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read(f)
        assert not fortran and len(shape) == 5, f"unexpected array layout {shape}"
        size = int(np.prod(shape[1:])) * dtype.itemsize
        # Every sample (possible climate) is kept; only the other variables are discarded.
        out = np.empty((shape[0], shape[1], len(columns), *shape[3:]), dtype=dtype)
        for k in range(shape[0]):
            buffer = f.read(size)
            assert len(buffer) == size, "truncated sample file"
            out[k] = np.frombuffer(buffer, dtype=dtype).reshape(shape[1:])[:, columns]
    np.savez_compressed(target, predictions=out, simulation_id=ids, field_names=np.array(FIELDS))
    return shape


def extract(stream, subset, method, staging):
    """Walk the tar stream once; save mean files and cut-down samples into `staging`."""
    prefix = f"results/models/{subset}/{method}/"
    found = []
    # "r|gz" reads the archive strictly front to back, so it never has to be saved.
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.removeprefix("./")
            print(f"  member {name} ({member.size / 1e6:.1f} MB)", flush=True)
            filename = name.removeprefix(prefix)
            if not name.startswith(prefix) or filename not in {**MEANS, **SAMPLES}:
                continue  # configs, metrics and tables are already in the checkout
            target = staging / filename
            with tar.extractfile(member) as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out, 1 << 22)
            if filename in SAMPLES:
                reduced = staging / SAMPLES[filename][1]
                shape = slice_samples(target, reduced)
                target.unlink()  # the full file is only temporary
                print(f"    cut {shape} to 3 variables: {reduced.stat().st_size / 1e6:.1f} MB; "
                      "full file deleted", flush=True)
            found.append(filename)
    return found


def check(subset, method, staging, found):
    """Test order, field names and released RMSEs for everything that was extracted."""
    missing = [f for f in MEANS if f not in found]
    assert "predictions_mean.npz" not in missing, "archive has no predictions_mean.npz"
    for filename in found:
        protocol = MEANS.get(filename) or SAMPLES[filename][0]
        path = staging / (filename if filename in MEANS else SAMPLES[filename][1])
        bundle = tw.load(subset, protocol, data_dir=DATA)
        with np.load(path, allow_pickle=False) as npz:
            assert np.array_equal(npz["simulation_id"], bundle.test_ids), f"order differs: {path.name}"
            values = npz["predictions"]
        assert np.isfinite(values).all() or filename in MEANS, f"non-finite values: {path.name}"
        print(f"  {path.name}: shape {values.shape}, test order matches")
        if filename not in MEANS:
            continue
        reference = UPSTREAM / "results" / "models" / subset / method / f"metrics_{protocol}.json"
        released = json.loads(reference.read_text())["rmse"]["per_variable"]
        scored = tw.evaluate.score(path, data_dir=DATA, subset=subset, protocol=protocol,
                                   include_probabilistic=False)["rmse"]["per_variable"]
        for variable in FIELDS:
            print(f"    RMSE {variable}: released {released[variable]:.4f}, "
                  f"recomputed {scored[variable]:.4f}")
            assert abs(released[variable] - scored[variable]) < 1e-3, f"RMSE mismatch: {path.name}"


def main(subset, method):
    assert subset in tw.BENCHMARK_SUBSETS and method in ("gplfr", "ppca_icm")
    archive = f"results-baselines-{subset}-{method}.tar.gz"
    mean_dir = UPSTREAM / "results" / "models" / subset / method
    sample_dir = PROJECT / "data" / subset / method
    if (mean_dir / "predictions_mean.npz").exists():
        print(f"{subset}/{method} is already present; nothing to do.")
        return
    print(f"Free disk before: {free_gb():.2f} GB")
    assert free_gb() > 5.0, "need at least 5 GB free"

    # Pinned to the same dataset release as the official downloader, with its published
    # checksum (a fingerprint that changes if even one byte differs).
    url = hf_hub_url(tw.HF_REPO_ID, f"archives/{archive}", repo_type="dataset",
                     revision=tw.HF_REVISION)
    with urllib.request.urlopen(url + ".sha256", timeout=60) as response:
        expected = response.read().decode().split()[0]

    staging = PROJECT / "data" / "_staging" / f"{subset}-{method}"
    staging.mkdir(parents=True)  # fails if left over, so nothing unknown gets deleted
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            reader = HashingReader(response)
            found = extract(reader, subset, method, staging)
            while reader.read(1 << 22):  # hash any bytes after the last tar member
                pass
        assert reader.sha.hexdigest() == expected, "checksum mismatch"
        print(f"Checksum matches ({reader.count / 1e9:.2f} GB downloaded)")
    except BaseException:
        shutil.rmtree(staging)  # incomplete or corrupt: remove what this run created
        print(f"Download failed; temporary files removed. Free disk: {free_gb():.2f} GB")
        raise

    # A failed check keeps the staged files, so they can be examined without re-downloading.
    check(subset, method, staging, found)
    # All checks passed: move the files to their final places without overwriting anything.
    sample_dir.mkdir(parents=True, exist_ok=True)
    for filename in found:
        if filename in MEANS:
            destination = mean_dir / filename
        else:
            destination = sample_dir / SAMPLES[filename][1]
        assert not destination.exists(), f"refusing to overwrite {destination}"
        source = staging / (filename if filename in MEANS else destination.name)
        shutil.move(source, destination)
        print(f"  saved {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
    staging.rmdir()
    print(f"Done. Free disk after: {free_gb():.2f} GB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
