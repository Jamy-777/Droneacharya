"""DroneRFb-DIR (Science Data Bank 84cf9101e739402784b1396783881202, V1) -> artifact / capture / group index.

Release layout, read without extracting anything (the download is 68 GB on a disk with 90 GB free):
  outer zip (as downloaded)  ->  twin_droneRFa/twin_droneRF.z01 … .z31 + .zip, a 32-volume split ZIP64 archive
  inner archive              ->  twin_droneRF/train/<original name>.mat   (2,177 files)
                                 twin_droneRF/test/<k>.mat                (2,513 files, renamed)
                                 twin_droneRF/train_labels.txt, test_labels.txt
The outer members are deflate streams, so the inner archive is read by streaming its volumes in order: the
concatenated bytes are the inner archive. Each inner .mat is MAT v7.3 (HDF5) with float32 rows I and Q.

Name grammar (train_labels.txt; test_labels.txt maps test/<k>.mat to the original name on line k):
  <model><unit>_<IN|OUT>[_S<setting>]_slice_<n>.mat     e.g. D1_IN_S2_slice_47.mat
  background_slice_<n>.mat                                (one background recording, 62 slices)
  model letters A, C, D, E, F, G; three physical units each (JEIT 2025 paper: A Mavic 3 Pro, C Mini 2 SE,
  D Mini 4 Pro, E Mini 3, F Air 3, G Air 2S)

  artifact = one inner .mat file
  capture  = the artifact (one 50 ms slice)
  group    = one recording: <unit>_<env>[_<setting>] (72 drone recordings) or background (1)
"""
import io
import re
import struct
import zipfile
import zlib
from pathlib import Path

import json

from ..paths import INTERIM, RAW

DATASET = "dronerfb_dir"
LOCAL_DIR = "dronerfb_dir/original"
ZIP_NAME = "84cf9101e739402784b1396783881202_V1 (1).zip"
INNER = "twin_droneRFa/twin_droneRF"
VOLUMES = [f"{INNER}.z{k:02d}" for k in range(1, 32)] + [f"{INNER}.zip"]
SAMPLE_RATE_HZ = 80e6            # paper: 80 MHz sampling of 2.4–2.48 GHz
CENTER_FREQUENCY_HZ = 2.44e9     # INFERRED: the centre of the stated 2.4–2.48 GHz band
MODELS = {"A": "DJI Mavic 3 Pro", "C": "DJI Mini 2 SE", "D": "DJI Mini 4 Pro", "E": "DJI Mini 3", "F": "DJI Air 3",
          "G": "DJI Air 2S"}
NAME = re.compile(r"^(?:(?P<unit>[ACDEFG][1-3])_(?P<env>IN|OUT)(?:_(?P<setting>S\d))?|background)_slice_(?P<slice>\d+)\.mat$")


def outer_zip(raw_root=RAW):
    return Path(raw_root) / LOCAL_DIR / ZIP_NAME


def central_directory(zip_path):
    """The inner archive's entries (from the ZIP64 central directory at the end of the last volume)."""
    with zipfile.ZipFile(zip_path) as z, z.open(VOLUMES[-1]) as f:
        tail = b""
        while chunk := f.read(1 << 25):
            tail = (tail + chunk)[-(8 << 20):]
    end = tail.rfind(b"PK\x06\x06")
    size = struct.unpack("<IQHHIIQQQQ", tail[end:end + 56])[8]
    cd, entries, p = tail[end - size:end], [], 0
    while cd[p:p + 4] == b"PK\x01\x02":
        (_, _, _, flag, method, mtime, mdate, crc, csize, usize, nlen, xlen, clen, disk, _, _, offset) = \
            struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        entries.append({"name": cd[p + 46:p + 46 + nlen].decode("utf-8"), "method": method, "crc": crc, "csize": csize,
                        "usize": usize, "disk": disk, "offset": offset,
                        "mtime": f"{1980 + (mdate >> 9):04d}-{(mdate >> 5) & 15:02d}-{mdate & 31:02d}T"
                                 f"{mtime >> 11:02d}:{(mtime >> 5) & 63:02d}:{(mtime & 31) * 2:02d}"})
        p += 46 + nlen + xlen + clen
    return entries


def member(zip_path, entry):
    """One inner member's bytes, read by decompressing its volume up to its offset (fine for small files)."""
    with zipfile.ZipFile(zip_path) as z, z.open(VOLUMES[entry["disk"]]) as f:
        skip = entry["offset"]
        while skip:
            skip -= len(f.read(min(skip, 1 << 25)))
        header = f.read(30)
        nlen, xlen = struct.unpack("<HH", header[26:30])
        f.read(nlen + xlen)
        data = f.read(entry["csize"])
    raw = zlib.decompress(data, -15) if entry["method"] == 8 else data
    if zlib.crc32(raw) != entry["crc"]:
        raise ValueError(f"{entry['name']}: CRC mismatch")
    return raw


class _Chain(io.RawIOBase):
    """The volumes' decompressed bytes as one forward-only stream."""

    def __init__(self, zip_path):
        self.z = zipfile.ZipFile(zip_path)
        self.queue = list(VOLUMES)
        self.f = None

    def readable(self):
        return True

    def readinto(self, b):
        while True:
            if self.f is None:
                if not self.queue:
                    return 0
                self.f = self.z.open(self.queue.pop(0))
            n = self.f.readinto(b)
            if n:
                return n
            self.f.close()
            self.f = None

    def close(self):
        if self.f:
            self.f.close()
        self.z.close()
        super().close()


def frames(zip_path):
    """Yield (inner name, method, crc, compressed bytes) for every inner file, in stored order."""
    reader = io.BufferedReader(_Chain(zip_path), buffer_size=1 << 24)
    if reader.read(4) != b"PK\x07\x08":
        raise ValueError("not a split archive")
    while True:
        head = reader.read(30)
        if head[:4] != b"PK\x03\x04":
            break                                   # the central directory starts
        _, _, flag, method, _, _, crc, csize, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", head)
        name = reader.read(nlen).decode("utf-8")
        extra = reader.read(xlen)
        if csize == 0xFFFFFFFF:                     # ZIP64 sizes in the extra field
            csize = struct.unpack("<QQ", extra[4:20])[1]
        if flag & 8:
            raise ValueError(f"{name}: data descriptors not supported")
        data = reader.read(csize)
        if not name.endswith("/"):
            yield name, method, crc, data
    reader.close()


def inflate(name, method, crc, data):
    raw = zlib.decompress(data, -15) if method == 8 else data
    if zlib.crc32(raw) != crc:
        raise ValueError(f"{name}: CRC mismatch")
    return raw


def stream(zip_path):
    """Yield (inner name, bytes) for every inner file in stored order, CRC-checked."""
    for name, method, crc, data in frames(zip_path):
        yield name, inflate(name, method, crc, data)


def labels(zip_path, entries):
    """Inner name -> (original name, official split, official label)."""
    by_name = {e["name"]: e for e in entries}
    out = {}
    for split in ("train", "test"):
        text = member(zip_path, by_name[f"twin_droneRF/{split}_labels.txt"]).decode("utf-8")
        for k, line in enumerate(l for l in text.splitlines() if l.strip()):
            original, label = line.split()
            inner = f"twin_droneRF/train/{original}" if split == "train" else f"twin_droneRF/test/{label}.mat"
            out[inner] = (original, split, label if split == "train" else None)
    return out


def parse(original):
    m = NAME.match(original)
    if not m:
        raise ValueError(f"{original}: name does not follow the grammar")
    unit = m["unit"]
    recording = f"{unit}_{m['env']}" + (f"_{m['setting']}" if m["setting"] else "") if unit else "background"
    return {"unit": unit, "model": unit[0] if unit else None, "env": m["env"], "setting": m["setting"],
            "slice": int(m["slice"]), "recording": recording}


def build(raw_root=RAW, inventory=None):
    """Index tables. `inventory` (from scripts/inventory_dronerfb_dir.py) supplies verified per-file facts."""
    zip_path = outer_zip(raw_root)
    if inventory is None and (INTERIM / DATASET / "inventory.json").exists():
        inventory = json.loads((INTERIM / DATASET / "inventory.json").read_text(encoding="utf-8"))
    directory = central_directory(zip_path)
    entries = [e for e in directory if e["name"].endswith(".mat")]
    names = labels(zip_path, directory)
    inv = {r["inner"]: r for r in (inventory or [])}
    artifacts, captures, groups, lineage, evidence = [], [], {}, [], []
    for e in sorted(entries, key=lambda e: e["name"]):
        original, split, official_label = names[e["name"]]
        p = parse(original)
        stored = e["name"].removeprefix("twin_droneRF/")
        capture_id = f"{DATASET}/{original.removesuffix('.mat')}"
        group_id = f"{DATASET}/{p['recording']}"
        r = inv.get(e["name"], {})
        artifacts.append({
            "artifact_id": f"{DATASET}/{stored}", "dataset_id": DATASET,
            "storage_relpath": f"{LOCAL_DIR}/{ZIP_NAME}",
            "member_chain": [f"{INNER}.zip (32-volume split ZIP64)", e["name"]],
            "size_bytes": e["usize"], "crc32": f"{e['crc']:08x}", "member_mtime": e["mtime"],
            "media_type": "application/x-hdf5 (MAT v7.3)", "capture_id": capture_id, "channel": None, "part_index": None})
        captures.append({
            "capture_id": capture_id, "dataset_id": DATASET, "group_id": group_id, "n_artifacts": 1,
            "stored_in": None, "stored_index": None, "channels": ["I", "Q"], "recorded_at": None,
            "start_s": None, "duration_s": r["n_samples"] / SAMPLE_RATE_HZ if r else None,
            "center_frequency_hz": CENTER_FREQUENCY_HZ, "sample_rate_hz": SAMPLE_RATE_HZ, "reference_snr_db": None,
            "official_split": split, "label_uas_present": p["unit"] is not None,
            "label_emitter": "uas_link" if p["unit"] else "none", "label_class": p["unit"],
            "label_condition": None if not p["unit"] else f"{p['env']}" + (f" {p['setting']}" if p["setting"] else ""),
            "label_source": "file name grammar (train_labels.txt / test_labels.txt)", "label_status": "AUTHOR_DOC"})
        if split == "test":
            lineage.append({"subject": f"{DATASET}/{stored}", "relation": "renamed_from", "object": original,
                            "method": "test_labels.txt line order", "status": "VERIFIED"})
        groups.setdefault(group_id, 0)
        groups[group_id] += 1
    group_rows = [{"group_id": g, "dataset_id": DATASET, "kind": "recording",
                   "basis": "slices sharing <unit>_<env>[_<setting>] (or background), numbered consecutively",
                   "status": "INFERRED", "n_captures": n} for g, n in sorted(groups.items())]
    evidence += [
        _ev(DATASET, "models", "; ".join(f"{k} = {v}" for k, v in MODELS.items()), "AUTHOR_DOC",
            "JEIT 2025, doi:10.11999/JEIT240804 (article page)"),
        _ev(DATASET, "sample_rate_hz", SAMPLE_RATE_HZ, "AUTHOR_DOC", "JEIT 2025 article page"),
        _ev(DATASET, "center_frequency_hz", CENTER_FREQUENCY_HZ, "INFERRED", "centre of the stated 2.4–2.48 GHz band"),
        _ev(DATASET, "files", f"{len(entries)} .mat ({sum(names[e['name']][1] == 'train' for e in entries)} train, "
            f"{sum(names[e['name']][1] == 'test' for e in entries)} test)", "VERIFIED", "inner central directory"),
        _ev(DATASET, "recordings", f"{len(groups)} ({len(groups) - 1} drone + 1 background)", "VERIFIED", "file names"),
        _ev(DATASET, "background_recordings", 1, "VERIFIED", "file names: background_slice_1..62 only"),
    ]
    if inv:
        n = [r["n_samples"] for r in inv.values()]
        evidence += [
            _ev(DATASET, "samples_per_file", f"{min(n)}–{max(n)}", "VERIFIED", "scripts/inventory_dronerfb_dir.py", len(n)),
            _ev(DATASET, "crc_checked", "all files match the archive CRC", "VERIFIED", "scripts/inventory_dronerfb_dir.py", len(n)),
        ]
    return {"artifacts": artifacts, "captures": captures, "groups": group_rows, "lineage": lineage, "evidence": evidence}


def _ev(entity, field, value, status, source, n=None):
    return {"entity_id": entity, "field": field, "value": str(value), "status": status, "source": source, "n": n}
