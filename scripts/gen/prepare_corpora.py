"""Extract the external noise corpora in data_ext/ into 16 kHz mono wavs + an inventory (exp/r2-gen).

  data_ext/dl_demand/<ENV>_16k.zip   -> data_ext/demand/<ENV>/ch01.wav       (channel 1 only)
  data_ext/dl_esc50/ESC-50-master.zip -> data_ext/esc50/audio/*.wav (44.1 -> 16 kHz, resample_poly 160/441)
                                         data_ext/esc50/esc50.csv
  data_ext/dl_musan/musan.tar.gz     -> data_ext/musan/noise/{free-sound,sound-bible}/*.wav (16 kHz as shipped)
Archives are untrusted: members are checked to stay inside the target (zip) / tarfile filter="data" (tar),
and only the needed members are extracted. Writes data_ext/inventory.json (archive SHA-256, sizes,
file counts, hours). Run: python -I scripts/gen/prepare_corpora.py [--corpus demand esc50 musan]
exp/r2-final z12 (people-rich scenes):
  --corpus cochl_select tau_select   selection lists from the remote central directories (remote_zip.py list-split /
                                     list), round-robin over CochlScene users / TAU recording locations, capped per class
  (fetch: remote_zip.py fetch-split ... CochlScene.zip 6 data_ext/dl_cochl/selected.txt data_ext/dl_cochl;
          remote_zip.py fetch ...audio.<k>.zip data_ext/dl_tau/selected_<k>.txt data_ext/dl_tau)
  --corpus cochl tau                 -> data_ext/{cochl,tau}/<class>/<name>.wav (16 kHz, 16-bit) + meta.csv
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parents[2]
EXT = REPO / "data_ext"
DEMAND_ENVS = ("DKITCHEN", "DLIVING", "DWASHING", "NFIELD", "NPARK", "NRIVER", "OHALLWAY", "OMEETING",
               "OOFFICE", "PCAFETER", "PRESTO", "PSTATION", "SPSQUARE", "STRAFFIC", "TBUS", "TCAR", "TMETRO")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_name(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"unsafe archive member: {name}")
    return p


def hours(files) -> float:
    return sum(sf.info(str(f)).frames / sf.info(str(f)).samplerate for f in files) / 3600


def write16(path: Path, x: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 32767 / 32768), sr, subtype="PCM_16")


def demand(inv: dict) -> None:
    out, archives = EXT / "demand", {}
    for env in DEMAND_ENVS:
        z = EXT / "dl_demand" / f"{env}_16k.zip"
        archives[z.name] = {"sha256": sha256(z), "bytes": z.stat().st_size}
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.namelist() if safe_name(m).name == "ch01.wav"]
            assert len(members) == 1, (env, members)
            x, sr = sf.read(io.BytesIO(zf.read(members[0])), dtype="float64")
            assert sr == 16000 and x.ndim == 1, (env, sr, x.shape)
            write16(out / env / "ch01.wav", x)
    files = sorted(out.glob("*/ch01.wav"))
    inv["demand"] = {"archives": archives, "files": len(files), "hours": hours(files)}


def esc50(inv: dict) -> None:
    z = EXT / "dl_esc50" / "ESC-50-master.zip"
    out = EXT / "esc50"
    n = 0
    with zipfile.ZipFile(z) as zf:
        for m in zf.namelist():
            p = safe_name(m)
            if p.name == "esc50.csv" and "meta" in p.parts:
                (out).mkdir(parents=True, exist_ok=True)
                (out / "esc50.csv").write_bytes(zf.read(m))
            elif p.suffix == ".wav" and "audio" in p.parts:
                x, sr = sf.read(io.BytesIO(zf.read(m)), dtype="float64")
                if x.ndim > 1:
                    x = x[:, 0]
                assert sr == 44100, (m, sr)
                write16(out / "audio" / p.name, resample_poly(x, 160, 441))
                n += 1
    files = sorted((out / "audio").glob("*.wav"))
    assert n == len(files) == 2000, n
    inv["esc50"] = {"archives": {z.name: {"sha256": sha256(z), "bytes": z.stat().st_size}},
                    "files": len(files), "hours": hours(files), "resample": "44100 -> 16000 resample_poly(160, 441)"}


def musan(inv: dict) -> None:
    t = EXT / "dl_musan" / "musan.tar.gz"
    out = EXT / "musan"
    digest = sha256(t)
    with tarfile.open(t, "r:gz") as tf:
        for m in tf:
            p = safe_name(m.name)
            if m.isfile() and len(p.parts) >= 3 and p.parts[:2] == ("musan", "noise"):
                tf.extract(m, path=EXT, filter="data")  # -> data_ext/musan/noise/...
    files = sorted((out / "noise").rglob("*.wav"))
    srs = {sf.info(str(f)).samplerate for f in files}
    chans = {sf.info(str(f)).channels for f in files}
    assert srs == {16000} and chans == {1}, (srs, chans)
    inv["musan"] = {"archives": {t.name: {"sha256": digest, "bytes": t.stat().st_size}},
                    "files": len(files), "hours": hours(files)}


# ---------------------------------------------------------------- z10 corpora (exp/r2-ext)
WHAM_URL = "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip"
WHAM_HOURS = {"tr": 14.0, "cv": 2.0, "tt": 4.0}   # -> train_pool / gen_dev / gen_test (location-disjoint splits)
WHAM_BYTES_PER_S = 16000 * 2 * 4                  # 2-channel float32 as shipped
US8K_DROP = {"street_music"}                      # music
FSD_DROP_ROOTS = ("Human_voice", "Music", "Musical_instrument", "Speech", "Singing")


def _crc(s: str) -> int:
    return zlib.crc32(s.encode("utf-8"))


def wham_select(inv: dict) -> None:
    """Write data_ext/dl_wham/selected.txt: per split, clips taken round-robin over the original recordings
    (File ID; clips within a recording ordered by crc32 of the clip name) until WHAM_HOURS is reached."""
    import pandas as pd
    d = EXT / "dl_wham"
    mem = pd.read_csv(d / "members.csv")
    size = dict(zip(mem.name, mem.file_size))
    names = []
    for s, hrs in WHAM_HOURS.items():
        meta = pd.read_csv(d / "wham_noise" / "metadata" / f"noise_meta_{s}.csv")
        meta["member"] = f"wham_noise/{s}/" + meta.utterance_id
        meta["k"] = meta.utterance_id.map(_crc)
        meta = meta.sort_values(["File ID", "k"])
        meta["rank"] = meta.groupby("File ID").cumcount()
        meta["fk"] = meta["File ID"].map(_crc)
        meta = meta.sort_values(["rank", "fk"])
        tot = 0.0
        for m in meta.member:
            if tot >= hrs * 3600:
                break
            names.append(m)
            tot += size[m] / WHAM_BYTES_PER_S
    (d / "selected.txt").write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
    print(f"wham selected {len(names)} clips, {sum(size[n] for n in names) / 1e9:.2f} GB to fetch")


def wham(inv: dict) -> None:
    """data_ext/dl_wham/wham_noise/{tr,cv,tt}/*.wav (fetched by remote_zip.py) -> data_ext/wham/<split>/*.wav
    (channel 0, 16-bit) + data_ext/wham/meta.csv (split, File ID, Location ID, noise band, reverb)."""
    import pandas as pd
    d, out = EXT / "dl_wham", EXT / "wham"
    sel = (d / "selected.txt").read_text(encoding="utf-8").split()
    rows = []
    for s in WHAM_HOURS:
        meta = pd.read_csv(d / "wham_noise" / "metadata" / f"noise_meta_{s}.csv").set_index("utterance_id")
        for m in sel:
            p = safe_name(m)
            if p.parts[1] != s:
                continue
            x, sr = sf.read(str(d / p), dtype="float64")
            assert sr == 16000 and x.ndim == 2, (m, sr, x.shape)
            rel = f"wham/{s}/{p.name}"
            write16(EXT / rel, x[:, 0])
            r = meta.loc[p.name]
            rows.append({"rel": rel, "split": s, "file_id": r["File ID"], "location": r["Location ID"],
                         "band": int(r["Noise Band"]), "reverb": r["Reverberation Level"]})
    pd.DataFrame(rows).sort_values("rel").to_csv(out / "meta.csv", index=False)
    files = [EXT / r["rel"] for r in rows]
    inv["wham"] = {"archives": {"wham_noise.zip": {"url": WHAM_URL, "bytes": 18194930748,
                                                   "md5_published": "d5af15645d521d3920e01954c6cd7594",
                                                   "s3_etag": "03385b2ed63d5db09252d04fe0889148-2170",
                                                   "note": "members read by HTTP range (remote_zip.py), CRC-32 checked"}},
                   "files": len(files), "hours": hours(files), "selection": WHAM_HOURS, "channel": 0}


def us8k(inv: dict) -> None:
    """UrbanSound8K.tar.gz -> data_ext/us8k/audio/<fold>/<name>.wav (16 kHz mono 16-bit, channel 0,
    resample_poly to 16 kHz) + data_ext/us8k/meta.csv. street_music is skipped."""
    import csv as _csv
    from math import gcd
    t = EXT / "dl_us8k" / "UrbanSound8K.tar.gz"
    out = EXT / "us8k"
    digest = sha256(t)
    meta, rows, n_skip = {}, [], 0
    with tarfile.open(t, "r:gz") as tf:  # pass 1: the metadata csv (stored after the audio)
        for m in tf:
            if m.isfile() and safe_name(m.name).name == "UrbanSound8K.csv":
                txt = tf.extractfile(m).read().decode("utf-8")
                meta = {r["slice_file_name"]: r for r in _csv.DictReader(io.StringIO(txt))}
                break
    assert len(meta) == 8732, len(meta)
    with tarfile.open(t, "r:gz") as tf:  # pass 2: audio
        for m in tf:
            p = safe_name(m.name)
            if not m.isfile():
                continue
            if p.suffix.lower() == ".wav" and "audio" in p.parts:
                r = meta[p.name]
                if r["class"] in US8K_DROP:
                    n_skip += 1
                    continue
                x, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float64", always_2d=True)
                x = x[:, 0]
                if sr != 16000:
                    g = gcd(16000, sr)
                    x = resample_poly(x, 16000 // g, sr // g)
                rel = f"us8k/audio/fold{r['fold']}/{Path(p.name).stem}.wav"
                write16(EXT / rel, x)
                rows.append({"rel": rel, "fsid": r["fsID"], "cls": r["class"], "fold": r["fold"],
                             "salience": r["salience"], "orig_sr": sr})
    with open(out / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["rel"]))
    files = [EXT / r["rel"] for r in rows]
    inv["us8k"] = {"archives": {t.name: {"sha256": digest, "bytes": t.stat().st_size,
                                         "md5_zenodo": "9aa69802bbf37fb986f71ec1483a196e"}},
                   "files": len(files), "hours": hours(files), "skipped_street_music": n_skip,
                   "resample": "native (44.1/48/... kHz) -> 16000 resample_poly, channel 0"}


def fsd50k(inv: dict) -> None:
    """FSD50K eval set: FSD50K.eval_audio.{z01,zip} (Info-ZIP split archive) -> data_ext/fsd50k/audio/<id>.wav
    (44.1 -> 16 kHz) for clips with no label under FSD_DROP_ROOTS (any label in the Human_voice / Music subtrees,
    by the FSD50K/AudioSet ontology path in vocabulary.csv + the Speech / Singing names), plus
    data_ext/fsd50k/meta.csv (id, labels, uploader, licence)."""
    import csv as _csv
    d, out = EXT / "dl_fsd50k", EXT / "fsd50k"
    with zipfile.ZipFile(d / "FSD50K.ground_truth.zip") as zf:
        gt = {safe_name(m).name: zf.read(m).decode("utf-8") for m in zf.namelist() if m.endswith(".csv")}
    with zipfile.ZipFile(d / "FSD50K.metadata.zip") as zf:
        info_m = [m for m in zf.namelist() if safe_name(m).name == "eval_clips_info_FSD50K.json"]
        assert len(info_m) == 1, info_m
        clip_info = json.loads(zf.read(info_m[0]).decode("utf-8"))
        onto_m = [m for m in zf.namelist() if safe_name(m).name == "class_info_FSD50K.json"]
    eval_rows = list(_csv.DictReader(io.StringIO(gt["eval.csv"])))
    drop_words = {w.lower() for w in FSD_DROP_ROOTS}
    # vocabulary: index, label, mid; eval.csv: fname, labels (comma-separated label names), mids
    voc = list(_csv.reader(io.StringIO(gt["vocabulary.csv"])))
    label_names = {r[1] for r in voc}

    def dropped(labels: list[str]) -> bool:
        return any(lb.lower() in drop_words or any(w in lb.lower() for w in ("speech", "singing", "music",
                                                                            "voice", "conversation",
                                                                            "musical", "laughter", "shout",
                                                                            "yell", "scream", "whisper",
                                                                            "giggle", "chuckle", "crying",
                                                                            "child_speech", "chant"))
                   for lb in labels)

    keep = {}
    for r in eval_rows:
        labels = r["labels"].split(",")
        assert set(labels) <= label_names, labels
        if not dropped(labels):
            keep[f"{r['fname']}.wav"] = labels
    # The audio is a multi-disk zip64 archive (z01 + zip), which Python's zipfile refuses. It is extracted
    # beforehand with Bandizip's console tool into its own empty directory:
    #   bz x -o:data_ext/dl_fsd50k/x data_ext/dl_fsd50k/FSD50K.eval_audio.zip
    # and only the .wav files directly under FSD50K.eval_audio/ with an expected name are read here.
    xdir = d / "x" / "FSD50K.eval_audio"
    wavs = {p.name: p for p in xdir.glob("*.wav")}
    assert len(wavs) == len(eval_rows), (len(wavs), len(eval_rows))
    rows = []
    for name in sorted(keep):
        x, sr = sf.read(str(wavs[name]), dtype="float64", always_2d=True)
        assert sr == 44100, (name, sr)
        rel = f"fsd50k/audio/{name}"
        write16(EXT / rel, resample_poly(x[:, 0], 160, 441))
        stem = Path(name).stem
        ci = clip_info[stem]
        rows.append({"rel": rel, "fsid": stem, "uploader": ci["uploader"], "license": ci["license"],
                     "labels": ";".join(keep[name])})
    with open(out / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["rel"]))
    files = [EXT / r["rel"] for r in rows]
    inv["fsd50k"] = {"archives": {p: {"sha256": sha256(d / p), "bytes": (d / p).stat().st_size}
                                  for p in ("FSD50K.eval_audio.z01", "FSD50K.eval_audio.zip",
                                            "FSD50K.ground_truth.zip", "FSD50K.metadata.zip")},
                     "files": len(files), "hours": hours(files), "eval_clips": len(eval_rows),
                     "dropped_voice_music": len(eval_rows) - len(keep), "ontology_file": bool(onto_m),
                     "resample": "44100 -> 16000 resample_poly(160, 441)"}


# ---------------------------------------------------------------- z12 corpora (exp/r2-final)
# Scenes with many people. Clips are 10 s; the selection is capped per class (hours) and spread round-robin over the
# split units (CochlScene: contributing user; TAU: recording location), so every unit contributes before any repeats.
COCHL_URL = "https://zenodo.org/records/7080122/files/CochlScene.zip"   # + .z01 .. .z05 (6 parts)
COCHL_CLASSES = ("Cafe", "Restaurant", "CrowdedIndoor", "SubwayStation", "Street")
COCHL_HOURS = 3.0
TAU_URL = "https://zenodo.org/records/3819968/files/TAU-urban-acoustic-scenes-2020-mobile-development.audio.{k}.zip"
TAU_SCENES = ("airport", "shopping_mall", "metro_station", "street_pedestrian", "public_square")
TAU_HOURS = 2.0
CLIP_S = 10.0


def _round_robin(items: list[tuple[str, str]], n: int) -> list[str]:
    """items (unit, name) -> n names: rank within unit by crc32(name), then units ordered by crc32(unit)."""
    by = {}
    for u, nm in items:
        by.setdefault(u, []).append(nm)
    rows = [(rank, _crc(u), u, nm) for u, nms in by.items() for rank, nm in enumerate(sorted(nms, key=_crc))]
    return [r[3] for r in sorted(rows)[:n]]


def _cochl_parse(member: str) -> dict:
    p = PurePosixPath(member)  # CochlScene/<Train|Val|Test>/<Class>/<Class>_<user>_<submission>_<seg>.wav
    cls, user, sub, seg = p.stem.rsplit("_", 3)
    assert cls == p.parts[2] and user.startswith("user"), member
    return {"official_split": p.parts[1], "cls": cls, "user": user, "submission": sub, "seg": seg}


def cochl_select(inv: dict) -> None:
    """data_ext/dl_cochl/members.csv (remote_zip.py list-split) -> data_ext/dl_cochl/selected.txt."""
    import pandas as pd
    d = EXT / "dl_cochl"
    mem = pd.read_csv(d / "members.csv")
    mem = mem[mem.name.str.endswith(".wav")]
    n = int(round(COCHL_HOURS * 3600 / CLIP_S))
    names = []
    for c in COCHL_CLASSES:
        items = [(_cochl_parse(m)["user"], m) for m in mem.name if PurePosixPath(m).parts[2] == c]
        names += _round_robin(items, n)
    (d / "selected.txt").write_text("".join(f"{x}\n" for x in names), encoding="utf-8")
    print(f"cochl selected {len(names)} clips ({len(COCHL_CLASSES)} classes x {n}), "
          f"{mem.set_index('name').loc[names, 'compress_size'].sum() / 1e9:.2f} GB to fetch")


def cochl(inv: dict) -> None:
    """data_ext/dl_cochl/CochlScene/... (fetched by remote_zip.py fetch-split) -> data_ext/cochl/<Class>/<name>.wav
    (44.1 -> 16 kHz resample_poly 160/441, 16-bit) + data_ext/cochl/meta.csv."""
    import pandas as pd
    d, out = EXT / "dl_cochl", EXT / "cochl"
    rows = []
    for m in (d / "selected.txt").read_text(encoding="utf-8").split():
        p = safe_name(m)
        x, sr = sf.read(str(d / p), dtype="float64", always_2d=True)
        assert sr == 44100 and x.shape[1] == 1, (m, sr, x.shape)
        meta = _cochl_parse(m)
        rel = f"cochl/{meta['cls']}/{p.name}"
        write16(EXT / rel, resample_poly(x[:, 0], 160, 441))
        rows.append({"rel": rel, **meta})
    pd.DataFrame(rows).sort_values("rel").to_csv(out / "meta.csv", index=False)
    files = [EXT / r["rel"] for r in rows]
    inv["cochl"] = {"archives": {"CochlScene.{z01..z05,zip}": {"url": COCHL_URL, "parts": 6, "bytes": 53860075228,
                                                               "note": "members read by HTTP range (remote_zip.py "
                                                                       "fetch-split), CRC-32 checked"}},
                    "files": len(files), "hours": hours(files), "classes": list(COCHL_CLASSES),
                    "hours_per_class": COCHL_HOURS, "resample": "44100 -> 16000 resample_poly(160, 441)"}


def _tau_meta():
    import pandas as pd
    with zipfile.ZipFile(EXT / "dl_tau" / "meta.zip") as zf:
        m = [x for x in zf.namelist() if safe_name(x).name == "meta.csv" and "evaluation_setup" not in x]
        assert len(m) == 1, m
        return pd.read_csv(io.BytesIO(zf.read(m[0])), sep="\t")


def tau_select(inv: dict) -> None:
    """TAU 2020 Mobile dev, device A only: data_ext/dl_tau/{meta.zip, members_<k>.csv} -> selected_<k>.txt per part."""
    import pandas as pd
    d = EXT / "dl_tau"
    meta = _tau_meta()
    meta = meta[(meta.source_label == "a") & meta.scene_label.isin(TAU_SCENES)]
    n = int(round(TAU_HOURS * 3600 / CLIP_S))
    names = []
    for s in TAU_SCENES:
        sub = meta[meta.scene_label == s]
        names += _round_robin([(f"{s}-{i}", f) for f, i in zip(sub.filename, sub.identifier)], n)
    part = {}
    for k in range(1, 17):
        for nm in pd.read_csv(d / f"members_{k}.csv").name:
            part[str(PurePosixPath(nm).relative_to(PurePosixPath(nm).parts[0]))] = (k, nm)  # audio/<file> -> member
    per = {}
    for f in names:
        k, nm = part[f]
        per.setdefault(k, []).append(nm)
    for k in range(1, 17):
        (d / f"selected_{k}.txt").write_text("".join(f"{x}\n" for x in per.get(k, [])), encoding="utf-8")
    print(f"tau selected {len(names)} segments ({len(TAU_SCENES)} scenes x {n}) from {len(per)} parts, "
          f"{len(set(meta[meta.filename.isin(names)].identifier))} locations")


def tau(inv: dict) -> None:
    """data_ext/dl_tau/TAU-.../audio/*.wav (fetched by remote_zip.py fetch, 24-bit 44.1 kHz mono)
    -> data_ext/tau/<scene>/<name>.wav (16 kHz, 16-bit) + data_ext/tau/meta.csv."""
    import pandas as pd
    d, out = EXT / "dl_tau", EXT / "tau"
    meta = _tau_meta().set_index("filename")
    rows = []
    for k in range(1, 17):
        for m in (d / f"selected_{k}.txt").read_text(encoding="utf-8").split():
            p = safe_name(m)
            x, sr = sf.read(str(d / p), dtype="float64", always_2d=True)
            assert sr == 44100 and x.shape[1] == 1, (m, sr, x.shape)
            r = meta.loc[f"audio/{p.name}"]
            assert r.source_label == "a", m
            rel = f"tau/{r.scene_label}/{p.name}"
            write16(EXT / rel, resample_poly(x[:, 0], 160, 441))
            rows.append({"rel": rel, "scene": r.scene_label, "location": f"{r.scene_label}-{r.identifier}",
                         "city": r.identifier.split("-")[0], "part": k})
    pd.DataFrame(rows).sort_values("rel").to_csv(out / "meta.csv", index=False)
    files = [EXT / r["rel"] for r in rows]
    inv["tau"] = {"archives": {"TAU-urban-acoustic-scenes-2020-mobile-development.audio.{1..16}.zip":
                               {"url": TAU_URL, "record": "zenodo 3819968 (v2)",
                                "note": "members read by HTTP range (remote_zip.py fetch), CRC-32 checked"}},
                  "files": len(files), "hours": hours(files), "scenes": list(TAU_SCENES), "device": "a",
                  "hours_per_scene": TAU_HOURS, "resample": "44100 -> 16000 resample_poly(160, 441)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", nargs="+", default=["demand", "esc50", "musan"],
                    choices=["demand", "esc50", "musan", "wham_select", "wham", "us8k", "fsd50k", "cochl_select",
                             "cochl", "tau_select", "tau"])
    args = ap.parse_args(argv)
    inv_path = EXT / "inventory.json"
    inv = json.loads(inv_path.read_text()) if inv_path.is_file() else {}
    for c in args.corpus:
        {"demand": demand, "esc50": esc50, "musan": musan, "wham_select": wham_select, "wham": wham, "us8k": us8k,
         "fsd50k": fsd50k, "cochl_select": cochl_select, "cochl": cochl, "tau_select": tau_select,
         "tau": tau}[c](inv)
        if c.endswith("_select"):
            continue
        inv_path.write_text(json.dumps(inv, indent=2))
        print(c, {k: v for k, v in inv[c].items() if k != "archives"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
