"""Atomic, content-checked remote CPU preparation. A manifest is the final commit."""

import hashlib, io, json, os, shutil, fcntl
import numpy as np
import paris


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    if tmp.is_symlink() or path.is_symlink():
        raise ValueError("unexpected symlink")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def file_ok(path, expected):
    return (
        path.is_file()
        and not path.is_symlink()
        and digest(path.read_bytes()) == expected
    )


def size_plan(info):
    chunk_bytes = info["uncompressed_transfer_bytes"]
    count = sum(p["crops"] for p in info["splits"].values())
    # Account for NPZ headers, digests, metadata, labels, block rounding and temporary writes.
    cubes = info["raw_output_bytes"] + count * 32768 + info["original_points"] * 512
    extra = info["chunks"] * 8192 + 2**30
    return dict(
        ct_bytes=chunk_bytes,
        cube_allowance=cubes,
        extra_allowance=extra,
        required_free=chunk_bytes + cubes + extra,
        training_copy_bytes=cubes,
    )


def stage(out, rows, info, scale, max_gib, resume=False, workers=1, window=0):
    from train_ink import validate

    validate(rows)
    plan_id = digest(
        encode(
            dict(
                version=2,
                source=paris.URL,
                labels=paris.SHA,
                scale=scale,
                rows=rows,
                info=info,
            )
        )
    )
    plan = encode(
        dict(
            id=plan_id,
            source=paris.URL,
            labels=paris.LABEL,
            sha256=paris.SHA,
            scale=scale,
            inventory=info,
        )
    )
    if out.is_symlink():
        raise ValueError("unexpected symlink")
    if out.exists():
        if not resume:
            raise FileExistsError("use --resume with the same plan")
        if (
            not (out / "plan.json").is_file()
            or (out / "plan.json").read_bytes() != plan
        ):
            raise ValueError("different or incomplete plan")
    else:
        out.mkdir()
        atomic(out / "plan.json", plan)
    with (out / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = out / "chunks"
        if cache.is_symlink():
            raise ValueError("bad cache")
        cache.mkdir(exist_ok=True)
        remaining = set()
        records = {}
        todo = []
        for i, row in enumerate(rows):
            path = out / f"cube-{i:06}.npz"
            index = path.with_suffix(".json")
            if index.is_file():
                try:
                    stored = json.loads(index.read_text())
                except (ValueError, UnicodeError):
                    stored = {}
                if (
                    isinstance(stored, dict)
                    and stored.get("plan") == plan_id
                    and stored.get("index") == i
                    and file_ok(path, stored.get("sha256"))
                ):
                    records[i] = stored["sha256"]
                    continue
            todo.append(i)
            remaining.update(paris.chunks(row))

        def local(idx):
            return cache / ("-".join(map(str, idx)))

        available = set()
        for idx in remaining:
            p = local(idx)
            side = p.with_suffix(".sha256")
            if (
                side.is_file()
                and p.is_file()
                and p.stat().st_size == paris.CH**3
                and file_ok(p, side.read_bytes().decode("ascii", "ignore"))
            ):
                available.add(idx)
        if window:
            groups = [todo[i : i + window] for i in range(0, len(todo), window)]
            group_chunks = [
                {idx for i in batch for idx in paris.chunks(rows[i])}
                for batch in groups
            ]
            cached = set(available)
            download_count = 0
            for keys in group_chunks:
                download_count += len(keys - cached)
                cached = keys
            needed = download_count * paris.CH**3
            peak_chunks = max(map(len, group_chunks), default=0) + len(available)
        else:
            groups = [todo]
            group_chunks = [remaining]
            peak_chunks = len(remaining) - len(available)
            needed = peak_chunks * paris.CH**3
        free = shutil.disk_usage(out).free
        required = (
            peak_chunks * (paris.CH**3 + 8192)
            + len(todo) * (paris.SIDE**3 + 32768)
            + info["original_points"] * 512
            + 2**30
        )
        print(
            dict(
                remaining_ct_bytes=needed,
                remaining_cubes=len(todo),
                verified_cubes=len(records),
                free=free,
                required_free=required,
            ),
            flush=True,
        )
        if needed > max_gib * 2**30:
            raise ValueError("remaining CT transfer exceeds cap")
        if free < required:
            raise ValueError("insufficient free space")

        def download(idx):
            path = local(idx)
            buf = paris.fetch(paris.URL + "/".join(map(str, idx)), paris.CH**3)
            if len(buf) != paris.CH**3:
                raise ValueError("incomplete chunk")
            atomic(path, buf)
            atomic(path.with_suffix(".sha256"), digest(buf).encode())

        def get(idx):
            if idx not in available:
                download(idx)
                available.add(idx)
            return np.memmap(local(idx), dtype="u1", mode="r", shape=(paris.CH,) * 3)

        manifest = out / "manifest.jsonl"
        if todo and manifest.exists():
            manifest.replace(out / "manifest.stale")
        from concurrent.futures import ThreadPoolExecutor

        for batch, keys in zip(groups, group_chunks):
            if window:
                # Drop completed-window chunks before starting the next window.
                for idx in available - keys:
                    local(idx).unlink(missing_ok=True)
                    local(idx).with_suffix(".sha256").unlink(missing_ok=True)
                available.intersection_update(keys)
                pending_disk = len(keys - available) * (paris.CH**3 + 8192)
                if shutil.disk_usage(out).free < 2**30 + pending_disk:
                    raise ValueError(
                        "scratch space fell below the next window requirement"
                    )

            if workers > 1 or window:
                pending = sorted(keys - available)
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    list(executor.map(download, pending))
                available.update(pending)
                if window:
                    print("window", len(batch), "new chunks", len(pending), flush=True)
            for i in batch:
                if shutil.disk_usage(out).free < 2**30:
                    raise ValueError("low scratch space")
                arr = paris.extract(rows[i], get)
                b = io.BytesIO()
                np.savez(b, **arr)
                path = out / f"cube-{i:06}.npz"
                atomic(path, b.getvalue())
                records[i] = digest(b.getvalue())
                atomic(
                    path.with_suffix(".json"),
                    encode(dict(plan=plan_id, index=i, sha256=records[i])),
                )
                if len(records) % 50 == 0:
                    print("complete", len(records), len(rows), flush=True)
        if window:
            for idx in available:
                local(idx).unlink(missing_ok=True)
                local(idx).with_suffix(".sha256").unlink(missing_ok=True)
        final = []
        for i, row in enumerate(rows):
            fields = row.copy()
            sites = fields.pop("sites")
            fields.update(
                file=f"cube-{i:06}.npz",
                sha256=records[i],
                positives=sum(sites.values()),
                blanks=len(sites) - sum(sites.values()),
                site_sha256=digest(encode(sites)),
            )
            final.append(fields)
        validate(final)
        atomic(manifest, b"".join(encode(r) + b"\n" for r in final))
        print("manifest_sha256", digest(manifest.read_bytes()), flush=True)
