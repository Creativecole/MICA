"""Check external code objects for decoding, exact .text roundtrip, and instruction coverage."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from mica import audit_code_object, instruction_coverage, roundtrip_co


def infer_target(name: str) -> str | None:
    parts = Path(name).parts
    for target in ("gfx942", "gfx950"):
        if target in parts:
            return target
    return None


def infer_family(name: str) -> str:
    parts = Path(name).parts
    for i, part in enumerate(parts):
        if part in ("gfx942", "gfx950") and i + 1 < len(parts) - 1:
            return parts[i + 1]
    return "local"


def probe_bytes(
    name: str,
    image: bytes,
    *,
    target_hint: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[dict, dict[str, tuple[int, int]]]:
    hint = target_hint or infer_target(name)
    result: dict = dict(
        file=name,
        target=hint,
        kernels=[],
        audit_ok=False,
        roundtrip_ok=False,
        instructions_decoded=0,
        instructions_exact=0,
        coverage_pct=0.0,
        missing_mnemonics=[],
        passed=False,
        execution="NOT_RUN",
    )
    cov: dict[str, tuple[int, int]] = {}
    errors: list[str] = []
    try:
        digest = hashlib.sha256(image).hexdigest()
        result["sha256"] = digest
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {digest}")

        reports = audit_code_object(image, target_hint=hint)
        if not reports:
            raise ValueError("no kernel descriptors")
        for report in reports:
            if result["target"] is None:
                result["target"] = report["target"].lower()
            result["kernels"].append(
                {key: report[key] for key in ("kernel", "target", "decoded_ok", "decode_note")}
            )
        result["audit_ok"] = all(kernel["decoded_ok"] for kernel in result["kernels"])

        try:
            cov = instruction_coverage(image, target=hint)
            decoded = sum(v[0] for v in cov.values())
            exact = sum(v[1] for v in cov.values())
            result["instructions_decoded"] = decoded
            result["instructions_exact"] = exact
            result["coverage_pct"] = round(100.0 * exact / decoded, 2) if decoded else 0.0
            result["missing_mnemonics"] = sorted(m for m, (d, e) in cov.items() if e < d)
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"coverage: {error}")

        try:
            rt = roundtrip_co(image, target=hint)
            result["roundtrip_ok"] = True
            result["instructions"] = rt.instructions
            if result["target"] is None:
                result["target"] = rt.target
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"roundtrip: {error}")

        result["passed"] = result["audit_ok"] and result["roundtrip_ok"]
    except (OSError, ValueError, RuntimeError) as error:
        errors.append(str(error))

    if errors:
        result["error"] = "; ".join(errors)
    return result, cov


def probe(path: Path) -> dict:
    try:
        image = path.read_bytes()
    except OSError as error:
        return dict(
            file=path.name,
            target=infer_target(str(path)),
            kernels=[],
            audit_ok=False,
            roundtrip_ok=False,
            instructions_decoded=0,
            instructions_exact=0,
            coverage_pct=0.0,
            missing_mnemonics=[],
            passed=False,
            execution="NOT_RUN",
            error=str(error),
        )
    result, _ = probe_bytes(path.name, image, target_hint=infer_target(str(path)))
    return result


def summarize(
    results: list[dict],
    coverages: list[dict[str, tuple[int, int]]],
    *,
    top: int = 25,
) -> dict:
    mnem_dec: Counter[str] = Counter()
    mnem_enc: Counter[str] = Counter()
    mnem_miss_files: dict[str, set[str]] = defaultdict(set)
    by_target: dict[str, dict] = {}
    by_family: dict[str, dict] = {}

    def bucket(table: dict[str, dict], key: str) -> dict:
        if key not in table:
            table[key] = dict(
                files=0,
                audit_decoded_ok=0,
                roundtrip_ok=0,
                passed_files=0,
                instructions_decoded=0,
                instructions_exact=0,
            )
        return table[key]

    for res, cov in zip(results, coverages, strict=True):
        tkey = res.get("target") or "unknown"
        fkey = infer_family(res["file"])
        for entry in (bucket(by_target, tkey), bucket(by_family, fkey)):
            entry["files"] += 1
            entry["audit_decoded_ok"] += int(res["audit_ok"])
            entry["roundtrip_ok"] += int(res["roundtrip_ok"])
            entry["passed_files"] += int(res["passed"])
            entry["instructions_decoded"] += res["instructions_decoded"]
            entry["instructions_exact"] += res["instructions_exact"]
        for m, (d, e) in cov.items():
            mnem_dec[m] += d
            mnem_enc[m] += e
            if e < d:
                mnem_miss_files[m].add(res["file"])

    for table in (by_target, by_family):
        for entry in table.values():
            dec = entry["instructions_decoded"]
            entry["coverage_pct"] = round(100.0 * entry["instructions_exact"] / dec, 2) if dec else 0.0

    tot_dec = sum(mnem_dec.values())
    tot_enc = sum(mnem_enc.values())
    missed = [
        dict(
            mnemonic=m,
            missed=mnem_dec[m] - mnem_enc[m],
            exact=mnem_enc[m],
            decoded=mnem_dec[m],
            files=len(mnem_miss_files[m]),
        )
        for m in mnem_dec
        if mnem_enc[m] < mnem_dec[m]
    ]
    missed.sort(key=lambda row: (-row["missed"], row["mnemonic"]))

    return dict(
        files_total=len(results),
        audit_decoded_ok=sum(int(r["audit_ok"]) for r in results),
        roundtrip_ok=sum(int(r["roundtrip_ok"]) for r in results),
        passed_files=sum(int(r["passed"]) for r in results),
        instructions_decoded=tot_dec,
        instructions_exact=tot_enc,
        coverage_pct=round(100.0 * tot_enc / tot_dec, 2) if tot_dec else 0.0,
        unique_mnemonics=len(mnem_dec),
        fully_covered_mnemonics=sum(1 for m in mnem_dec if mnem_enc[m] == mnem_dec[m]),
        partially_covered_mnemonics=sum(1 for m in mnem_dec if 0 < mnem_enc[m] < mnem_dec[m]),
        uncovered_mnemonics=sum(1 for m in mnem_dec if mnem_enc[m] == 0),
        by_target=dict(sorted(by_target.items())),
        by_family=dict(sorted(by_family.items())),
        top_missing=missed[: max(top, 0)],
    )


def fetch_sample(
    rel: str,
    expected_sha: str,
    *,
    base_url: str,
    download: bool,
    cache_dir: Path | None,
    root: Path | None,
) -> bytes:
    if root is not None:
        path = root / rel
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha:
            raise ValueError(f"SHA-256 mismatch for local {path}")
        return data
    if cache_dir is not None:
        cached = cache_dir / rel
        if cached.is_file():
            data = cached.read_bytes()
            if hashlib.sha256(data).hexdigest() == expected_sha:
                return data
    if not download:
        raise FileNotFoundError(f"missing cached sample {rel}; pass --download or --root")
    with urlopen(base_url + rel, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"SHA-256 mismatch for downloaded {rel}")
    if cache_dir is not None:
        cached = cache_dir / rel
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
    return data


def _filter_manifest(
    files: dict[str, str],
    *,
    target: str | None,
    family: str | None,
) -> list[tuple[str, str]]:
    selected = []
    for rel, sha in files.items():
        if target and infer_target(rel) != target:
            continue
        if family and infer_family(rel) != family:
            continue
        selected.append((rel, sha))
    return selected


def run_manifest(
    manifest_path: Path,
    *,
    download: bool = False,
    cache_dir: Path | None = None,
    root: Path | None = None,
    target: str | None = None,
    family: str | None = None,
    jobs: int = 8,
    top: int = 25,
) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    revision = manifest["revision"]
    base_url = f"https://raw.githubusercontent.com/ROCm/aiter/{revision}/"
    entries = _filter_manifest(manifest["files"], target=target, family=family)
    if not entries:
        raise ValueError("no manifest entries match filters")

    def work(item: tuple[str, str]) -> tuple[dict, dict[str, tuple[int, int]]]:
        rel, sha = item
        try:
            image = fetch_sample(
                rel,
                sha,
                base_url=base_url,
                download=download,
                cache_dir=cache_dir,
                root=root,
            )
        except (OSError, ValueError, RuntimeError) as error:
            return (
                dict(
                    file=rel,
                    target=infer_target(rel),
                    kernels=[],
                    audit_ok=False,
                    roundtrip_ok=False,
                    instructions_decoded=0,
                    instructions_exact=0,
                    coverage_pct=0.0,
                    missing_mnemonics=[],
                    passed=False,
                    execution="NOT_RUN",
                    error=str(error),
                ),
                {},
            )
        return probe_bytes(rel, image, target_hint=infer_target(rel), expected_sha256=sha)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        pairs = list(ex.map(work, entries))

    results = [r for r, _ in pairs]
    coverages = [c for _, c in pairs]
    passed = all(r["passed"] for r in results)
    return dict(
        revision=revision,
        passed=passed,
        summary=summarize(results, coverages, top=top),
        results=results,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--target", choices=("gfx942", "gfx950"))
    parser.add_argument("--family")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)

    if args.manifest is not None:
        report = run_manifest(
            args.manifest,
            download=args.download,
            cache_dir=args.cache_dir,
            root=args.root,
            target=args.target,
            family=args.family,
            jobs=args.jobs,
            top=args.top,
        )
    elif args.files:
        results = []
        coverages = []
        for path in args.files:
            try:
                image = path.read_bytes()
            except OSError as error:
                res, cov = (
                    dict(
                        file=path.name,
                        target=infer_target(str(path)),
                        kernels=[],
                        audit_ok=False,
                        roundtrip_ok=False,
                        instructions_decoded=0,
                        instructions_exact=0,
                        coverage_pct=0.0,
                        missing_mnemonics=[],
                        passed=False,
                        execution="NOT_RUN",
                        error=str(error),
                    ),
                    {},
                )
            else:
                res, cov = probe_bytes(path.name, image, target_hint=infer_target(str(path)))
            results.append(res)
            coverages.append(cov)
        report = dict(
            passed=all(r["passed"] for r in results),
            summary=summarize(results, coverages, top=args.top),
            results=results,
        )
    else:
        parser.error("provide code object files or --manifest")

    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
