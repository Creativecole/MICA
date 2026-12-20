"""CPU regression for the pinned gfx942 MHC Seam v4s kernel."""

from pathlib import Path
import argparse
import hashlib
import os
from tempfile import TemporaryDirectory
from mica import reencode_text, roundtrip_co
import json

import numpy as np

from mica.emu import bf16_bits, emulate_co
from tools.run_aiter_kernels import _load_image, _verify_image, _array_hashes

FILE = "hsa/gfx942/mhc_seam/mhc_seam_v4s.co"
SYMBOL = "_ZN5aiter12mhc_seam_v4sE"


def run(image, seed, tokens=2, *, drain=False):
    digest, listing = _verify_image(FILE, image)
    if drain:
        # Only edit decoded wait instructions in this SHA-pinned listing.
        text = reencode_text(
            listing.assembly.replace("s_waitcnt 0xcf7f //", "s_waitcnt vmcnt(0) //")
        )
        if len(text) != len(listing.text) or text == listing.text:
            raise ValueError("unexpected wait layout")
        image = image[: listing.offset] + text + image[listing.offset + len(text) :]
        roundtrip_co(image)
    rng = np.random.default_rng(seed)

    def data(*shape):
        return rng.integers(-8, 9, shape).astype(np.float32) / 8

    r, x = data(tokens, 4, 5120), data(tokens, 5120)
    c, p, q = data(tokens, 4, 4), data(tokens, 4), data(tokens, 4)
    f = data(24, 4, 5120)
    mixed = c.transpose(0, 2, 1) @ r + p[:, :, None] * x[:, None, :]
    # The residual store truncates to BF16 before the projection.
    packed = (mixed.view(np.uint32) >> 16).astype(np.uint16)
    trunc = (packed.astype(np.uint32) << 16).view(np.float32)
    layer = bf16_bits(np.einsum("tc,tcd->td", q, trunc))
    blocks = trunc.reshape(tokens, 4, 40, 128)
    stats = np.zeros((40, tokens, 32), np.float32)
    stats[:, :, :24] = np.einsum("tcbk,ocbk->bto", blocks, f.reshape(24, 4, 40, 128))
    stats[:, :, 24] = (blocks * blocks).sum(axis=(1, 3)).T
    refs = (packed, layer, stats)
    outputs = [np.full(v.size + 64, 1234, dtype=v.dtype) for v in refs]
    inputs = (bf16_bits(r), bf16_bits(x), c, p, q, f)
    before = _array_hashes(inputs)
    args = (*inputs[:2], *outputs[:2], *inputs[2:], outputs[2], tokens, 1)
    grid = (40, tokens, 1)
    oracle = None
    if os.getenv("MICA_THIN_ORACLE") == "1":
        from tools.diff_oracle import external

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            oracle, names, hashes = external(root, image, SYMBOL, grid, args)
            if oracle["status"] == "OK":
                expected = dict(zip((2, 3, 8), refs))
                oracle["exact"] = all(
                    np.load(root / name, allow_pickle=False).tobytes()
                    == expected[i].tobytes() + args[i][-64:].tobytes()
                    if i in expected
                    else hashlib.sha256(
                        np.load(root / name, allow_pickle=False)
                    ).hexdigest()
                    == hashes[name]
                    for i, name in enumerate(names)
                    if isinstance(name, str)
                )
    try:
        report = emulate_co(image, symbol=SYMBOL, grid=grid, args=args)
    except ValueError as exc:
        return dict(file=FILE, drain=drain, passed=False, error=str(exc), thin=oracle,
                    seed=seed, tokens=tokens, original_sha256=digest,
                    co_sha256=hashlib.sha256(image).hexdigest())

    errors = [
        int(np.count_nonzero(a[:-64].view(np.uint16) != b.ravel().view(np.uint16)))
        for a, b in zip(outputs, refs)
    ]
    guard = all(np.all(a[-64:] == 1234) for a in outputs)
    return dict(
        file=FILE,
        target="gfx942",
        original_sha256=digest,
        co_sha256=hashlib.sha256(image).hexdigest(),
        drain=drain,
        thin=oracle,
        instructions=listing.instructions,
        seed=seed,
        tokens=tokens,
        mismatched_halfwords=errors,
        guard_ok=guard,
        passed=(oracle is None or oracle.get("exact", False))
        and not any(errors)
        and guard
        and before == _array_hashes(inputs),
        report=report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("target/aiter"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--drain", action="store_true")
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    result = run(
        _load_image(FILE, cache_dir=args.cache, download=False),
        args.seed,
        drain=args.drain,
    )
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(json.dumps(result, indent=2))
    print(result.get("error", result.get("mismatched_halfwords")), result["thin"])
    raise SystemExit(int(not result["passed"]))
