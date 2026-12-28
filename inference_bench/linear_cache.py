"""Content-addressed timing records for the optional PyTorch tuner."""

from contextlib import suppress
from functools import cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import NamedTemporaryFile
import warnings

import torch

from mica import _native


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@cache
def _build_id():
    # The loaded extension and local DSL edits can change independently of Git HEAD.
    root = Path(__file__).resolve().parents[1]
    h = sha256(Path(_native.__file__).read_bytes())
    for name in ("kernels", "python/mica", "inference_bench"):
        for path in sorted((root / name).rglob("*.py")):
            h.update(path.relative_to(root).as_posix().encode())
            h.update(sha256(path.read_bytes()).digest())
    return h.hexdigest()


@cache
def _cpu_model():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        if sys.platform == "linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor()


def _device_id(device):
    if device.type == "cpu":
        return [_cpu_model(), os.cpu_count(), torch.get_num_threads()]
    props = torch.cuda.get_device_properties(device)
    return [props.gcnArchName, props.name, props.multi_processor_count, props.total_memory,
            str(getattr(props, "uuid", device.index)), torch.version.hip]


def timing_path(directory, candidate, x, w, repeats, budget):
    def layout(t):
        return [list(t.shape), list(t.stride()), str(t.dtype), t.is_neg(), t.data_ptr() % 64]

    identity = [
        1, _build_id(), sys.version_info[:3], torch.__version__, platform.system(),
        platform.release(), platform.machine(), x.device.type, _device_id(x.device),
        layout(x), layout(w), candidate["target"], candidate["optimized"],
        candidate.get("calibration"), candidate["shapes"], repeats, budget,
    ]
    return Path(directory) / (_digest(identity) + ".json")


def read_times(path):
    try:
        with path.open("rb") as stream:
            data = stream.read(1025)
        if len(data) > 1024:
            return None
        record = json.loads(data)
        pair = record["default_us"], record["candidate_us"]
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in pair):
            return None
        if record["checksum"] == _digest([path.stem, pair]):
            return pair
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        pass
    return None


def write_times(path, base, trial):
    # Publish only complete records when processes tune the same shape concurrently.
    record = dict(default_us=base, candidate_us=trial, checksum=_digest([path.stem, (base, trial)]))
    temp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            json.dump(record, stream)
        temp.replace(path)
    except OSError:
        warnings.warn("could not persist linear tuning timings", RuntimeWarning, stacklevel=2)
    finally:
        if temp is not None:
            with suppress(OSError):
                temp.unlink(missing_ok=True)
