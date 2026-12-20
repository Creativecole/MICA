"""Isolated black-box launch. Run only through tools.diff_oracle."""
import json
import os
from pathlib import Path


def launch():
    import numpy as np
    from thin.emu.codeobject import CodeObject

    job = json.loads(Path("job.json").read_text())
    kernel = CodeObject.read(Path("image.co").read_bytes()).kernel(job["symbol"])
    arrays = {name: np.load(name, allow_pickle=False) for name in job["buffers"]}
    values = iter(job["args"])
    args = []
    for spec in kernel.args:
        name = spec["name"] or ""
        if spec["kind"] == "by_value" and (name == "pad" or name.endswith("_pad")):
            args.append(bytes(spec["size"]))
        else:
            value = next(values)
            args.append(arrays[value] if isinstance(value, str) else value)
    if list(values):
        raise ValueError("unused kernel arguments")
    run = kernel.launch(grid=tuple(job["grid"]), block=kernel.resources["max_flat_workgroup_size"],
                        args=args, checks={"hazards": "dynamic"})
    for name, array in arrays.items():
        np.save(name, array, allow_pickle=False)
    return dict(status="TAINTED" if run.tainted else "OK",
                hazards=[f.message for f in run.findings if f.kind == "hazard"],
                findings=[f.kind for f in run.findings], checked=run.reports.get("hazards_checked"))


if __name__ == "__main__":
    if os.environ.get("MICA_THIN_ORACLE") != "1":
        raise SystemExit("Oracle disabled")
    try:
        result = launch()
    except Exception as error:
        result = dict(status="ERROR", exception=type(error).__name__, message=str(error)[:500])
    Path("result.json").write_text(json.dumps(result))
