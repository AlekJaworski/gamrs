"""Check that a change to gamrs moves nothing it should not.

    maturin build --release --features python --out old   # before the change
    maturin build --release --features python --out new   # after it
    python scripts/compare_builds.py old/gamrs-*.whl new/gamrs-*.whl

Each build fits the same few hundred models in its own process. Every number a
fitted model exposes must be bit-identical, every solver counter equal, every
refusal worded the same, and no fit may take over 0.5% more CPU instructions.
Models saved by the old build must load in the new one and predict the same.
Exit status 1 if anything differs.

``--may-change 'tp*'`` expects the workloads that match to differ, and
``--may-change '*poisson*:reml_value*'`` only those outputs of them; they are
listed but do not fail. ``--time`` also times two large fits, alternating the
builds.

Run both builds on one machine: OpenBLAS picks its kernels by CPU, so bits
differ between machines. Instructions need Linux with perf_event_paranoid <= 2
and are skipped elsewhere; wall-clock moves by a quarter between runs of one
build on a busy machine, so it is printed and never judged.
"""

from __future__ import annotations

import argparse
import ctypes
import fnmatch
import gc
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
MAX_EXTRA_INSTRUCTIONS = 0.005
PROCESSES_PER_BUILD = 4


class InstructionCounter:
    """User-space instructions retired by this thread, through
    perf_event_open(2)."""

    ENABLE, DISABLE, RESET = 0x2400, 0x2401, 0x2403

    def __init__(self) -> None:
        self.fd = -1
        if not sys.platform.startswith("linux") or os.uname().machine != "x86_64":
            return
        attr = bytearray(128)
        struct.pack_into("IIQ", attr, 0, 0, 128, 1)
        disabled, exclude_kernel, exclude_hv = 1 << 0, 1 << 5, 1 << 6
        struct.pack_into("Q", attr, 40, disabled | exclude_kernel | exclude_hv)
        buffer = (ctypes.c_char * 128).from_buffer(attr)
        self.fd = ctypes.CDLL(None, use_errno=True).syscall(298, buffer, 0, -1, -1, 0)

    def count(self, run) -> int | None:
        if self.fd < 0:
            return None
        import fcntl

        fcntl.ioctl(self.fd, self.RESET, 0)
        fcntl.ioctl(self.fd, self.ENABLE, 0)
        try:
            run()
        finally:
            fcntl.ioctl(self.fd, self.DISABLE, 0)
        return struct.unpack("Q", os.read(self.fd, 8))[0]


def responses(mean: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    n = mean.size
    mu = np.exp(mean)
    counts = rng.poisson(mu)
    return {
        "gaussian": mean + rng.normal(0, 0.4, n),
        "binomial": (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * mean))).astype(float),
        "quasibinomial": (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * mean))).astype(float),
        "poisson": rng.poisson(mu).astype(float),
        "quasipoisson": rng.poisson(1.5 * mu).astype(float),
        "gamma": rng.gamma(3, mu / 3),
        "Gamma": rng.gamma(3, mu / 3),
        "inverse_gaussian": rng.wald(mu, 4.0),
        "nb": rng.negative_binomial(2, 2 / (2 + mu)).astype(float),
        "tw": np.array([rng.gamma(1.0, 1.0, c).sum() for c in counts]),
        "scat": mean + 0.3 * rng.standard_t(4, n),
        "ocat": 1.0 + np.digitize(mean + rng.logistic(size=n), [-0.5, 0.7, 1.8]),
        "quantile": mean + 0.3 * rng.standard_t(4, n),
    }


def workloads() -> dict[str, tuple]:
    """name -> (fit, X to predict at)."""
    import gamrs
    from gamrs import (
        CrStableTerm, CrTerm, Gam, ParametricTerm, ReTerm, ScTerm, TeMultiTerm,
        TeScTerm, TeTerm, TiTerm, TpsTerm,
    )

    rng = np.random.default_rng(20261217)
    n = 900
    x = rng.uniform(0, 1, (n, 5))
    x[:, 3] = np.floor(x[:, 3] * 12)
    x[:, 4] = (x[:, 4] > 0.5).astype(float)
    mean = np.sin(6 * x[:, 0]) + x[:, 1] ** 2 + 0.3 * x[:, 4]
    ys = responses(mean, rng)
    w = rng.uniform(0.5, 2.0, n)
    new = rng.uniform(-0.1, 1.1, (60, 5))
    new[:, 3] = np.floor(rng.uniform(0, 12, 60))
    new[:, 4] = (new[:, 4] > 0.5).astype(float)

    two = [CrTerm(0, k=10), CrTerm(1, k=10)]
    terms = {
        "cr": [CrTerm(0, k=10)],
        "cr-k30": [CrTerm(0, k=30)],
        "cr-stable": [CrStableTerm(0, k=10), CrTerm(1, k=10)],
        "cr-pc": [CrTerm(0, k=10, pc=0.5), CrTerm(1, k=10)],
        "cr-by": [CrTerm(0, k=10, by=2), CrTerm(1, k=10)],
        "te": [TeTerm(cols=(0, 1), k=(5, 5))],
        "te-by": [TeTerm(cols=(0, 1), k=(5, 5), by=2), CrTerm(0, k=8)],
        "te3": [TeMultiTerm(cols=(0, 1, 2), k=(4, 4, 4))],
        "ti": two + [TiTerm(cols=(0, 1), k=(5, 5))],
        "re": two + [ReTerm(3)],
        "re-by": two + [ReTerm(3, by=2)],
        "parametric": two + [ParametricTerm(4)],
        "tp": [TpsTerm(cols=(0, 1), k=20)],
        "tp-cr": [TpsTerm(cols=(0, 1), k=20), CrTerm(2, k=8)],
    }
    out: dict[str, tuple] = {}

    def gam(name, y, sample_weight=None, **options):
        extra = {"r": 4} if options["family"] == "ocat" else {}
        out[name] = (lambda: Gam(**options, **extra).fit(x, y, sample_weight=sample_weight), new)

    for family, y in ys.items():
        for method in ("REML", "fREML", "efs"):
            gam(f"{family}/{method}", y, family=family, terms=two, method=method)
            gam(f"{family}/{method}/weighted", y, w, family=family, terms=two, method=method)
        for label, chosen in terms.items():
            if family == "ocat" and label in ("te", "te3", "ti"):
                continue  # 75 s, minutes and 9 s on 900 rows: the search runs away
            gam(f"{label}/{family}", y, family=family, terms=chosen)
        gam(f"select/{family}", y, family=family, terms=two, select=True)
    for shape in ("increasing", "decreasing"):
        gam(f"sc-{shape}/gaussian", ys["gaussian"], family="gaussian",
            terms=[ScTerm(1, shape), CrTerm(0, k=10)])
    gam("te-sc/gaussian", ys["gaussian"], family="gaussian",
        terms=[TeScTerm(cols=(0, 1), shape=(None, "increasing"))])
    gam("tw-fixed-p/REML", ys["tw"], family="tw", terms=two, tweedie_p=1.5)
    gam("auto-k/gaussian", ys["gaussian"], family="gaussian", auto_k=True,
        predictors=["x0", "x1", "x2", "x3", "x4"], k_default=5)

    for tau in (0.1, 0.5, 0.9):
        for label, options in {
            "default": {}, "qgam": {"sigma": "qgam"}, "fast-oos": {"preset": "fast_oos"},
        }.items():
            out[f"fit-quantile/{label}/{tau}"] = (
                lambda tau=tau, options=options: gamrs.fit_quantile(
                    x[:, :2], ys["quantile"], tau, **options), new[:, :2])
    for shape in ("gaussian", "shash"):
        out[f"fit-quantile-lss/{shape}"] = (
            lambda shape=shape: gamrs.fit_quantile_lss(x[:, :2], ys["quantile"], shape=shape),
            new[:, :2])
    out["gaulss"] = (lambda: gamrs.fit_gaulss(x[:, :2], ys["gaussian"]), new[:, :2])
    out["shash"] = (lambda: gamrs.fit_shash(x[:, :2], ys["quantile"]), new[:, :2])
    for family in ("gaussian", "poisson", "gamma"):
        out[f"fit-additive/{family}"] = (
            lambda family=family: gamrs.fit_additive(family, x, ys[family], two, weights=w), new)
        out[f"GAM/{family}"] = (
            lambda family=family: gamrs.GAM(family).fit(x[:, 0], ys[family]), new[:, :1])

    for path in sorted(FIXTURES.glob("*.json")):
        fixture = json.loads(path.read_text())
        inputs = fixture.get("inputs", {}) if isinstance(fixture, dict) else {}
        fit = fixture_fit(path.stem, inputs, Gam, CrTerm, ReTerm)
        if fit is not None:
            out[f"fixture/{path.stem}"] = (fit, np.array(inputs["x_train"], dtype=float)[:60])
    return out


def fixture_fit(stem: str, inputs: dict, Gam, CrTerm, ReTerm):
    """The fit a parity fixture describes, or None where it needs more than
    one basis and k per column to rebuild."""
    bases = inputs.get("bs")
    if not isinstance(bases, list) or not set(bases) <= {"cr", "re"} or not {"family", "y_train"} <= inputs.keys():
        return None
    x = np.array(inputs["x_train"], dtype=float)
    if x.ndim != 2 or x.shape[1] != len(bases):
        return None
    terms = [
        ReTerm(j) if basis == "re" else CrTerm(j, k=int(inputs["k"][j]))
        for j, basis in enumerate(bases)
    ]
    y = np.array(inputs["y_train"], dtype=float)
    w = inputs.get("w_train", inputs.get("weights"))
    w = np.array(w, dtype=float) if isinstance(w, list) else None
    family = "inverse_gaussian" if inputs["family"] == "invgauss" else inputs["family"]
    options = {"family": family, "link": inputs.get("link"), "terms": terms}
    if "r" in inputs:
        options["r"] = inputs["r"]
    if "_efs_" in stem:
        options["method"] = "efs"
    elif inputs.get("method") == "fREML":
        options["method"] = "fREML"
    return lambda: Gam(**options).fit(x, y, sample_weight=w)


def outputs_of(model, new: np.ndarray) -> dict[str, np.ndarray]:
    """Every number `model` exposes, by attribute name, and its predictions."""
    found: dict[str, np.ndarray] = {}

    def keep(key: str, value) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                keep(f"{key}.{k}", v)
        elif isinstance(value, (bool, int, float, np.number, np.ndarray, list, tuple)):
            try:
                found[key] = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                pass

    for holder, prefix in ((model, ""), (getattr(model, "_fitted", None), "native.")):
        for name in dir(holder) if holder is not None else ():
            if name.startswith("_") or name in ("X", "y", "sample_weight"):
                continue
            try:
                keep(prefix + name, getattr(holder, name))
            except Exception:
                continue
    for name, call in {
        "predict": lambda: model.predict(new),
        "predict_ci": lambda: model.predict_ci(new),
        "vcov()": lambda: model.vcov(),
    }.items():
        try:
            value = call()
        except (AttributeError, NotImplementedError, TypeError, ValueError):
            continue
        for i, part in enumerate(value if isinstance(value, tuple) else (value,)):
            keep(f"{name}[{i}]", np.asarray(part, dtype=float))
    return found


def run_fits(out_path: str, shard: int) -> None:
    warnings.simplefilter("ignore")
    counter = InstructionCounter()
    results: dict[str, dict] = {}
    gc.disable()
    for name, (fit, new) in list(workloads().items())[shard::PROCESSES_PER_BUILD]:
        entry: dict = {"outputs": {}, "error": None, "instructions": None, "saved": None}
        try:
            model = fit()
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"
        else:
            entry["instructions"] = counter.count(fit)
            entry["outputs"] = outputs_of(model, new)
            if hasattr(model, "serialize"):
                entry["saved"] = (model.serialize(), new)
        results[name] = entry
        gc.collect()
    with open(out_path, "wb") as fh:
        pickle.dump(results, fh)


def run_reload(saved_path: str, out_path: str) -> None:
    """Predict from the models another build saved."""
    import gamrs

    with open(saved_path, "rb") as fh:
        saved = pickle.load(fh)
    results = {}
    for name, entry in saved.items():
        if entry["saved"] is None:
            continue
        blob, new = entry["saved"]
        owner = gamrs.Gam if "native.beta" in entry["outputs"] else type_of_native()
        try:
            results[name] = outputs_of(owner.deserialize(blob), new)
        except Exception as error:
            results[name] = f"{type(error).__name__}: {error}"
    with open(out_path, "wb") as fh:
        pickle.dump(results, fh)


def type_of_native():
    from gamrs import _gamrs_native

    return _gamrs_native.FittedGam


def run_timing() -> None:
    from gamrs import CrTerm, Gam

    warnings.simplefilter("ignore")
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, (100_000, 4))
    mean = np.sin(6 * x[:, 0]) + x[:, 1] ** 2
    terms = [CrTerm(j, k=20) for j in range(4)]
    times = {}
    for family, y in {
        "gaussian": mean + rng.normal(0, 0.4, mean.size),
        "poisson": rng.poisson(np.exp(mean)).astype(float),
    }.items():
        best = float("inf")
        for _ in range(2):
            start = time.perf_counter()
            Gam(family=family, terms=terms).fit(x, y)
            best = min(best, time.perf_counter() - start)
        times[family] = best
    print(json.dumps(times))


def start(build: Path, *arguments: str) -> subprocess.Popen:
    environment = dict(os.environ, PYTHONPATH=str(build), PYTHONHASHSEED="0")
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        environment.setdefault(variable, "1")
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *arguments],
                            env=environment, stdout=subprocess.PIPE, text=True, cwd=build)


def finish(process: subprocess.Popen) -> str:
    printed, _ = process.communicate()
    if process.returncode:
        raise SystemExit(f"{' '.join(process.args[2:])} failed")
    return printed


def fit_everything(build: Path, label: str, root: Path) -> list[subprocess.Popen]:
    return [start(build, "--fits", str(root / f"{label}{shard}.pkl"), str(shard))
            for shard in range(PROCESSES_PER_BUILD)]


def gather(label: str, root: Path) -> dict:
    merged: dict = {}
    for shard in range(PROCESSES_PER_BUILD):
        merged |= pickle.loads((root / f"{label}{shard}.pkl").read_bytes())
    return merged


def check_import(build: Path) -> None:
    found = finish(start(build, "--where")).strip()
    if not Path(found).is_relative_to(build):
        raise SystemExit(f"{build} does not hold an importable gamrs; got {found}")


def unpack(build: str, into: Path) -> Path:
    path = Path(build).resolve()
    if path.suffix != ".whl":
        return path
    into.mkdir()
    with zipfile.ZipFile(path) as wheel:
        wheel.extractall(into)
    return into


def differences(old: dict, new: dict) -> dict[str, str]:
    """Output name -> how it moved, over what both builds expose."""
    moved = {}
    for key in old.keys() & new.keys():
        a, b = old[key], new[key]
        if a.shape != b.shape:
            moved[key] = f"shape {a.shape} -> {b.shape}"
        elif a.tobytes() != b.tobytes():
            gap = np.nanmax(np.abs(a - b)) if a.size else 0.0
            moved[key] = f"by up to {gap:.3g} (largest value {np.nanmax(np.abs(a)):.3g})"
    for key in old.keys() - new.keys():
        moved[key] = "gone"
    return moved


def compare(old: dict, new: dict, reloaded: dict, may_change: list[str]) -> int:
    """Print every difference; return how many were not expected."""
    def expected(name: str, key: str) -> bool:
        for pattern in may_change:
            workload, _, output = pattern.partition(":")
            if fnmatch.fnmatch(name, workload) and fnmatch.fnmatch(key, output or "*"):
                return True
        return False

    failures = 0

    def report(name: str, key: str, what: str) -> None:
        nonlocal failures
        ok = expected(name, key)
        failures += not ok
        print(f"{'expected' if ok else 'CHANGED '}  {name}  {key}: {what}")

    for name in sorted(old.keys() | new.keys()):
        if name not in old or name not in new:
            report(name, "workload", "only in " + ("the new build" if name in new else "the old build"))
            continue
        a, b = old[name], new[name]
        if a["error"] != b["error"]:
            report(name, "error", f"{a['error']} -> {b['error']}")
            continue
        for key, what in sorted(differences(a["outputs"], b["outputs"]).items()):
            report(name, key, what)
        again = reloaded.get(name, {})
        if isinstance(again, str):
            report(name, "saved model", again)
        elif again:
            predictions = {k: v for k, v in a["outputs"].items() if k.startswith("predict")}
            for key, what in sorted(differences(predictions, again).items()):
                report(name, f"saved model {key}", what)
        if a["instructions"] and b["instructions"]:
            extra = b["instructions"] / a["instructions"] - 1
            if extra > MAX_EXTRA_INSTRUCTIONS:
                report(name, "instructions", f"{extra:+.2%}")

    pairs = [(old[k]["instructions"], new[k]["instructions"]) for k in old.keys() & new.keys()
             if old[k]["instructions"] and new[k]["instructions"]]
    refused = sum(e["error"] is not None for e in new.values())
    numbers = sum(v.size for e in new.values() for v in e["outputs"].values())
    print(f"\n{len(new)} workloads ({refused} refused by the new build), {numbers:,} numbers compared, "
          f"{len(reloaded)} saved models reloaded")
    if pairs:
        ratios = [b / a - 1 for a, b in pairs]
        total = sum(b for _, b in pairs) / sum(a for a, _ in pairs) - 1
        print(f"instructions: {total:+.3%} in total, {min(ratios):+.2%} to {max(ratios):+.2%} per fit")
    else:
        print("instructions: not measured (needs Linux perf counters)")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", help="a gamrs wheel, or a directory holding the package")
    parser.add_argument("new")
    parser.add_argument("--may-change", action="append", default=[], metavar="WORKLOAD[:OUTPUT]")
    parser.add_argument("--time", action="store_true", help="also time two large fits")
    arguments = parser.parse_args()

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        old_build = unpack(arguments.old, root / "old")
        new_build = unpack(arguments.new, root / "new")
        for build in (old_build, new_build):
            check_import(build)
        for process in fit_everything(old_build, "old", root) + fit_everything(new_build, "new", root):
            finish(process)
        old, new = gather("old", root), gather("new", root)
        (root / "saved.pkl").write_bytes(pickle.dumps(old))
        finish(start(new_build, "--reload", str(root / "saved.pkl"), str(root / "reloaded.pkl")))
        reloaded = pickle.loads((root / "reloaded.pkl").read_bytes())
        failures = compare(old, new, reloaded, arguments.may_change)
        if arguments.time:
            rounds = [[json.loads(finish(start(build, "--timing"))) for build in (old_build, new_build)]
                      for _ in range(4)]
            for family in rounds[0][0]:
                a, b = (min(r[side][family] for r in rounds) for side in (0, 1))
                print(f"{family}, n = 100,000: {a:.3f} s -> {b:.3f} s ({b / a - 1:+.1%})")
    print("nothing unexpected moved" if not failures else f"{failures} unexpected differences")
    sys.exit(failures > 0)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["--fits", out_path, shard]:
            run_fits(out_path, int(shard))
        case ["--reload", saved_path, out_path]:
            run_reload(saved_path, out_path)
        case ["--timing"]:
            run_timing()
        case ["--where"]:
            import gamrs

            print(gamrs.__file__)
        case _:
            main()
