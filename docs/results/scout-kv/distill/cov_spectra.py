"""Keep the one-dimensional arrays of a `cov_compare.py` output, for committing.

    python docs/results/scout-kv/distill/cov_spectra.py cov.npz cov_spectra.npz

`cov.npz` also holds block-averaged matrices and the top-128 correlation matrices, which take
it over 1 MB. The report reads only the spectra and the variances along real's axes, so we
commit those and keep the full file outside git (its sha256 is in README.md).
"""

import sys
from pathlib import Path

import numpy as np

KEEP = ("lam_real", "lam_fake", "fake_var_on_real_axes", "half_var_on_real_axes")


def main(src: str, dst: str) -> None:
    if Path(dst).exists():
        raise SystemExit(f"{dst} exists")
    full = np.load(src)
    kept = {k: full[k] for k in full.files if k.split("_", 1)[1] in KEEP}
    if len(kept) != len(KEEP) * len({k.split("_", 1)[0] for k in full.files}):
        raise SystemExit(f"{src}: a layer lacks one of {KEEP}")
    np.savez_compressed(dst, **kept)
    print(f"wrote {dst}: {len(kept)} arrays")


if __name__ == "__main__":
    main(*sys.argv[1:3])
