"""Where this project's files live, resolved once for every driver.

Inside jax-gcm each driver repeated a three-line block that walked up from
``__file__`` to the repository root and chdir'd there, so relative paths like
``jcm/data/bias_correction/...`` and ``eval_out/`` resolved no matter where the
script was launched from. Out of that repo there is no jax-gcm root to find:
``jcm`` is an installed dependency, and the files these scripts read and write
live under this project folder instead.

Neither this module nor the ``bias_correction`` package is installed, so every
driver in ``tools/`` and ``experiments/`` -- both exactly one level down --
bootstraps with the same two lines:

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _paths import PROJECT_ROOT, TERMS_DIR

Set ``BC_ROOT`` to run the drivers against a different checkout of this project
than the one the script itself came from.
"""

import os
import sys

# This file sits at the project root, so its own directory is that root.
_DEFAULT_ROOT = os.path.dirname(os.path.abspath(__file__))


def resolve_root() -> str:
    """Return the absolute path of the nn-bias-correction project root.

    ``BC_ROOT`` overrides the directory this file sits in. It is expanded and
    made absolute, so ``BC_ROOT=~/other-checkout`` and a relative path both
    work. An override naming something that is not a directory fails here
    rather than later: every path in this project is built from the value, so
    a typo would otherwise surface as a confusing missing-file error several
    steps into a run.
    """
    override = os.environ.get("BC_ROOT")
    if not override:
        return _DEFAULT_ROOT
    root = os.path.abspath(os.path.expanduser(override))
    if not os.path.isdir(root):
        raise SystemExit(
            f"BC_ROOT={override!r} does not resolve to a directory ({root})")
    return root


PROJECT_ROOT = resolve_root()

# Trained terms: what was `jcm/data/bias_correction/` inside the model repo.
TERMS_DIR = os.path.join(PROJECT_ROOT, "terms")

# `import bias_correction` has to resolve when a driver is run as a script from
# any cwd, and the package is not installed.
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Deliberate side effect of importing this module, and the reason it is imported
# for its side effect alone in most drivers: it preserves the behaviour the
# drivers had inside jax-gcm, where every one of them chdir'd to the repo root.
# A relative path given on the command line (`--out terms/foo.npz`) and the
# relative paths in experiments/campaigns/*.sh both still mean what they used to.
os.chdir(PROJECT_ROOT)
