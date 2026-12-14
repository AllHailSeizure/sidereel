# Contributing

Python 3.10 or newer. From the repository root:

```bash
pip install -e ".[dev]"
python -m ruff check .
python -m pytest -q
```

The editable install makes the package under `src/sidereel/` importable. The `dev` extra adds pytest and ruff. Tests use Matplotlib's Agg backend and need no display. On Linux, the Qt tests also need `libegl1` and `libopengl0`.

Ruff checks Python errors, undefined names, and ambiguous statements (`ruff.toml`). It does not format the code.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on pull requests, pushes to `master`, and manual dispatch.

Merging to `master` requires these four checks:

- `Lint`
- `Tests (ubuntu-latest, Python 3.10)`
- `Tests (ubuntu-latest, Python 3.14)`
- `Tests (windows-latest, Python 3.14)`

Pull requests must be up to date with `master`. A pull request labelled `automerge` that falls behind is updated by the automerge workflow, which then reruns CI on the new head before it merges. History stays linear. Force-pushes are blocked, and the default branch cannot be deleted. Repository admins can bypass the ruleset.

Adding the `codex-review` label to a pull request asks Codex to review it. The label is removed afterwards, so add it again to ask for a re-review. Pull requests without the label are not reviewed this way.

A `Wheel` job builds the sdist and wheel and smoke-tests `sidereel-cli`. It is separate from the four checks above.

Model notes and tolerances are in [src/sidereel/README.md](src/sidereel/README.md).

## Publishing

Commit the new `project.version` in `pyproject.toml` to `master` and wait for CI to pass. In GitHub, open **Actions → Release Sidereel → Run workflow** and enter the version, for example `0.2.0`. You can also dispatch the workflow from a checkout.

```bash
gh workflow run release.yml --ref master -f version=0.2.0
```

The workflow builds and tests the Windows and Linux x64 executables and the Python distributions. It creates the `v0.2.0` tag and attaches the executables to a draft GitHub release, uploads the wheel and source archive to PyPI, then publishes the GitHub release. A matching `v*` tag pushed directly also runs this workflow. If publishing fails, use **Re-run failed jobs** on the same run to resume.

PyPI uses [Trusted Publishing](https://docs.pypi.org/trusted-publishers/). The publisher for `sidereel` uses owner `AllHailSeizure`, repository `sidereel`, workflow `release.yml`, and environment `pypi`. If the GitHub environment restricts deployment refs, allow `master` for manual runs and `v*` tags for tag pushes.
