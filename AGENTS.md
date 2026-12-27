# AGENTS.md - dpnp

dpnp is a NumPy-compatible array library for SYCL devices. Its main namespace, `dpnp.fft` and `dpnp.linalg` also conform to the Python Array API standard (2025.12, `doc/reference/array_api.rst`). The Python layer (`dpnp/`) is built on `dpnp.tensor` (Array API, `dpnp/tensor/`) and the pybind11 SYCL modules of `dpnp/libtensor/`; `dpctl` provides devices, queues and USM memory.

## Rules for Changes

These come from recurring maintainer review comments. Directory-specific rules are in the nearest `AGENTS.md`.

- Match NumPy, or SciPy for `dpnp.scipy`: shape, dtype, memory layout, edge cases (empty, 0-d, NaN/inf) and error and warning text. Following CuPy instead is an exception. Any deliberate difference is documented in the docstring and covered by a test with a comment.
- Don't break Array API conformance. Where NumPy and the spec differ, raise it in the PR rather than silently picking one (precedent: `ndarray.T` on non-2-D arrays was deprecated to match the spec).
- Code and tests must work on devices without fp64 support (e.g. Iris Xe). Don't hardcode float64/complex128; use `dpnp.default_float_type()` or the dtype helpers in `dpnp/tests/helper.py`.
- Compute follows data: allocate results and temporaries on the inputs' SYCL queue with their coerced USM type, and raise when inputs computed together are on different queues (`get_usm_allocations` raises `ValueError`, `dpnp.tensor` raises `ExecutionPlacementError`). Never move inputs silently.
- Avoid hidden host transfers and queue syncs: `int()`/`bool()` on device arrays, `.wait()`, `asnumpy`, redundant full-size copies.
- Accept both `dpnp.ndarray` and `usm_ndarray`; validate and unwrap with `dpnp.check_supported_arrays_type` and `dpnp.get_usm_ndarray`, not ad-hoc `isinstance` or method calls.
- Every user-visible change, including build, recipe and C-API changes, gets a one-line changelog fragment in `changelog.d/` (format below); don't edit `CHANGELOG.md` for unreleased changes. A change only to tests or CI that doesn't change how dpnp is built, packaged or used, such as a pin in `environments/os_llvm_sycl_build.txt`, gets none.
- A new public function needs an export in `dpnp/__init__.py` (or in its subpackage's `__init__.py`), a numpydoc docstring, an entry in `doc/reference/*.rst`, tests (including `test_sycl_queue.py` and `test_usm_type.py`) and a changelog entry. Don't export names that NumPy/SciPy don't.
- Deprecate before removing: keep the old API for at least one release with a `DeprecationWarning`, and add a `Deprecated` changelog entry and a test for the warning. Removing something NumPy itself has removed can land directly with a `Removed` entry.
- A removal, rename or version bump also updates every other place that names or relies on the old thing: grep the whole repository, workflows and recipes included. A site kept on purpose gets a `TODO`, unless a directory `AGENTS.md` says to keep it. Past `CHANGELOG.md` entries stay.
- Every new branch and error path has a test; a bug fix comes with a test that fails without it. Use `# pragma: no cover` only for branches the Linux coverage job can't reach (CUDA, HIP, Windows-only) or that can't happen by construction.
- A workaround, skip or xfail gets a comment with the full issue URL so it can be reverted later. In `dpnp/tests/third_party/`, a skip for an unsupported feature needs only its reason string.
- Keep comments short and accurate: one line of why. Don't narrate the change, restate the code, or mention "this PR".
- One PR, one change. Search for an existing helper before adding one.
- New files carry the BSD-3 license header from a neighbouring file with the current year; never change the year in existing files. Test files directly in `dpnp/tests/` and under `dpnp/tests/third_party/` have no header.
- Don't edit generated files: `build/`, `doc/reference/generated/`, `doc/reference/*.inc`.

## Verification Before You Push

```bash
pre-commit run --all-files         # the required `Check` job; pylint must be on PATH
python scripts/build_locally.py    # editable install, built in build/
python -m pytest -ra dpnp/tests/test_<area>.py
```

The build needs the packages in `environments/build_with_oneapi.yml`, `environments/oneapi_pkgs.yml` and `environments/dpctl_pkg.yml`. The `no-commit-to-branch` hook fails on `master` and `maintenance/*`, so work on a branch. Full-suite commands and test env vars are in `dpnp/tests/AGENTS.md`; build options in `dpnp/libtensor/AGENTS.md`.

### Changelog format

`CHANGELOG.md` is rendered by towncrier at release from fragments named `changelog.d/<PR number>.<type>.md`, `<type>` one of `added`, `changed`, `deprecated`, `removed`, `fixed`, `security`, or `summary` for a release summary line such as a dropped Python version; number several of one type (`3138.fixed.1.md`, `3138.fixed.2.md`). A fragment holds one entry without the leading `*` and the PR link, which towncrier adds. Past tense, code in backticks, no trailing period, e.g. `3084.added.md`:

```
Added support for the `"nuc"` (nuclear) norm in `dpnp.linalg.cond`
```

Preview with `python scripts/towncrier_build.py build --draft --version dev` (`pip install -r environments/towncrier.txt`); release steps are in `changelog.d/README.md`.

### Where the checks live

| Check | Workflow | Required on master |
| --- | --- | --- |
| pre-commit (`Check`) | `.github/workflows/pre-commit.yml` | yes |
| conda packages and wheels built and tested, Linux and Windows (`Test <Platform> Python <version>`, `Test <Platform> Wheels Python <version>`): a pull request and a merge queue group run the oldest and newest regular Python and the newest free-threaded one, a push to `master` or a tag every version in `conda-recipe/conda_build_config.yaml` (conda) and in the Python classifiers of `pyproject.toml` (wheels); see `ci/README.md` | `intel-ci.yml` | conda packages of the oldest and newest regular Python only: `Test Linux Python 3.11`, `Test Linux Python 3.15`, `Test Windows Python 3.11`, `Test Windows Python 3.15` |
| Array API conformance of `dpnp`, not yet `dpnp.tensor` (`Array API conformity`; array-api-tests, never fails, results posted as a PR comment on non-fork PRs) | `intel-ci.yml` | yes |
| zizmor (`Scan GitHub Actions workflows`) | `zizmor.yml` | yes |
| Internal Jenkins (`jenkins-test-dpnp-3.13-linux-dev`, `...-3.14-...`) | external | no |
| pybind11 examples | `intel-ci.yml` | no |
| oneMath build, open-source LLVM SYCL build | `check-onemath.yaml`, `os-llvm-sycl-build.yml` | no |
| Sphinx docs (`make spelling`, `make html`) | `build-sphinx.yml` | no |
| Coverage (Coveralls) | `generate_coverage.yaml` | no |
| Agent guidance check, dokimi (`repo scan` of the agent instruction files, every `AGENTS.md` today, and of the docs the manifest lists to scan as well: fails on a failed claim (a backticked name that no tracked file has included), on a pull request only on one the pull request brings (a path it leaves under a renamed directory included), and lists the unresolved ones in the job summary) | `agent-guidance.yml`, manifest `.github/dokimi/repo.yaml`, settings `.github/dokimi/scan.toml` | no |
| Changelog fragments render (`towncrier build`), on PRs touching `changelog.d/` | `changelog.yml` | no |

Pull requests merge into `master` through a merge queue, which squashes each one and runs the required checks again on the `merge_group` event, with the pull requests ahead of it in the queue applied; `master` then moves to exactly that commit. The required check names carry Python versions, so a pull request that changes the oldest or newest declared Python needs the ruleset's required checks changed with it, or the queue waits for checks that never report.

GitHub-hosted runners have no GPU, so tests there run on a CPU device: a green run says nothing about GPUs or devices without fp64.

## Reviewing

Report source-confirmed problems with NumPy compatibility, Array API conformance, compute-follows-data, devices without fp64, SYCL event ordering and lifetimes, error handling and test coverage. Don't report what pre-commit enforces (formatting, import order, spelling), and don't report that `@pytest.mark.slow` tests are skipped in CI: that is by design.

## Directory Guides

Read the `AGENTS.md` nearest the files you change. When editing these files, every command, path and name must match the repository; delete what can't be verified rather than soften it.

- [dpnp/AGENTS.md](dpnp/AGENTS.md): Python layer, adding a function, docstrings
- [dpnp/tests/AGENTS.md](dpnp/tests/AGENTS.md): test helpers, fp64, CuPy tests, running the suite
- [dpnp/libtensor/AGENTS.md](dpnp/libtensor/AGENTS.md): libtensor kernels, pybind11 SYCL modules and extensions, C++ rules, build options
- [dpnp/backend/AGENTS.md](dpnp/backend/AGENTS.md): legacy `dpnp_backend_c`
- [dpnp/tensor/AGENTS.md](dpnp/tensor/AGENTS.md): `dpnp.tensor`
- [doc/AGENTS.md](doc/AGENTS.md): Sphinx docs
- [benchmarks/AGENTS.md](benchmarks/AGENTS.md): ASV benchmarks
- [.github/AGENTS.md](.github/AGENTS.md): workflow hardening rules

## Further Reading

- `doc/building_from_source.rst`: build from source, CUDA/HIP targets
- `.github/pull_request_template.md`: the PR checklist
