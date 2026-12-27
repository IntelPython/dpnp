# Changelog fragments

A pull request with a user-visible change adds a fragment here describing it.
Pull requests that change only tests or CI, and not how dpnp is built,
packaged or used, need none.
[towncrier](https://towncrier.readthedocs.io/) collects them into
`CHANGELOG.md` at release time. Do not edit `CHANGELOG.md` for unreleased
changes.

## Adding a fragment

A fragment is named `<PR number>.<type>.md` and holds one changelog entry,
without the leading `*` and without the PR link, which is added from the
file name. Open the pull request first to get its number. The types are:

| Type         | Section    |
|--------------|------------|
| `added`      | Added      |
| `changed`    | Changed    |
| `deprecated` | Deprecated |
| `removed`    | Removed    |
| `fixed`      | Fixed      |
| `security`   | Security   |
| `summary`    | none, a plain line under the version heading |

For several entries of one type, number them: `3138.fixed.1.md`,
`3138.fixed.2.md`. Fragments of different PRs with the same text become one
entry listing both PRs.

A `summary` fragment is a full sentence with its period, e.g.
`This release drops support for Python 3.10.`, and gets no PR link. Write any
other entry in the past tense, with code in backticks and no trailing
period, e.g. `3141.fixed.md`:

```
Fixed `flags[key]` of `dpnp.ndarray` and `dpnp.tensor.usm_ndarray` to raise `KeyError` for an unknown key
```

Install the pinned towncrier and create a fragment:

```bash
pip install -r environments/towncrier.txt
towncrier create 3141.fixed.md --content 'Fixed ...'
```

or write the file by hand. Preview the rendered changelog with:

```bash
python scripts/towncrier_build.py build --draft --version dev
```

`scripts/towncrier_build.py` runs towncrier, keeping the entries of each pull
request in the order of their numbers, which `towncrier build` doesn't.

Reviewers check that a fragment was added where needed. Malformed names, an
unknown type and a number of `0` or with a leading zero fail the
`changelog-fragment-names` pre-commit hook, and a `CHANGELOG.md` without the
`<!-- towncrier release notes start -->` line, after which towncrier inserts
each release, fails `changelog-start-string`. The `Changelog` workflow renders
the draft on pull requests that touch `changelog.d/`, `pyproject.toml` or the
towncrier pin.

## Releasing

Render the fragments into `CHANGELOG.md`, which also deletes them with
`git rm`:

```bash
python scripts/towncrier_build.py build --version 0.22.0 --date 2027-01-15
```

and commit. The summary lines under the new heading (supported Python, NumPy
and compiler versions, dropped support) come from the `summary` fragments, so
the pull request that changes one of these adds a `summary` fragment, e.g.
`3173.summary.md`, and the release adds the rest as fragments before the
build.

### Release branches

A minor release, e.g. 0.22.0, is built on `master` before
`maintenance/0.22.x` is cut from it, so the maintenance branch starts with no
fragments.

A patch release, e.g. 0.22.1, is built on `maintenance/0.22.x`, from the
fragments that came with the backported pull requests. `master` still has
those fragments, so a pull request to `master` then copies the new
`## [0.22.1]` section of `CHANGELOG.md` from the maintenance branch and
`git rm`s the fragments it lists, or the next minor release lists them again.
