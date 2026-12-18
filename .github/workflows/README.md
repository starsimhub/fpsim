# GitHub workflows

These workflows are the same in every Starsim model, apart from the settings at the top of each file.

- `tests.yaml`: runs the tests on every PR, every merge to `main`, and every night.
- `test_docs.yaml`: builds the docs on every PR.
- `publish_docs.yaml`: publishes the docs on every merge to `main`.
- `release.yaml`: run by hand from `main` (Actions → Release FPsim → Run workflow), with the version to confirm. It runs `docs/release`, which checks that the version is new and has a section in `CHANGELOG.md`, and that the tests and docs passed on that commit, then creates the tag and the GitHub release. You can also run `docs/release` yourself from an up-to-date `main`.
- `pypi_release.yaml`: started on the new tag: builds the wheel and sdist, tests the wheel, and publishes them to PyPI if that passes.

## PyPI's trusted publisher

PyPI accepts FPsim from `pypi_release.yaml` because of a trusted publisher, so don't rename that file or its `pypi` environment. If it ever needs setting up again:

1. Log into the owner's PyPI account
2. Go to https://pypi.org/manage/project/fpsim/settings/publishing
3. Fill in the form (owner `starsimhub`, repository `fpsim`, workflow `pypi_release.yaml`, environment `pypi`)
4. Click "Add"
