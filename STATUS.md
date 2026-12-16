# Status

**Finished.** The library, tests, worked example, CI and release workflow are complete. Nothing has been published: no tag has been pushed and the package is not on PyPI.

## How to publish to PyPI later

1. **Check the name is still free.** Open <https://pypi.org/project/calibration-metrics/>. If it now exists, pick a new name, change `name` in `pyproject.toml`, the `url` in `.github/workflows/release.yml`, the install commands in `README.md` and the version lookup in `src/calibration_metrics/__init__.py`.
2. **Decide on the repository's visibility.** The package metadata links to this repository, so it is worth making it public before publishing (GitHub: Settings, General, Danger Zone, Change visibility).
3. **Register the trusted publisher on PyPI.** Sign in to <https://pypi.org> (two-factor authentication is required), go to Your account, Publishing, and add a pending publisher with:
   - PyPI project name: `calibration-metrics`
   - Owner: `Liqem`
   - Repository name: `calibration-metrics`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
4. **Create the `pypi` environment on GitHub.** In the repository: Settings, Environments, New environment, name it `pypi`. Optionally add yourself as a required reviewer so every release waits for your approval, and limit deployments to tags matching `v*`.
5. **Make the README work on PyPI.** PyPI shows `README.md` but cannot follow links relative to the repository. Change the links to `examples/`, `docs/`, `STATUS.md` and `LICENSE` to full `https://github.com/Liqem/calibration-metrics/blob/main/...` addresses, use `https://raw.githubusercontent.com/Liqem/calibration-metrics/main/examples/reliability_diagram.png` for the image (this needs the repository to be public), and replace the "not on PyPI yet" wording.
6. **Check the version.** `version` in `pyproject.toml` is `0.1.0`. Change it and commit if you want a different first version.
7. **Tag and push.** From an up to date `main` with a green CI run:

   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

8. **Watch the release.** In the Actions tab, the Release workflow checks the tag matches the version, runs the tests, builds the package and publishes. Approve the `pypi` environment if you added a reviewer. The package then appears at <https://pypi.org/project/calibration-metrics/>.
9. **Check the install** in a fresh environment: `pip install "calibration-metrics[plot]"`.

Optional dry run: register the same trusted publisher on <https://test.pypi.org>, add `repository-url: https://test.pypi.org/legacy/` under `with:` on the publish step on a branch, and push a test tag from that branch.
