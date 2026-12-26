# ci-toolkit

Shared, stack-agnostic GitHub Actions reusable workflow, composite action, and stdlib-only runner utilities.

## Contents

- `.github/workflows/standard-ci.yml`: Reusable `workflow_call` workflow that routes private repositories to `[self-hosted, linux-ci]` and public repositories (or `force_github_hosted: true`) to `ubuntu-latest` with matrix sharding.
- `.github/workflows/github-release.yml`: Reusable `workflow_call` workflow that idempotently creates or updates a GitHub Release on `v*` tags using formatted release notes from `version.json` (with automatic `--generate-notes` fallback), keeping `contents: write` isolated from CI jobs.
- `.github/actions/run-standard-ci/action.yml`: Composite action executing clean-room Python, Node.js, and Docker verification plus sharded pytest runs.
- `.github/workflows/ci.yml`: Public validation workflow for this repository (YAML validation, bytecode compilation, portability scan, and sharded smoke tests).
- `runner/`: Standalone stdlib-only helpers:
  - `detect_stacks.py`: Detects Python, Node.js, Docker, and Home Assistant stacks offline.
  - `check_portability.py`: Flags hardcoded host home paths in Python test files.
  - `test_runner.py`: FIFO lock wrapper (`--lock-exec`) and auto-tuned sharded pytest executor (`--ci`).
  - `render_release_notes.py`: Renders structured Markdown release notes and titles from `version.json` for `github-release.yml`.

## Usage

Call the reusable workflow from a repository workflow:

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

permissions:
  contents: read

jobs:
  ci:
    uses: cavuminfundo/ci-toolkit/.github/workflows/standard-ci.yml@v1
    with:
      publish_docker: false
      public_shards: 2

  release:
    needs: [ci]
    if: ${{ github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v') }}
    uses: cavuminfundo/ci-toolkit/.github/workflows/github-release.yml@v1
    permissions:
      contents: write
```

## Inputs (`standard-ci.yml`)

| Input | Type | Default | Purpose |
| --- | --- | --- | --- |
| `publish_docker` | boolean | `false` | Build and push images to GHCR on `main` or `v*` tags after CI passes |
| `docker_images` | string | `""` | JSON array of `{"context", "dockerfile", "image"}` entries; defaults to root `Dockerfile` when present |
| `public_shards` | number | `1` | Matrix shard count for GitHub-hosted runs, clamped to `1..20` |
| `force_github_hosted` | boolean | `false` | Force `ubuntu-latest` even for private repositories |
| `python_version` | string | `"3.12"` | Python version installed on GitHub-hosted runners |
| `node_version` | string | `"22"` | Node.js version installed on GitHub-hosted runners |
| `toolkit_ref` | string | `"v1"` | Documented toolkit ref (cross-repo `uses:` stays pinned statically to `v1`) |

## Self-Hosted Runner Contract

Jobs labeled `[self-hosted, linux-ci]` expect `python3`, `uv`, `node`/`npm`, and `docker` (with Buildx) preinstalled, writable `/var/lock/ci_runner_queue` (owned by the runner user with `0700` permissions) for the FIFO lock across build and test, writable `/var/cache/ci-runner/uv` for the uv cache, and at least 5 GB free on `/`.

## Security Notes

- Default workflow permissions are `contents: read`; `packages: write` is granted only to publish jobs.
- Workflow inputs and GitHub context values are passed through `env:` variables rather than interpolated directly into shell scripts, and JSON inputs are parsed and validated with Python rather than `eval`.
- Third-party actions are referenced by major version tags (`@v3`, `@v4`, `@v5`); pin them to immutable commit SHAs after initial release if your threat model requires it.

## License

MIT — see [LICENSE](LICENSE).
