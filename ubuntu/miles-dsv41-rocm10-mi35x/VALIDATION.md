# Validation — 2026-12-02

## Implemented

- Single Dockerfile, no local COPY/ADD inputs, pinned Liz base digest and changes commit.
- All software source modifications happen during docker build. No runtime patch or library-install script.
- Missing CLI tools installed during build; compiled GPU/Python packages inherited from the base.
- External ionic 2410 override, if requested, is fetched and checksum/ELF/linkage checked during build. Default keeps base providers, suitable for testing the observed Mellanox host without applying ionic-specific overrides.
- Network devices/GID must be configured explicitly for Ray/training; no hardcoded ionic device fallback.
- GPU smoke includes Liz's original import probe and additional newly-authored checks.

## Checks performed

- Windows-side validation: 7 embedded Python blocks parse; 8 Bash blocks pass syntax checks.
- Earlier isolated installation against 20 original upstream source files reproduced all 23 reviewed final source hashes. The embedded source installer remains unchanged; this is not a build against the actual base image.
- Model helper/payload tests from the preparation workspace: 4 passed, 1 symlink test skipped because of Windows permissions.
- CPU-only repository tests on the Linux target: 3 passed, 0 skipped (single-file/Python contract, quant-map headers, overlay symlinks/input preservation/overwrite refusal). These tests extract tools from the submitted Dockerfile and require no Docker daemon or GPU.
- Read-only target inspection: CentOS Stream 9, Docker 28.5.0 available to the user, 8 MI350X GPUs, 4 ACTIVE mlx5 devices, base image not cached. No build, container, GPU arithmetic, MORI benchmark or training was started during inspection.

## Still unverified / missing

- Actual Docker build, including source/hash compatibility with the full pinned base image, apt resolution and inherited module APIs.
- GPU/RDMA smoke, model loading, numerical correctness, two-node MORI data transfer and original 4-node training topology.
- The standalone inputs for SGLang/aiter were reconstructed from upstream history near image build time. The build's 23 final hashes intentionally fail if the actual base produces different output; don't bypass that check.
- Exact trusted download URL and SHA256 of Liz's external `libionic.so.1.1.2410`, if deploying on an ionic cluster that requires it. No substitute version has been silently installed.
- Real model/data paths, sufficient storage, fabric GID selection, and confirmation of original H200 preset / PP1 flags versus README topology.

## Test provenance

The smoke script, final-source checker, CPU packaging tests and portable wrappers were authored for this packaging task. `imp_test.py`, the other upstream debug tests, quantization code and functional source changes come from the pinned Liz repository. Calling the original import probe does not turn the new smoke suite into Liz's validated full workload.
