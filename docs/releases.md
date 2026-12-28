# Release Vivian for Linux x86-64, ARM64 and ARMv6

[GitLab CI](../.gitlab-ci.yml) and [GitHub Actions](../.github/workflows/ci.yml) use the same [test and release script](../tools/ci.sh). Both produce downloadable build artifacts. Publication to a public release or package registry is a separate manual step. The workflows require no personal API keys.

## Prepare a release

1. Update the version in `Cargo.toml`, refresh the lockfile with Cargo, update the [changelog](../CHANGELOG.md) and check versioned examples. Follow [Contributing](../CONTRIBUTING.md) to run the reference and trainer tests.
2. Tag the intended commit with `vMAJOR.MINOR.PATCH`, for example `v1.3.0`. Pushing this tag starts the release build. A mismatch with the Cargo package version fails the build.
3. Download the `release-linux` job artifacts on GitLab or the `Vivian-v1.3.0` artifact under **Actions → Vivian → Artifacts** on GitHub. Unzip the outer download if necessary.
4. Verify all seven SHA-256 files. Publish all six Linux archives, the source archive and all seven checksum files together. GitHub workflow artifacts are subject to repository retention settings.

GitLab checks branches and merge requests. GitHub checks pull requests and pushes to `main`. A version tag runs the checks again. Both configurations use a Debian-based Rust image on Linux x86-64. GitLab needs an amd64 runner with the Docker executor.

| File for version 1.3.0 | Contents |
| --- | --- |
| `Vivian-1.3.0-Linux-armv6.tar.gz` | ARMv6 executable with SMLAD enabled by default for the original Pi Zero W with a dedicated [guide](pi-zero.md) |
| `Vivian-1.3.0-Linux-aarch64.tar.gz` | ARM64 executable for 64-bit Raspberry Pi OS with embedded model, smoke test, benchmark, guide and licenses |
| `Vivian-1.3.0-Linux-x86_64.tar.gz` | Executable with the embedded model, installation guide, smoke test, license texts and attribution |
| `Vivian-1.3.0-Nano-Single-Linux-{armv6,aarch64,x86_64}.tar.gz` | One package per architecture with the smaller Nano Single model |
| `Vivian-1.3.0-Source.tar.gz` | Committed sources, model assets, tools, optional trainer, reference, vendored Rust dependencies and local Cargo configuration |
| `*.tar.gz.sha256` | One checksum file per archive |

## What CI checks

After rustfmt and Clippy, CI runs the Rust tests, reference comparisons, Wyoming tests and [trainer tests](../trainer/test_trainer.py). The trainer creates its own temporary corpus and executable. Its test weights stay outside all archives.

The [release script](../tools/release.sh) archives the Git commit and adds the Rust dependencies resolved by `cargo vendor --locked`. It extracts the source archive into a new directory and builds offline with an empty Cargo cache. Zig links all six Linux binaries for glibc 2.28. The binary has a portable CPU path and selects optimized instructions at runtime.

CI verifies all six Linux archives and their license files. It checks the ARMv6 CPU attributes and hard-float loader, plus the ARM64 ELF architecture and segment alignment. On x86-64 it tests the version, Alltag synthesis, matching output across thread counts, segment ordering and overwrite protection. Finally, a Python Wyoming client connects to the packaged executable over loopback. The service uses the separately installed system copy of eSpeak NG. The completed files are in `dist/v1.3.0/`.

Run `sh pruefen.sh` and `python3 bench-device.py` in the extracted ARM64 directory. Record the test hardware in the release notes. The [Pi Zero W tests](benchmark.md#original-raspberry-pi-zero-w-rev-11) cover the 32-bit ARMv6 build. For a local cross-build with Zig installed under `.cross/ziglang`, run the following commands.

```sh
rustup target add aarch64-unknown-linux-gnu
sh tools/linux.sh aarch64
sh tools/package.sh target/aarch64-unknown-linux-gnu/release/vivian dist/Vivian-1.3.0-Linux-aarch64.tar.gz aarch64
```

For Nano Single, run `sh tools/linux.sh aarch64 nano-single`. The output is `target/nano-single-release/target/aarch64-unknown-linux-gnu/release/vivian`. The build checks the embedded weight bytes for each variant.

## Build the Rust executable offline

Install the Rust toolchain, a C linker and eSpeak NG with German language data before going offline. Use the **Source archive produced by this pipeline**. The automatic repository downloads provided by GitHub and GitLab omit the vendored dependencies. Optional Python training packages are installed separately.

```sh
sha256sum -c Vivian-1.3.0-Source.tar.gz.sha256
tar -xzf Vivian-1.3.0-Source.tar.gz
cd Vivian-1.3.0
cargo test --release --frozen
cargo build --release --frozen
./target/release/vivian -o hello.wav 'Hallo aus dem Wohnzimmer.'
```

This native build uses the system libraries on your build machine. Use the CI procedure to target the release package's glibc version.

## Rehearse a tag build locally

These commands create a fresh output directory and run a disposable container. The container reads the latest commit through a read-only mount and installs its own dependencies. Run `tools/ci-install.sh` only in such a container. You can try the release build without pushing a tag.

```sh
output=$(mktemp -d)
docker run --rm --platform linux/amd64 \
  --mount "type=bind,src=$PWD,dst=/repo,readonly" \
  --mount "type=bind,src=$output,dst=/out" \
  rust:1.100.1-slim-bookworm sh -ec '
    apt-get update -qq
    apt-get install -y --no-install-recommends git
    git clone --no-local /repo /build
    cd /build
    sh tools/ci-install.sh
    sh tools/ci.sh v1.3.0
    cp -r dist/v1.3.0 /out/
  '
ls "$output/v1.3.0"
```
