# Build Xenolith from source

Commands run from the repository root. On Arch Linux, install the build tools
and Level Zero runtime dependencies:

```sh
sudo pacman -S --needed gcc make binutils coreutils level-zero-headers level-zero-loader intel-compute-runtime
```

On Ubuntu 24.04 x86-64, CI and release builds use Intel's pinned offline
compiler to build all five kernel modules with OpenCL C 3.0. Install the
build dependencies with the same recipe when building from source:

```sh
sudo apt-get update
sudo apt-get install -y --no-install-recommends build-essential binutils ca-certificates curl libze-dev
sudo sh installer/packaging/install-ocloc-ubuntu24.sh
```

Running the packaged executable requires the Level Zero loader and a
compatible Intel GPU driver. The offline compiler is a build dependency.

Get Unsloth's [Gemma 4 26B-A4B IT QAT UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/main/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf), then build and configure Xenolith:

```sh
make
./xenolith config init --model /absolute/path/model.gguf --ctx 65536
./xenolith chat
```

The executable embeds five SPIR-V modules. The offline compilation targets
are Xe-LP for the common module, DG2 for the two F16 projection variants and
the shared gate/up module, and PVC for three-stage attention. Level Zero
compiles the selected modules for the actual GPU at startup. Xenolith selects
kernels according to device capabilities and prefill shape. Dense XMX
projections accumulate in FP32. Routed experts fuse gate and up with GELU
and multiplication. Their down projection reuses the same expert row tiles
in one indirect launch per layer and FFN chunk, including partial tiles.
On devices with 2D block reads and sufficient local memory, the fused shared
gate/up kernel handles partial chunks as well as full 512-row chunks when its
input is aligned. The three-stage attention path reserves up to 512 MiB of
scratch across both surfaces when enabled. `make quality-build-info` lists
the embedded modules. Lines beginning with `XE_QUALITY_DISPATCH` report the
selected paths and the reasons for using common kernels.

Configuration is shared with packaged installations. Initialization does not
download a model or overwrite an existing configuration. Add
`--mmproj /absolute/path/mmproj-F16.gguf` to `config init` to enable vision.
See the [CLI reference](cli.md#native-configuration) for configuration paths
and options.

To install the built command for your user:

```sh
make install
```

By default, `make install` places `xenolith` under `~/.local/bin`. Set
`PREFIX=/chosen/root` to use another installation prefix. Packagers can stage
the command with `make install PREFIX=/usr DESTDIR=/absolute/staging`; `DESTDIR`
is prepended to the install path. The target installs only the `xenolith`
command and refuses to replace a symlink or directory at that command path.

For a Level Zero device/runtime check that does not load model weights, see
[`xenolith check-device`](cli.md#device-check). For all commands and options,
run `./xenolith --help`.
