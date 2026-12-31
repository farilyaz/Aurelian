# Linux CPU environment for the Paris4 pilot

Use an existing x86-64 Linux host with glibc 2.28 or newer, CPython 3.12 and uv 0.10.3. Run commands from `submission/remote`. This environment is CPU-only. Use a separate environment and lock for any future authorized CUDA trial.

[The input](cpu-linux.in) includes [all eight direct pins](requirements-cpu.txt) and adds `torch==2.16.0+cpu`. [The lock](cpu-linux.lock) fixes 37 versions with 628 SHA-256 entries. uv lists multiple distribution hashes for some versions. Keep the binary-only flag and the CPU backend on every installation. A CUDA package or source build is outside the tested resolution.

## Install on the remote CPU host only

Use a new, empty scratch location outside the project. The following assumes `/scratch` already exists and is writable. Confirm the Python version, architecture and glibc before installing. The first install command is a dry run.

```sh
set -eu
uname -m
getconf GNU_LIBC_VERSION
python3.12 --version
uv --version
echo '57cb140690777865deb8e1012fe6a8b5fee3a18908437580f7ad3b4faf876b45  cpu-linux.lock' | sha256sum -c -
VENV=$(mktemp -d /scratch/paris-cpu.XXXXXXXX)
uv --no-config --no-python-downloads venv --python python3.12 "$VENV"
. "$VENV/bin/activate"
uv --no-config --no-python-downloads pip install --dry-run --torch-backend cpu \
  --only-binary :all: --require-hashes -r cpu-linux.lock
uv --no-config --no-python-downloads pip install --torch-backend cpu \
  --only-binary :all: --require-hashes -r cpu-linux.lock
uv --no-config pip check
python - <<'PY'
import platform, sys
import torch, numpy, scipy, sklearn, imagecodecs, tifffile, zarr, numcodecs, huggingface_hub
assert sys.platform == "linux" and platform.machine() == "x86_64"
assert sys.version_info[:2] == (3, 12)
assert str(torch.__version__) == "2.16.0+cpu" and torch.version.cuda is None
print(sys.executable, torch.__version__)
PY
python ready.py --scratch /scratch
python test_audit.py
python test_paris.py
python test_baselines.py
python test_infer.py
```

Stop on an error. Keep the environment path and machine details with the run report. See [the audit checklist](AUDIT.md) for data preparation and subsequent checks. The commands here request no scan data.

## What was verified

Cross-platform resolution and the hash-required installation dry run both succeeded on macOS with uv 0.10.3, using the Linux target below. An independent compile to standard output matched the lock byte for byte. In each traced resolution there were 74 fresh GET requests, including 37 wheel metadata requests and zero wheel payload requests. The chosen CPU wheel was `torch-2.16.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl`. Its [PyTorch CPU index](https://download.pytorch.org/whl/cpu/torch/) SHA-256 is `3fbb45061f100b1ecc181ae0f4cae84f485569b51b59d069dff1127e2afb199e`, included in the lock.

Only metadata was checked. Actual artifact hashes, native library loading, Python imports and successful execution of the Linux tests still require the remote install. No Linux wheels, datasets or checkpoints were installed on the Mac. No paid instance was started.

## Recheck or refresh

The following resolves the input against current package indexes and compares the result to the reviewed lock. Run in Bash. Future unpinned transitive releases can change the result. Investigate differences and review a candidate separately before replacing the lock or its checksum.

```bash
set -eo pipefail
uv --no-cache --no-config --no-python-downloads --native-tls pip compile cpu-linux.in \
  --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
  --torch-backend cpu --only-binary :all: --generate-hashes --no-header | cmp - cpu-linux.lock
uv --no-cache --no-config --no-python-downloads --native-tls pip install \
  --dry-run --reinstall --python python3.12 --python-version 3.12 \
  --python-platform x86_64-manylinux_2_28 --torch-backend cpu \
  --only-binary :all: --require-hashes -r cpu-linux.lock
```
