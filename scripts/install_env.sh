#!/usr/bin/env bash
# Install all build/runtime dependencies for the native C++ ov_bench engine
# and the Python backend. Optional framework reference dependencies are
# installed only with --with-optional-python.
#
# System packages (Debian/Ubuntu):
#   build-essential, cmake, pkg-config
#   libssl-dev        OpenSSL Crypto (MD5, RAND_bytes)
#   libjpeg-dev       JPEG image decoding (--images)
#   libpng-dev        PNG image decoding (--images)
#   nlohmann-json3-dev JSON report/manifest support
# Python packages:
#   openvino, numpy   Python backend (python -m ov_bench)
# Optional (PyTorch model-file support and reference workers):
#   onnxruntime, torch, transformers, safetensors
#
# Usage:
#   bash scripts/install_env.sh
#   bash scripts/install_env.sh --with-optional-python
#   bash scripts/install_env.sh --python-only
#   bash scripts/install_env.sh --system-only
#   bash scripts/install_env.sh --dry-run
set -euo pipefail

SYSTEM_ONLY=0
PYTHON_ONLY=0
WITH_OPTIONAL_PYTHON=0
DRY_RUN=0

usage() {
        cat <<'EOF'
Usage: bash scripts/install_env.sh [options]

Install ov_bench dependencies.

  --system-only           Install only OS development packages
  --python-only           Install only Python packages
  --with-optional-python  Also install ONNX Runtime, PyTorch, Transformers, Safetensors
  --dry-run               Print commands/packages without installing
  -h, --help              Show this help

Environment overrides:
  PYTHON                  Python interpreter (default: python3)
EOF
}

while (($#)); do
        case "$1" in
                -h|--help) usage; exit 0 ;;
                --system-only) SYSTEM_ONLY=1 ;;
                --python-only) PYTHON_ONLY=1 ;;
                --with-optional-python) WITH_OPTIONAL_PYTHON=1 ;;
                --dry-run) DRY_RUN=1 ;;
                *) echo "Unsupported option: $1; see --help" >&2; exit 2 ;;
        esac
        shift
done

if ((SYSTEM_ONLY && PYTHON_ONLY)); then
        echo "--system-only and --python-only are mutually exclusive" >&2
        exit 2
fi

PYTHON="${PYTHON:-python3}"
SYSTEM_PACKAGES=(
        build-essential
        cmake
        pkg-config
        libssl-dev
        libjpeg-dev
        libpng-dev
        nlohmann-json3-dev
)
PYTHON_PACKAGES=(openvino numpy)
OPTIONAL_PYTHON_PACKAGES=(onnxruntime torch transformers safetensors)

run() {
        if ((DRY_RUN)); then
                printf '[dry-run]'
                printf ' %q' "$@"
                printf '\n'
        else
                "$@"
        fi
}

install_system() {
        local sudo_cmd=()
        if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
                sudo_cmd=(sudo)
        fi
        echo "Installing system packages: ${SYSTEM_PACKAGES[*]}"
        run "${sudo_cmd[@]}" env DEBIAN_FRONTEND=noninteractive \
                apt-get update
        run "${sudo_cmd[@]}" env DEBIAN_FRONTEND=noninteractive \
                apt-get install -y "${SYSTEM_PACKAGES[@]}"
}

install_python() {
        local packages=("${PYTHON_PACKAGES[@]}")
        if ((WITH_OPTIONAL_PYTHON)); then
                packages+=("${OPTIONAL_PYTHON_PACKAGES[@]}")
        fi
        echo "Installing Python packages: ${packages[*]}"
        run "$PYTHON" -m pip install --upgrade "${packages[@]}"
}

if ((!PYTHON_ONLY)); then
        install_system
fi
if ((!SYSTEM_ONLY)); then
        install_python
fi

if ((DRY_RUN)); then
        exit 0
fi

if ((!SYSTEM_ONLY)); then
        OPENVINO_DIR="$("$PYTHON" - <<'PY'
import pathlib
import openvino

root = pathlib.Path(openvino.__file__).resolve().parent
candidates = [
    root / "cmake" / "OpenVINOConfig.cmake",
    root / "cmake",
]
for candidate in candidates:
    if candidate.exists():
        print(candidate.parent if candidate.is_file() else candidate)
        break
else:
    print(root)
PY
)"
        echo
        echo "OpenVINO CMake directory: ${OPENVINO_DIR}"
        echo "Build the native engine with:"
        echo "  bash scripts/build_cpp.sh --openvino-dir \"${OPENVINO_DIR}\""
fi
