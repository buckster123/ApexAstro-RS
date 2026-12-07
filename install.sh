#!/usr/bin/env bash
# ApexAstro-RS idempotent installer
# Supports standalone installation (~/.local/bin + ~/.apex-astro)
# and optional ApexOS-RS sibling wiring (--apexos-dir /path/to/ApexOS-RS).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${APEX_ASTRO_BIN_DIR:-$HOME/.local/bin}"
DATA_DIR="${APEX_ASTRO_DATA_DIR:-$HOME/.apex-astro}"
APEXOS_DIR=""
WITH_PYTHON_VENV=0
WITH_ONNX=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [OPTIONS]

Options:
  --bin-dir <DIR>       Install binaries to DIR (default: ~/.local/bin)
  --data-dir <DIR>      Initialize ApexAstro data dir (default: ~/.apex-astro)
  --apexos-dir <DIR>    Print/stage ApexOS-RS plugins.toml snippet for DIR
  --with-python         Create optional ~/.apex-astro/.venv with astropy/lightkurve/astroquery
  --onnx                Build with optional ONNX Runtime (`ort`) triage engine enabled
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --apexos-dir) APEXOS_DIR="$2"; shift 2 ;;
    --with-python) WITH_PYTHON_VENV=1; shift ;;
    --onnx) WITH_ONNX=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

CARGO_FEATURES=()
if [[ "$WITH_ONNX" -eq 1 ]]; then
  CARGO_FEATURES=(--features onnx)
  echo "==> Building ApexAstro-RS release binaries WITH --features onnx..."
else
  echo "==> Building ApexAstro-RS release binaries (pure Rust, zero ONNX bloat)..."
fi
cargo build --manifest-path "$REPO_DIR/Cargo.toml" --release "${CARGO_FEATURES[@]}" --bin apex-astro --bin astro-mcp

mkdir -p "$BIN_DIR" "$DATA_DIR/artifacts" "$DATA_DIR/policies"
install -m 0755 "$REPO_DIR/target/release/apex-astro" "$BIN_DIR/apex-astro"
install -m 0755 "$REPO_DIR/target/release/astro-mcp"  "$BIN_DIR/astro-mcp"

echo "==> Installed:"
echo "    $BIN_DIR/apex-astro"
echo "    $BIN_DIR/astro-mcp"
echo "    Data dir: $DATA_DIR"

if [[ "$WITH_PYTHON_VENV" -eq 1 ]]; then
  VENV_DIR="$DATA_DIR/.venv"
  echo "==> Provisioning isolated Python sandbox venv at $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  "$VENV_DIR/bin/pip" install astropy lightkurve astroquery numpy
fi

if [[ -n "$APEXOS_DIR" ]]; then
  echo "==> ApexOS-RS integration hint for $APEXOS_DIR:"
  echo "    Append $REPO_DIR/deploy/plugins.astro.toml to your ApexOS-RS plugins.toml"
  echo "    (update command = \"$BIN_DIR/astro-mcp\" if installing to a non-system path)."
fi

echo "==> Verification:"
"$BIN_DIR/apex-astro" --data-dir "$DATA_DIR" status
