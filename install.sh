#!/usr/bin/env bash
# ApexAstro-RS idempotent installer
# Supports standalone installation (~/.local/bin + ~/.apex-astro),
# low-RAM / Pi-safe builds (auto swap + bounded rustc jobs), and optional
# ApexOS-RS sibling wiring (--apexos-dir /path/to/ApexOS-RS).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${APEX_ASTRO_BIN_DIR:-$HOME/.local/bin}"
DATA_DIR="${APEX_ASTRO_DATA_DIR:-$HOME/.apex-astro}"
APEXOS_DIR=""
WITH_PYTHON_VENV=0
WITH_ONNX=0
WITH_HUD=0
FORCE_LOW_RAM=0
NO_SWAP=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [OPTIONS]

Options:
  --bin-dir <DIR>       Install binaries to DIR (default: ~/.local/bin)
  --data-dir <DIR>      Initialize ApexAstro data dir (default: ~/.apex-astro)
  --apexos-dir <DIR>    Print/stage ApexOS-RS plugins.toml snippet for DIR
  --with-hud            Also build & install the native GPU Mission HUD (`astro-hud`)
  --with-python         Create optional ~/.apex-astro/.venv with astropy/lightkurve/astroquery
  --onnx                Build with optional ONNX Runtime (`ort`) triage engine enabled
  --low-ram             Force low-RAM build mode (-j1/2, opt-level=2, LTO off, swap top-up)
  --no-swap             Skip temporary disk-backed build swap top-up
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --apexos-dir) APEXOS_DIR="$2"; shift 2 ;;
    --with-hud) WITH_HUD=1; shift ;;
    --with-python) WITH_PYTHON_VENV=1; shift ;;
    --onnx) WITH_ONNX=1; shift ;;
    --low-ram) FORCE_LOW_RAM=1; shift ;;
    --no-swap) NO_SWAP=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

# ── Low-RAM build guard + temporary disk-backed build swap ───────────────────
# Counts ONLY disk-backed swap (/proc/swaps minus /dev/zram*): zram lives inside
# RAM (~1/3-1/2 stays resident as compressed pages) and does not provide real
# OOM headroom for a Rust release link on 4 GB / 8 GB Pis.
BUILD_SWAP=""
remove_build_swap() {
  [[ -n "$BUILD_SWAP" ]] || return 0
  local run_priv=()
  [[ $EUID -ne 0 ]] && run_priv=(sudo -n)
  "${run_priv[@]}" swapoff "$BUILD_SWAP" 2>/dev/null || true
  "${run_priv[@]}" rm -f "$BUILD_SWAP" 2>/dev/null || true
  echo "==> Removed temporary build swap ($BUILD_SWAP)"
  BUILD_SWAP=""
}
trap remove_build_swap EXIT

ensure_build_swap() {
  local need_kb="$1"
  [[ "$NO_SWAP" -eq 1 ]] && return 0
  [[ -r /proc/swaps ]] || return 0

  local have_kb sz_mb free_mb
  have_kb=$(awk '$1 !~ /^\/dev\/zram/ && NR > 1 {s += $3} END {print s + 0}' /proc/swaps 2>/dev/null || echo 0)
  if [[ "$have_kb" -ge "$need_kb" ]]; then
    echo "==> Disk-backed swap ($((have_kb / 1024)) MB) already sufficient for build"
    return 0
  fi

  local run_priv=()
  if [[ $EUID -ne 0 ]]; then
    if sudo -n true 2>/dev/null; then
      run_priv=(sudo -n)
    else
      echo "==> Note: low RAM detected and disk-backed swap is $((have_kb / 1024)) MB;"
      echo "    run as root/sudo (or pre-enable swap) if rustc needs extra swap headroom."
      return 0
    fi
  fi

  sz_mb=$(( (need_kb - have_kb) / 1024 + 256 ))
  free_mb=$(df -Pm /var/tmp 2>/dev/null | awk 'NR==2{print $4}')
  if [[ -n "$free_mb" && "$sz_mb" -gt $(( free_mb - 2048 )) ]]; then
    sz_mb=$(( free_mb - 2048 ))
    if [[ "$sz_mb" -lt 512 ]]; then
      echo "==> Low disk on /var/tmp (${free_mb} MB free) — skipping build-swap top-up"
      return 0
    fi
    echo "==> Build swap capped to ${sz_mb} MB by free disk on /var/tmp"
  fi

  BUILD_SWAP="/var/tmp/apexastro-build-swap"
  "${run_priv[@]}" rm -f "$BUILD_SWAP" 2>/dev/null || true
  echo "==> Adding ${sz_mb} MB temporary disk-backed build swap ($BUILD_SWAP)..."
  if ! "${run_priv[@]}" fallocate -l "${sz_mb}M" "$BUILD_SWAP" 2>/dev/null; then
    "${run_priv[@]}" dd if=/dev/zero of="$BUILD_SWAP" bs=1M count="$sz_mb" status=none 2>/dev/null \
      || { echo "==> Could not allocate build swap — continuing without it"; BUILD_SWAP=""; return 0; }
  fi
  "${run_priv[@]}" chmod 600 "$BUILD_SWAP" || true
  if ! "${run_priv[@]}" mkswap "$BUILD_SWAP" >/dev/null 2>&1 || ! "${run_priv[@]}" swapon "$BUILD_SWAP" 2>/dev/null; then
    echo "==> Could not enable build swap — continuing without it"
    "${run_priv[@]}" rm -f "$BUILD_SWAP" 2>/dev/null || true
    BUILD_SWAP=""
  fi
}

BUILD_ENV=()
RAM_KB=$(awk '/^MemTotal:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
AVAIL_KB=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)

if [[ "$FORCE_LOW_RAM" -eq 1 ]] || { [[ "$RAM_KB" -gt 0 && "$RAM_KB" -lt 6291456 ]]; }; then
  BUILD_JOBS=2
  if [[ "$RAM_KB" -gt 0 && "$RAM_KB" -lt 4718592 ]]; then
    BUILD_JOBS=1
  fi
  echo "==> Low-RAM build mode ($((RAM_KB / 1024)) MB total): -j$BUILD_JOBS, opt-level=2, LTO off"
  BUILD_ENV=(
    CARGO_BUILD_JOBS="$BUILD_JOBS"
    CARGO_PROFILE_RELEASE_OPT_LEVEL=2
    CARGO_PROFILE_RELEASE_LTO=off
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
  )
  ensure_build_swap 4194304   # ~4 GiB disk-backed swap headroom
elif [[ "$AVAIL_KB" -gt 0 && "$AVAIL_KB" -lt 8388608 ]]; then
  echo "==> Busy/8GB-class host ($((AVAIL_KB / 1024)) MB RAM available): capping to -j2 + swap check"
  BUILD_ENV=(
    CARGO_BUILD_JOBS=2
    CARGO_PROFILE_RELEASE_OPT_LEVEL=2
    CARGO_PROFILE_RELEASE_LTO=off
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
  )
  ensure_build_swap 4194304   # ~4 GiB disk-backed swap headroom
fi

CARGO_ARGS=(--manifest-path "$REPO_DIR/Cargo.toml" --release --bin apex-astro --bin astro-mcp)
if [[ "$WITH_HUD" -eq 1 ]]; then
  CARGO_ARGS+=(--bin astro-hud)
fi
if [[ -f "$REPO_DIR/Cargo.lock" ]]; then
  CARGO_ARGS+=(--locked)
fi
if [[ "$WITH_ONNX" -eq 1 ]]; then
  CARGO_ARGS+=(--features astro-triage/onnx)
  echo "==> Building ApexAstro-RS release binaries WITH --features astro-triage/onnx..."
else
  echo "==> Building ApexAstro-RS release binaries (pure Rust, zero ONNX bloat)..."
fi

env "${BUILD_ENV[@]}" cargo build "${CARGO_ARGS[@]}"
remove_build_swap

mkdir -p "$BIN_DIR" "$DATA_DIR/artifacts" "$DATA_DIR/policies"
install -m 0755 "$REPO_DIR/target/release/apex-astro" "$BIN_DIR/apex-astro"
install -m 0755 "$REPO_DIR/target/release/astro-mcp"  "$BIN_DIR/astro-mcp"
if [[ "$WITH_HUD" -eq 1 ]]; then
  install -m 0755 "$REPO_DIR/target/release/astro-hud" "$BIN_DIR/astro-hud"
fi

echo "==> Installed:"
echo "    $BIN_DIR/apex-astro"
echo "    $BIN_DIR/astro-mcp"
if [[ "$WITH_HUD" -eq 1 ]]; then
  echo "    $BIN_DIR/astro-hud (GPU Mission HUD + CASTOR ACP Chat)"
  if command -v agy >/dev/null 2>&1 || [[ -x "$HOME/.local/bin/agy" ]]; then
    echo "    AGY CLI detected — onboard CASTOR chat will use native \`agy acp\` subscription piggyback."
  elif [[ -n "${GEMINI_API_KEY:-${GOOGLE_API_KEY:-}}" ]]; then
    echo "    GEMINI_API_KEY detected — onboard CASTOR chat will use Gemini REST API fallback."
  else
    echo "    Note: install Antigravity CLI (\`agy\`) or export GEMINI_API_KEY to enable onboard CASTOR chat."
  fi
fi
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
