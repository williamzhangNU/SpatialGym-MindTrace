#!/usr/bin/env bash
# setup_isaac.sh — Isaac Sim / Lab setup (run as root or user; auto-drops privileges)
#
# Installs (all under ~/):
#   - Miniconda            → ~/miniconda3/  (+ ToS acceptance for main & r channels)
#   - Conda env            → ~/miniconda3/envs/spatial_gym/  (python 3.11)
#   - PyTorch + torchvision → inside conda env (pip, cu128)
#   - Isaac Sim binary     → ~/isaacsim/  (+ post_install.sh)
#   - Isaac Sim pip pkg    → inside conda env (isaacsim[all,extscache])
#   - Isaac Lab            → ~/IsaacLab/  (git clone + ./isaaclab.sh --install)
#   - spatial_gym_core (editable, with [api,assets] extras → anthropic, openai,
#     objaverse, huggingface_hub, trimesh). Extras declared in
#     SpatialGym_IsaacLab/source/spatial_gym_core/pyproject.toml
#
# Log: ./setup_isaac.log
set -euo pipefail

LOG_FILE="$(pwd)/setup_isaac.log"
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
_log() { echo -e "$*" | tee -a "$LOG_FILE"; }
log_info()  { _log "${BLUE}[INFO]${NC} $*"; }
log_ok()    { _log "${GREEN}[ OK ]${NC} $*"; }
log_warn()  { _log "${YELLOW}[WARN]${NC} $*"; }
log_err()   { _log "${RED}[ERR ]${NC} $*"; }

ISAACSIM_VER="${ISAACSIM_VER:-5.1.0}"
PYTHON_VER="${PYTHON_VER:-3.11}"
# torch 2.8: violates Isaac Sim 5.1's torch==2.7 pin (tolerated) but matches
# vllm 0.11.0 + flash-attn 2.8.3 prebuilt wheels. See package-versions.md.
TORCH_VER="${TORCH_VER:-2.8.0}"
TORCHVISION_VER="${TORCHVISION_VER:-0.23.0}"
TORCHAUDIO_VER="${TORCHAUDIO_VER:-2.8.0}"
CUDA_CHANNEL="${CUDA_CHANNEL:-cu128}"
FLASH_ATTN_VER="${FLASH_ATTN_VER:-2.8.3}"
FLASH_ATTN_WHEEL="flash_attn-${FLASH_ATTN_VER}+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
CONDA_ENV="${CONDA_ENV:-spatial_gym}"

_real_user="${SUDO_USER:-$(whoami)}"
_real_home="$(getent passwd "$_real_user" | cut -d: -f6)"
SCRIPT_PATH="$(readlink -f "$0")"

ISAACLAB_DIR="${ISAACLAB_DIR:-${_real_home}/IsaacLab}"
ISAACSIM_INSTALL_DIR="${ISAACSIM_INSTALL_DIR:-${_real_home}/isaacsim}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${_real_home}/Downloads}"
CONDA_INSTALL_DIR="${_real_home}/miniconda3"
# Pin env to a known prefix so a global condarc with custom envs_dirs
# can't redirect it elsewhere. All pip calls go through ${ENV_PY}.
ENV_PREFIX="${CONDA_INSTALL_DIR}/envs/${CONDA_ENV}"
ENV_PY="${ENV_PREFIX}/bin/python"

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a

# Run a subcommand as the real user (drops root if needed)
ensure_user() {
  if [[ $EUID -eq 0 && -n "${SUDO_USER-}" ]]; then
    sudo -H -u "$_real_user" bash "$SCRIPT_PATH" "$1"
    return 1
  fi
  return 0
}

_load_conda() {
  declare -f conda > /dev/null && return
  if [[ -f "${CONDA_INSTALL_DIR}/bin/conda" ]]; then
    eval "$("${CONDA_INSTALL_DIR}/bin/conda" shell.bash hook)"
  elif command -v conda > /dev/null; then
    eval "$(conda shell.bash hook)"
  else
    log_err "Conda not found. Run: bash $0 install-conda"; exit 1
  fi
}

_activate_env() {
  _load_conda
  if [[ ! -x "${ENV_PY}" ]]; then
    log_err "Env python missing: ${ENV_PY}. Run: bash $0 isaacsim-pip"
    exit 1
  fi
  conda activate "${ENV_PREFIX}"
  # Belt-and-suspenders: force env's bin to front of PATH. `conda activate`'s
  # PATH update is fragile under non-interactive shells / custom envs_dirs.
  # Subprocesses (e.g. isaaclab.sh) that call bare `pip` rely on this.
  export PATH="${ENV_PREFIX}/bin:${PATH}"
  if [[ "$(command -v python)" != "${ENV_PY}" ]]; then
    log_err "python is $(command -v python), expected ${ENV_PY}"
    exit 1
  fi
}

############################################################
# 1. Install Conda
############################################################
cmd_install_conda() {
  ensure_user "install-conda" || return 0

  if [[ -f "${CONDA_INSTALL_DIR}/bin/conda" ]]; then
    log_ok "Conda found at ${CONDA_INSTALL_DIR}"; return
  fi

  log_info "Installing Miniconda to ${CONDA_INSTALL_DIR}"
  mkdir -p "${DOWNLOAD_DIR}"
  local installer="${DOWNLOAD_DIR}/miniconda.sh"
  wget -qO "${installer}" "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
  bash "${installer}" -b -p "${CONDA_INSTALL_DIR}" && rm -f "${installer}"

  _load_conda
  conda init --all   # writes hook into user's rc files for future shells
  conda config --set auto_activate_base false
  # Make our envs dir take priority. Containers often ship /etc/condarc with
  # envs_dirs=[/venv], which breaks name-based activation. User condarc wins.
  conda config --prepend envs_dirs "${CONDA_INSTALL_DIR}/envs" 2>/dev/null || true
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

  log_ok "Miniconda installed"
}

############################################################
# 2. Isaac Sim binary
############################################################
cmd_isaacsim_binary() {
  ensure_user "binary" || return 0

  if [[ -d "${ISAACSIM_INSTALL_DIR}/kit" ]]; then
    log_ok "Isaac Sim binary already installed"; return
  fi

  local zip="isaac-sim-standalone-${ISAACSIM_VER}-linux-x86_64.zip"
  local url="https://download.isaacsim.omniverse.nvidia.com/${zip}"
  mkdir -p "${ISAACSIM_INSTALL_DIR}" "${DOWNLOAD_DIR}"

  log_info "Downloading Isaac Sim ${ISAACSIM_VER}"
  [[ -f "${DOWNLOAD_DIR}/${zip}" ]] || wget -q -P "${DOWNLOAD_DIR}" "${url}"

  log_info "Extracting to ${ISAACSIM_INSTALL_DIR}"
  unzip -qo "${DOWNLOAD_DIR}/${zip}" -d "${ISAACSIM_INSTALL_DIR}"

  if [[ -x "${ISAACSIM_INSTALL_DIR}/post_install.sh" ]]; then
    "${ISAACSIM_INSTALL_DIR}/post_install.sh"
  fi
  log_ok "Isaac Sim binary installed at ${ISAACSIM_INSTALL_DIR}"
}

############################################################
# 3. Conda env + Isaac Sim pip
############################################################
cmd_isaacsim_pip() {
  ensure_user "isaacsim-pip" || return 0
  _load_conda

  if [[ -x "${ENV_PY}" ]]; then
    log_ok "Conda env exists at ${ENV_PREFIX}"
  else
    log_info "Creating conda env at ${ENV_PREFIX} (python ${PYTHON_VER})"
    # `pip` is explicit: conda-forge's python doesn't bundle it (defaults does).
    conda create -y --prefix "${ENV_PREFIX}" python="${PYTHON_VER}" pip
  fi

  _activate_env
  "${ENV_PY}" -m pip install -q --upgrade pip

  log_info "Installing PyTorch ${TORCH_VER} (${CUDA_CHANNEL})"
  "${ENV_PY}" -m pip install -U "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}" \
    "torchaudio==${TORCHAUDIO_VER}" \
    --index-url "https://download.pytorch.org/whl/${CUDA_CHANNEL}"

  log_info "Installing Isaac Sim ${ISAACSIM_VER} (pip)"
  "${ENV_PY}" -m pip install "isaacsim[all,extscache]==${ISAACSIM_VER}" \
    --extra-index-url https://pypi.nvidia.com
  log_ok "Isaac Sim ${ISAACSIM_VER} pip installed in env '${CONDA_ENV}'"
}

############################################################
# 4. Isaac Lab
############################################################
cmd_isaaclab() {
  ensure_user "isaaclab" || return 0
  _activate_env

  if [[ -d "${ISAACLAB_DIR}" ]]; then
    log_warn "Isaac Lab exists, pulling latest"
    git -C "${ISAACLAB_DIR}" pull --ff-only || true
  else
    git clone https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_DIR}"
  fi

  cd "${ISAACLAB_DIR}" && chmod +x isaaclab.sh
  yes | ./isaaclab.sh --install
  log_ok "Isaac Lab installed at ${ISAACLAB_DIR}"
}

############################################################
# 5. spatial_gym_core (editable) + its declared extras
#    Deps live in each extension's pyproject.toml — see
#    SpatialGym_IsaacLab/source/spatial_gym_core/pyproject.toml.
#    Figural/Environmental/RLTraining are installed on demand by the user.
############################################################
cmd_extras() {
  ensure_user "extras" || return 0
  _activate_env
  local repo_dir
  repo_dir="$(cd "$(dirname "$0")" && pwd)"
  log_info "Installing spatial_gym_core[api,assets] (editable)"
  "${ENV_PY}" -m pip install -q -e "${repo_dir}/SpatialGym_IsaacLab/source/spatial_gym_core[api,assets]"
  log_ok "spatial_gym_core installed (extras: api, assets)"
}

############################################################
# 6. Assets — delegates to SpatialGym_IsaacLab/assets/download.sh
############################################################
cmd_assets() {
  ensure_user "assets" || return 0
  _activate_env

  local download_sh
  download_sh="$(cd "$(dirname "$0")" && pwd)/SpatialGym_IsaacLab/assets/download.sh"
  log_info "Running ${download_sh}"
  bash "${download_sh}"
  log_ok "Assets prepared"
}

############################################################
# 7. flash-attn — prebuilt wheel (training only, not in `all`).
#    PyPI sdist requires nvcc + ~30 min build. See package-versions.md.
############################################################
cmd_flash_attn() {
  ensure_user "flash-attn" || return 0
  _activate_env
  if python -c "import flash_attn" 2>/dev/null; then
    log_ok "flash-attn already installed: $(python -c 'import flash_attn; print(flash_attn.__version__)')"
    return
  fi
  mkdir -p "${DOWNLOAD_DIR}"
  local wheel_path="${DOWNLOAD_DIR}/${FLASH_ATTN_WHEEL}"
  if [[ ! -f "${wheel_path}" ]]; then
    log_info "Downloading ${FLASH_ATTN_WHEEL}"
    local url="https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VER}/${FLASH_ATTN_WHEEL/+/%2B}"
    curl -L -o "${wheel_path}" "${url}"
  fi
  "${ENV_PY}" -m pip install --no-deps "${wheel_path}"
  log_ok "flash-attn ${FLASH_ATTN_VER} installed"
}

############################################################
# 8. Verify
############################################################
cmd_verify() {
  ensure_user "verify" || return 0
  _activate_env
  python -c "from importlib.metadata import version; print(f'Isaac Sim {version(\"isaacsim\")}')" && log_ok "Isaac Sim OK" || log_err "Isaac Sim import failed"
  python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}')" && log_ok "PyTorch OK" || log_err "PyTorch import failed"
  log_info "Activate with: conda activate ${CONDA_ENV}"
}

############################################################
# Main
############################################################
usage() { cat <<EOF
Usage: bash $0 <command>

Commands:
  install-conda  Install Miniconda
  binary         Install Isaac Sim binary
  isaacsim-pip   Conda env + Isaac Sim pip
  isaaclab       Install Isaac Lab
  extras         Install spatial_gym_core (editable) + its [api,assets] extras
  assets         Download & prepare figural assets
  flash-attn     Install flash-attn 2.8.3 prebuilt wheel (training only)
  verify         Verify imports
  all            Full setup (excludes flash-attn — run separately if training)
EOF
}

case "${1:-all}" in
  install-conda) cmd_install_conda ;;
  binary)        cmd_isaacsim_binary ;;
  isaacsim-pip)  cmd_isaacsim_pip ;;
  isaaclab)      cmd_isaaclab ;;
  extras)        cmd_extras ;;
  assets)        cmd_assets ;;
  flash-attn)    cmd_flash_attn ;;
  verify)        cmd_verify ;;
  all)
    cmd_install_conda
    cmd_isaacsim_binary
    cmd_isaacsim_pip
    cmd_isaaclab
    cmd_extras
    cmd_assets
    cmd_verify
    log_ok "All steps completed!" ;;
  -h|--help|help) usage ;;
  *) usage; exit 1 ;;
esac
