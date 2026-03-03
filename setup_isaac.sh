#!/usr/bin/env bash
# setup_isaac.sh — Isaac Sim / Lab setup (run as user; some steps auto-drop root)
#
# Installs (all under ~/):
#   - Miniconda            → ~/miniconda3/  (+ ToS acceptance for main & r channels)
#   - Conda env            → ~/miniconda3/envs/spatial_gym/   (python 3.11)
#   - PyTorch + torchvision → inside conda env (pip, cu128)
#   - Isaac Sim binary     → ~/isaacsim/   (+ post_install.sh)
#   - Isaac Sim pip pkg    → inside conda env (isaacsim[all,extscache])
#   - Isaac Lab            → ~/IsaacLab/   (git clone + ./isaaclab.sh --install)
#   - objaverse, hf_hub    → inside conda env
#
# Also sets:
#   - VK_ICD_FILENAMES     → conda env activate.d/vulkan_icd.sh
#                             (pins system NVIDIA ICD to prevent duplicate GPU)
#
# Log: ./setup_isaac.log
set -euo pipefail

############################################################
# Colors & logging
############################################################
LOG_FILE="$(pwd)/setup_isaac.log"
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
_log() { echo -e "$*" | tee -a "$LOG_FILE"; }
log_info()  { _log "${BLUE}[INFO]${NC} $*"; }
log_ok()    { _log "${GREEN}[ OK ]${NC} $*"; }
log_warn()  { _log "${YELLOW}[WARN]${NC} $*"; }
log_err()   { _log "${RED}[ERR ]${NC} $*"; }

############################################################
# Configuration
############################################################
ISAACSIM_VER="${ISAACSIM_VER:-5.1.0}"
PYTHON_VER="${PYTHON_VER:-3.11}"
TORCH_VER="${TORCH_VER:-2.7.0}"
TORCHVISION_VER="${TORCHVISION_VER:-0.22.0}"
CUDA_CHANNEL="${CUDA_CHANNEL:-cu128}"
CONDA_ENV="${CONDA_ENV:-spatial_gym}"

# Paths - will resolve depending on user context
_real_user="${SUDO_USER:-$(whoami)}"
_real_home="$(getent passwd "$_real_user" | cut -d: -f6)"
SCRIPT_PATH="$(readlink -f "$0")"

ISAACLAB_DIR="${ISAACLAB_DIR:-${_real_home}/IsaacLab}"
ISAACSIM_INSTALL_DIR="${ISAACSIM_INSTALL_DIR:-${_real_home}/isaacsim}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${_real_home}/Downloads}"
CONDA_INSTALL_DIR="${_real_home}/miniconda3"

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a

############################################################
# Helpers
############################################################
need_root() { [[ $EUID -eq 0 ]] || { log_err "Run as root: sudo bash $0"; exit 1; }; }

# Ensure a command runs as the real user (drops privileges if sudo)
ensure_user() {
  local cmd="$1"
  if [[ $EUID -eq 0 ]]; then
    if [[ -n "${SUDO_USER-}" ]]; then
      log_info "Dropping root privileges for '$cmd' (running as $_real_user)..."
      sudo -H -u "$_real_user" bash "$SCRIPT_PATH" "$cmd"
      return 1 # Signal: handled via subprocess, return from caller
    else
      log_warn "Running as root (no SUDO_USER). Home is $HOME."
    fi
  fi
  return 0 # Signal: proceed as current user
}

_load_conda() {
  # If conda is already a function, we are good
  if declare -f conda > /dev/null; then
    return
  fi

  # Try valid locations to load hook
  local d="${CONDA_INSTALL_DIR}"
  if [[ -f "${d}/bin/conda" ]]; then
    eval "$("${d}/bin/conda" shell.bash hook)" && return
  elif command -v conda > /dev/null; then
    eval "$(conda shell.bash hook)" && return
  fi

  log_err "Conda not found. Run: bash $0 install-conda"; exit 1
}

############################################################
# 1. Install Conda (Run as USER)
############################################################
cmd_install_conda() {
    ensure_user "install-conda" || return 0

    if command -v conda &>/dev/null; then
        log_ok "Conda already installed: $(conda --version)"; return
    fi
    
    # Check manual install location
    if [[ -f "${CONDA_INSTALL_DIR}/bin/conda" ]]; then
       log_ok "Conda found at ${CONDA_INSTALL_DIR}"; return
    fi

    log_info "Installing Miniconda to ${CONDA_INSTALL_DIR}"
    mkdir -p "${DOWNLOAD_DIR}"
    local installer="${DOWNLOAD_DIR}/miniconda.sh"
    wget -qO "${installer}" "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    bash "${installer}" -b -p "${CONDA_INSTALL_DIR}" && rm -f "${installer}"
    
    eval "$("${CONDA_INSTALL_DIR}/bin/conda" shell.bash hook)"
    conda init --all
    conda config --set auto_activate_base false
    
    # Accept ToS for main and r channels (requested fix)
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
    
    # Optional: configure channels if desired, but defaults are usually fine
    # conda config --add channels conda-forge
    # conda config --set channel_priority strict

    log_ok "Miniconda installed. Restart your shell or run: source ~/.bashrc"
}

############################################################
# 2. Isaac Sim binary (Run as USER)
############################################################
cmd_isaacsim_binary() {
  ensure_user "binary" || return 0

  local zip="isaac-sim-standalone-${ISAACSIM_VER}-linux-x86_64.zip"
  local url="https://download.isaacsim.omniverse.nvidia.com/${zip}"

  mkdir -p "${ISAACSIM_INSTALL_DIR}" "${DOWNLOAD_DIR}"

  if [[ -d "${ISAACSIM_INSTALL_DIR}/kit" ]]; then
    log_ok "Isaac Sim binary already installed at ${ISAACSIM_INSTALL_DIR}"; return
  fi

  log_info "Downloading Isaac Sim binary ${ISAACSIM_VER}"
  [[ -f "${DOWNLOAD_DIR}/${zip}" ]] || wget -q -P "${DOWNLOAD_DIR}" "${url}"

  log_info "Extracting to ${ISAACSIM_INSTALL_DIR}"
  unzip -qo "${DOWNLOAD_DIR}/${zip}" -d "${ISAACSIM_INSTALL_DIR}"

  # post_install.sh usually needs to run from its dir
  if [[ -f "${ISAACSIM_INSTALL_DIR}/post_install.sh" ]]; then
    chmod +x "${ISAACSIM_INSTALL_DIR}/post_install.sh"
    # It might need some dependencies, usually safe as user
    "${ISAACSIM_INSTALL_DIR}/post_install.sh"
  fi
  log_ok "Isaac Sim binary installed at ${ISAACSIM_INSTALL_DIR}"
}

############################################################
# 3. Isaac Sim pip (Run as USER)
############################################################
cmd_isaacsim_pip() {
  ensure_user "isaacsim-pip" || return 0

  _load_conda

  # Create conda env if it doesn't exist
  if conda env list | grep -qw "${CONDA_ENV}"; then
    log_ok "Conda env '${CONDA_ENV}' already exists, reusing"
  else
    log_info "Creating conda env '${CONDA_ENV}' (python ${PYTHON_VER})"
    conda create -y -n "${CONDA_ENV}" python="${PYTHON_VER}"
  fi

  conda activate "${CONDA_ENV}"
  pip install -q --upgrade pip

  log_info "Installing PyTorch ${TORCH_VER} (${CUDA_CHANNEL})"
  pip install -U "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}" \
    --index-url "https://download.pytorch.org/whl/${CUDA_CHANNEL}"

  log_info "Installing Isaac Sim ${ISAACSIM_VER} (pip)"
  pip install "isaacsim[all,extscache]==${ISAACSIM_VER}" \
    --extra-index-url https://pypi.nvidia.com
  log_ok "Isaac Sim ${ISAACSIM_VER} pip installed in env '${CONDA_ENV}'"

  # Pin Vulkan ICD to system driver's canonical path to prevent duplicate GPU in Isaac Sim
  # (pip install drops its own ICD; VK_ICD_FILENAMES overrides all discovery)
  local activate_d="${CONDA_INSTALL_DIR}/envs/${CONDA_ENV}/etc/conda/activate.d"
  mkdir -p "$activate_d"
  # Dynamically locate the system ICD: prefer /usr/share/vulkan/icd.d (default for .run installer),
  # fall back to /etc/vulkan/icd.d (legacy/override path).
  local icd_file
  icd_file="$(find /usr/share/vulkan/icd.d /etc/vulkan/icd.d -name '*nvidia*icd*.json' 2>/dev/null | head -1 || true)"
  if [[ -n "${icd_file}" ]]; then
    echo "export VK_ICD_FILENAMES=${icd_file}" > "$activate_d/vulkan_icd.sh"
    log_ok "VK_ICD_FILENAMES pinned to ${icd_file} in '${CONDA_ENV}' activation"
  else
    log_warn "System NVIDIA ICD not found under /usr/share/vulkan/icd.d or /etc/vulkan/icd.d; VK_ICD_FILENAMES not set"
  fi
}

############################################################
# 4. Isaac Lab (Run as USER)
############################################################
cmd_isaaclab() {
  ensure_user "isaaclab" || return 0

  _load_conda && conda activate "${CONDA_ENV}"
  log_info "Installing Isaac Lab into '${CONDA_ENV}'..."

  if [[ -d "${ISAACLAB_DIR}" ]]; then
    log_warn "Isaac Lab exists, pulling latest"
    git -C "${ISAACLAB_DIR}" pull --ff-only || true
  else
    git clone https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_DIR}"
  fi
  # install to current conda env
  cd "${ISAACLAB_DIR}" && chmod +x isaaclab.sh && { yes || true; } | ./isaaclab.sh --install
  log_ok "Isaac Lab installed at ${ISAACLAB_DIR}"
}

############################################################
# 5. Objaverse & HuggingFace Hub (Run as USER)
############################################################
cmd_extras() {
  ensure_user "extras" || return 0

  _load_conda && conda activate "${CONDA_ENV}"
  log_info "Installing objaverse & huggingface_hub"
  pip install -q -U objaverse huggingface_hub


  log_ok "objaverse & huggingface_hub installed"
}

############################################################
# 6. Verify Isaac stack (Run as USER)
############################################################
cmd_verify() {
  ensure_user "verify" || return 0

  _load_conda && conda activate "${CONDA_ENV}"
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
  install-conda  Install Miniconda (user)
  binary         Install Isaac Sim binary (user)
  isaacsim-pip   Conda env + Isaac Sim (user)
  isaaclab       Install Isaac Lab (user)
  extras         Install objaverse & huggingface_hub (user)
  verify         Verify Isaac Sim & PyTorch imports (user)
  all            Full setup (everything above in order)
EOF
}

case "${1:-all}" in
  install-conda) cmd_install_conda ;;
  binary)        cmd_isaacsim_binary ;;
  isaacsim-pip)  cmd_isaacsim_pip ;;
  isaaclab)      cmd_isaaclab ;;
  extras)        cmd_extras ;;
  verify)        cmd_verify ;;
  all)
    cmd_install_conda
    cmd_isaacsim_binary
    cmd_isaacsim_pip
    cmd_isaaclab
    cmd_extras
    cmd_verify
    log_ok "All steps completed!" ;;
  -h|--help|help) usage ;;
  *) usage; exit 1 ;;
esac
