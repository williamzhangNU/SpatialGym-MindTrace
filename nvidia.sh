#!/usr/bin/env bash
set -euo pipefail

############################################################
# Colors & logging
############################################################
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
log_info()  { echo -e "${BLUE}[INFO]${NC} $*"; }
log_ok()    { echo -e "${GREEN}[ OK ]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_err()   { echo -e "${RED}[ERR ]${NC} $*"; }

############################################################
# Configuration
############################################################
DRIVER_MAJOR="${DRIVER_MAJOR:-580}"
ISAACSIM_VER="${ISAACSIM_VER:-5.1.0}"
PYTHON_VER="${PYTHON_VER:-3.11}"
TORCH_VER="${TORCH_VER:-2.7.0}"
TORCHVISION_VER="${TORCHVISION_VER:-0.22.0}"
CUDA_CHANNEL="${CUDA_CHANNEL:-cu128}"
CONDA_ENV="${CONDA_ENV:-isaaclab}"

# Paths - will resolve depending on user context
_real_user="${SUDO_USER:-$(whoami)}"
_real_home="$(getent passwd "$_real_user" | cut -d: -f6)"
SCRIPT_PATH="$(readlink -f "$0")"

ISAACLAB_DIR="${ISAACLAB_DIR:-${_real_home}/IsaacLab}"
ISAACSIM_INSTALL_DIR="${ISAACSIM_INSTALL_DIR:-${_real_home}/isaacsim}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${_real_home}/Downloads}"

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
  command -v conda &>/dev/null && return
  local d="${_real_home}/miniconda3"
  [[ -f "${d}/bin/conda" ]] && eval "$("${d}/bin/conda" shell.bash hook)" && return
  log_err "Conda not found. Run: bash install_conda.sh"; exit 1
}

############################################################
# 1. AnyDesk (Requires ROOT)
############################################################
cmd_anydesk() {
  need_root
  command -v anydesk &>/dev/null && { log_ok "AnyDesk already installed"; return; }
  apt-get update -y && apt-get install -y wget gnupg ca-certificates
  wget -qO - https://keys.anydesk.com/repos/DEB-GPG-KEY \
    | gpg --dearmor -o /etc/apt/trusted.gpg.d/anydesk-archive-keyring.gpg
  echo "deb http://deb.anydesk.com/ all main" > /etc/apt/sources.list.d/anydesk-stable.list
  apt-get update -y && apt-get install -y anydesk
  log_ok "AnyDesk installed"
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
# 3. NVIDIA driver (Requires ROOT)
############################################################
cmd_driver() {
  need_root
  log_info "Kernel: $(uname -r)"

  if command -v nvidia-smi &>/dev/null; then
    local cur; cur="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
    [[ "${cur}" == "${DRIVER_MAJOR}."* ]] && { log_ok "Driver ${cur} matches ${DRIVER_MAJOR}.x"; return; }
    log_warn "Current ${cur} != target ${DRIVER_MAJOR}.x, upgrading"
  fi

  apt-get purge -y '^nvidia-.*' '^libnvidia-.*' '^cuda-.*' 2>/dev/null || true
  apt-get autoremove -y --purge 2>/dev/null || true

  printf 'blacklist nouveau\noptions nouveau modeset=0\n' > /etc/modprobe.d/blacklist-nouveau.conf
  update-initramfs -u 2>/dev/null || true

  apt-get install -y software-properties-common
  add-apt-repository -y ppa:graphics-drivers/ppa 2>/dev/null || true

  local kr="cuda-keyring_1.1-1_all.deb"
  local os_ver; os_ver="$(lsb_release -rs | tr -d '.')"
  wget -qO "/tmp/${kr}" \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${os_ver}/x86_64/${kr}" 2>/dev/null \
    && dpkg -i "/tmp/${kr}" 2>/dev/null || true
  rm -f "/tmp/${kr}"

  apt-get update -y
  apt-get install -y build-essential dkms pkg-config "linux-headers-$(uname -r)"
  apt-get install -y "nvidia-driver-${DRIVER_MAJOR}" || {
    log_warn "nvidia-driver-${DRIVER_MAJOR} not found, trying ubuntu-drivers"
    apt-get install -y ubuntu-drivers-common && ubuntu-drivers install || { log_err "Driver install failed"; exit 1; }
  }
  log_ok "NVIDIA driver installed"

  if lsmod | grep -q nouveau; then
    log_warn "Reboot required (nouveau still loaded). Re-run after reboot: sudo bash $0 post-driver"
  fi
}

############################################################
# 4. Verify driver (Run as USER or ROOT)
############################################################
cmd_verify_driver() {
  command -v nvidia-smi &>/dev/null || { log_err "nvidia-smi not found"; exit 1; }
  nvidia-smi
  log_ok "nvidia-smi OK"
}

############################################################
# 5. Isaac Sim pip (Run as USER)
############################################################
cmd_isaacsim_pip() {
  ensure_user "isaacsim-pip" || return 0

  _load_conda
  if conda env list | grep -qw "${CONDA_ENV}"; then
    log_warn "Env '${CONDA_ENV}' exists, reusing"
  else
    log_info "Creating env '${CONDA_ENV}' (python ${PYTHON_VER})"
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
  log_ok "Isaac Sim ${ISAACSIM_VER} pip in env '${CONDA_ENV}'"
}

############################################################
# 6. Isaac Lab (Run as USER)
############################################################
cmd_isaaclab() {
  ensure_user "isaaclab" || return 0

  _load_conda && conda activate "${CONDA_ENV}"
  if [[ -d "${ISAACLAB_DIR}" ]]; then
    log_warn "Isaac Lab exists, pulling latest"
    git -C "${ISAACLAB_DIR}" pull --ff-only || true
  else
    git clone https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_DIR}"
  fi
  cd "${ISAACLAB_DIR}" && chmod +x isaaclab.sh && ./isaaclab.sh --install
  log_ok "Isaac Lab installed at ${ISAACLAB_DIR}"
}

############################################################
# 7. Objaverse & HuggingFace Hub (Run as USER)
############################################################
cmd_extras() {
  ensure_user "extras" || return 0

  _load_conda && conda activate "${CONDA_ENV}"
  log_info "Installing objaverse & huggingface_hub"
  pip install -q -U objaverse huggingface_hub

  # Also install into binary Isaac Sim python if available
  local bin_pip="${ISAACSIM_INSTALL_DIR}/kit/python/bin/python3"
  if [[ -x "${bin_pip}" ]]; then
    "${bin_pip}" -m pip install -q -U objaverse huggingface_hub
  fi
  log_ok "objaverse & huggingface_hub installed"
}

############################################################
# 8. Verify Isaac stack (Run as USER)
############################################################
cmd_verify() {
  ensure_user "verify" || return 0

  _load_conda && conda activate "${CONDA_ENV}"
  python -c "import isaacsim; print(f'Isaac Sim {isaacsim.__version__}')" && log_ok "Isaac Sim OK" || log_err "Isaac Sim import failed"
  python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}')" && log_ok "PyTorch OK" || log_err "PyTorch import failed"
  log_info "Activate with: conda activate ${CONDA_ENV}"
}

############################################################
# Main
############################################################
usage() { cat <<EOF
Usage: bash $0 <command>

Commands runs as user (dropping root privileges if needed) except driver/anydesk.

Commands:
  anydesk        Install AnyDesk (root)
  binary         Install Isaac Sim binary (user)
  driver         Install NVIDIA driver (root)
  verify-driver  Verify NVIDIA driver
  isaacsim-pip   Conda env + Isaac Sim (user)
  isaaclab       Install Isaac Lab (user)
  extras         Install objaverse & huggingface_hub (user)
  verify         Verify Isaac Sim & PyTorch imports (user)
  post-driver    After reboot: verify + binary + pip + lab + extras + verify
  all            Full setup (everything above in order)
EOF
}

case "${1:-all}" in
  anydesk)       cmd_anydesk ;;
  binary)        cmd_isaacsim_binary ;;
  driver)        cmd_driver ;;
  verify-driver) cmd_verify_driver ;;
  isaacsim-pip)  cmd_isaacsim_pip ;;
  isaaclab)      cmd_isaaclab ;;
  extras)        cmd_extras ;;
  verify)        cmd_verify ;;
  post-driver)
    cmd_verify_driver; cmd_isaacsim_binary; cmd_isaacsim_pip; cmd_isaaclab; cmd_extras; cmd_verify ;;
  all)
    cmd_anydesk
    cmd_isaacsim_binary
    cmd_driver; cmd_verify_driver
    cmd_isaacsim_pip
    cmd_isaaclab
    cmd_extras
    cmd_verify
    log_ok "All steps completed!" ;;
  -h|--help|help) usage ;;
  *) usage; exit 1 ;;
esac