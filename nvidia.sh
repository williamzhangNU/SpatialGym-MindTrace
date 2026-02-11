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
# Configuration (edit these as needed)
############################################################
DRIVER_MAJOR="${DRIVER_MAJOR:-580}"
ISAACSIM_VER="${ISAACSIM_VER:-5.1.0}"
PYTHON_VER="${PYTHON_VER:-3.11}"
TORCH_VER="${TORCH_VER:-2.7.0}"
TORCHVISION_VER="${TORCHVISION_VER:-0.22.0}"
CUDA_CHANNEL="${CUDA_CHANNEL:-cu128}"
CONDA_ENV="${CONDA_ENV:-isaaclab}"
ISAACLAB_DIR="${ISAACLAB_DIR:-${HOME}/IsaacLab}"

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a

############################################################
# Helpers
############################################################
need_root() { [[ $EUID -eq 0 ]] || { log_err "Run as root: sudo bash $0"; exit 1; }; }

# Detect real user behind sudo
_real_user="${SUDO_USER:-$(whoami)}"
_real_home="$(eval echo ~"${_real_user}")"
run_as_user() { sudo -u "${_real_user}" -- "$@"; }

# Ensure conda is loaded in current shell
_load_conda() {
  command -v conda &>/dev/null && return
  local d="${_real_home}/miniconda3"
  [[ -f "${d}/bin/conda" ]] && eval "$("${d}/bin/conda" shell.bash hook)" && return
  log_err "Conda not found. Run: bash $0 conda"; exit 1
}

############################################################
# 1. AnyDesk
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
# 2. NVIDIA driver (apt, fully automatic)
############################################################
cmd_driver() {
  need_root
  log_info "Kernel: $(uname -r)"

  # Skip if target driver already loaded
  if command -v nvidia-smi &>/dev/null; then
    local cur; cur="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
    [[ "${cur}" == "${DRIVER_MAJOR}."* ]] && { log_ok "Driver ${cur} already matches ${DRIVER_MAJOR}.x"; return; }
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
    log_warn "Reboot required (nouveau still loaded). Re-run: sudo bash $0 post-driver"
    read -rp "Reboot now? [Y/n] " ans; [[ "${ans,,}" != "n" ]] && reboot
  fi
}

############################################################
# 3. Verify driver
############################################################
cmd_verify_driver() {
  command -v nvidia-smi &>/dev/null || { log_err "nvidia-smi not found"; exit 1; }
  nvidia-smi
  log_ok "nvidia-smi OK"
}

############################################################
# 4. Conda (Miniconda)
############################################################
cmd_conda() {
  if command -v conda &>/dev/null; then
    log_ok "Conda already installed: $(conda --version)"; return
  fi
  log_info "Installing Miniconda"
  local inst="/tmp/miniconda.sh"
  wget -qO "${inst}" "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
  bash "${inst}" -b -p "${_real_home}/miniconda3" && rm -f "${inst}"
  eval "$("${_real_home}/miniconda3/bin/conda" shell.bash hook)"
  conda init --all
  log_ok "Miniconda installed"
}

############################################################
# 5. Isaac Sim (pip into conda env)
############################################################
cmd_isaacsim() {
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

  log_info "Installing Isaac Sim ${ISAACSIM_VER}"
  pip install "isaacsim[all,extscache]==${ISAACSIM_VER}" \
    --extra-index-url https://pypi.nvidia.com
  log_ok "Isaac Sim ${ISAACSIM_VER} in env '${CONDA_ENV}'"
}

############################################################
# 6. Isaac Lab
############################################################
cmd_isaaclab() {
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
# 7. Verify Isaac stack
############################################################
cmd_verify_isaac() {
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

Commands:
  anydesk        Install AnyDesk
  driver         Install NVIDIA driver (requires root)
  verify-driver  Verify NVIDIA driver
  conda          Install Miniconda
  isaacsim       Conda env + Isaac Sim (pip)
  isaaclab       Install Isaac Lab
  verify-isaac   Verify Isaac Sim & PyTorch imports
  post-driver    After reboot: verify + isaacsim + isaaclab
  all            Full setup (everything above)
EOF
}

case "${1:-all}" in
  anydesk)       cmd_anydesk ;;
  driver)        cmd_driver ;;
  verify-driver) cmd_verify_driver ;;
  conda)         cmd_conda ;;
  isaacsim)      cmd_isaacsim ;;
  isaaclab)      cmd_isaaclab ;;
  verify-isaac)  cmd_verify_isaac ;;
  post-driver)
    cmd_verify_driver; cmd_conda; cmd_isaacsim; cmd_isaaclab; cmd_verify_isaac ;;
  all)
    cmd_anydesk; cmd_driver; cmd_verify_driver
    cmd_conda; cmd_isaacsim; cmd_isaaclab; cmd_verify_isaac
    log_ok "All steps completed!" ;;
  -h|--help|help) usage ;;
  *) usage; exit 1 ;;
esac