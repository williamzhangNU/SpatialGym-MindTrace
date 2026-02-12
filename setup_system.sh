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

# Paths - will resolve depending on user context
_real_user="${SUDO_USER:-$(whoami)}"
SCRIPT_PATH="$(readlink -f "$0")"

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a

############################################################
# Helpers
############################################################
need_root() { [[ $EUID -eq 0 ]] || { log_err "Run as root: sudo bash $0"; exit 1; }; }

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
# 2. NVIDIA driver (Requires ROOT)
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
# 3. Verify driver (Run as USER or ROOT)
############################################################
cmd_verify_driver() {
  command -v nvidia-smi &>/dev/null || { log_err "nvidia-smi not found"; exit 1; }
  nvidia-smi
  log_ok "nvidia-smi OK"
}

############################################################
# Main
############################################################
usage() { cat <<EOF
Usage: bash $0 <command>

Commands:
  anydesk        Install AnyDesk (root)
  driver         Install NVIDIA driver (root)
  verify-driver  Verify NVIDIA driver
  all            Install driver + anydesk
EOF
}

case "${1:-all}" in
  anydesk)       cmd_anydesk ;;
  driver)        cmd_driver ;;
  verify-driver) cmd_verify_driver ;;
  all)
    cmd_anydesk
    cmd_driver; cmd_verify_driver
    log_ok "All steps completed!" ;;
  -h|--help|help) usage ;;
  *) usage; exit 1 ;;
esac