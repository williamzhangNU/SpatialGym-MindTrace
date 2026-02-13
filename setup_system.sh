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
DRIVER_VERSION="${DRIVER_VERSION:-580.95.05}"    # full version for .run installer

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
# 2. NVIDIA driver via .run installer (Requires ROOT)
#    Per Omniverse docs: use .run installer, avoid PPA/apt
############################################################
cmd_driver() {
  need_root
  log_info "Kernel: $(uname -r)"

  # --- Skip if correct driver already installed ---
  if command -v nvidia-smi &>/dev/null; then
    local cur; cur="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
    [[ "${cur}" == "${DRIVER_MAJOR}."* ]] && { log_ok "Driver ${cur} matches ${DRIVER_MAJOR}.x"; return; }
    log_warn "Current ${cur} != target ${DRIVER_MAJOR}.x, upgrading"
  fi

  # --- Purge any existing apt-based NVIDIA packages ---
  log_info "Purging existing NVIDIA apt packages …"
  apt-get purge -y '^nvidia-.*' '^libnvidia-.*' '^cuda-.*' 2>/dev/null || true
  apt-get autoremove -y --purge 2>/dev/null || true

  # --- Blacklist nouveau ---
  printf 'blacklist nouveau\noptions nouveau modeset=0\n' > /etc/modprobe.d/blacklist-nouveau.conf
  update-initramfs -u 2>/dev/null || true

  # --- Install build dependencies for .run installer ---
  apt-get update -y
  apt-get install -y build-essential dkms pkg-config wget \
    "linux-headers-$(uname -r)"

  # --- Download .run installer ---
  local run_file="NVIDIA-Linux-x86_64-${DRIVER_VERSION}.run"
  local run_url="https://us.download.nvidia.com/XFree86/Linux-x86_64/${DRIVER_VERSION}/${run_file}"
  local run_path="/tmp/${run_file}"

  if [[ ! -f "${run_path}" ]]; then
    log_info "Downloading ${run_file} …"
    wget -q --show-progress -O "${run_path}" "${run_url}" \
      || { log_err "Failed to download ${run_url}"; exit 1; }
  else
    log_info "Using cached ${run_path}"
  fi
  chmod +x "${run_path}"

  # --- Run silent install ---
  log_info "Installing NVIDIA driver ${DRIVER_VERSION} (silent) …"
  "${run_path}" \
    --silent \
    --dkms \
    --no-questions \
    --no-backup \
    --ui=none \
    --no-cc-version-check \
    --install-libglvnd \
    || { log_err "NVIDIA .run installer failed"; exit 1; }

  rm -f "${run_path}"
  log_ok "NVIDIA driver ${DRIVER_VERSION} installed via .run"

  # Auto-fix duplicate Vulkan ICD after driver install
  cmd_fix_vulkan_icd

  # --- Check for nouveau still loaded ---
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
# 4. Fix duplicate Vulkan ICD & verify
############################################################
cmd_fix_vulkan_icd() {
  need_root
  local icd dirs=(/etc/vulkan/icd.d /usr/share/vulkan/icd.d
    /usr/local/share/vulkan/icd.d "/home/${_real_user}/.local/share/vulkan/icd.d")
  local found=()
  for icd in "${dirs[@]}"; do
    [[ -d "$icd" ]] && while IFS= read -r -d '' f; do found+=("$f"); done \
      < <(find "$icd" -maxdepth 1 -name '*nvidia*icd*.json' -print0 2>/dev/null)
  done
  if (( ${#found[@]} <= 1 )); then log_ok "No duplicate NVIDIA Vulkan ICD"; return; fi
  log_warn "Duplicate NVIDIA ICDs: ${found[*]}"
  local bak="/tmp/vulkan-icd-backup-$(date +%s)"; mkdir -p "$bak"
  for f in "${found[@]}"; do
    [[ "$f" == /etc/vulkan/icd.d/* ]] && continue   # keep .run installer's copy
    cp -a "$f" "$bak"/ && rm -f "$f" && log_warn "Removed $f (backed up)"
  done
  log_ok "ICD cleanup done (backup: $bak)"
}

cmd_verify_vulkan() {
  command -v vulkaninfo &>/dev/null || { sudo apt-get update -y && sudo apt-get install -y vulkan-tools; }
  vulkaninfo 2>/dev/null | grep -E 'deviceName|GPU id' | head -20
  log_ok "Vulkan verify done"
}

############################################################
# Main
############################################################
usage() { cat <<EOF
Usage: bash $0 <command>

Commands:
  anydesk          Install AnyDesk (root)
  driver           Install NVIDIA driver (root)
  verify-driver    Verify NVIDIA driver
  fix-vulkan-icd   Fix duplicate Vulkan ICD entries (root)
  verify-vulkan    Verify Vulkan GPU enumeration
  all              Install driver + anydesk + fix Vulkan ICD
EOF
}

case "${1:-all}" in
  anydesk)         cmd_anydesk ;;
  driver)          cmd_driver ;;
  verify-driver)   cmd_verify_driver ;;
  fix-vulkan-icd)  cmd_fix_vulkan_icd ;;
  verify-vulkan)   cmd_verify_vulkan ;;
  all)
    cmd_anydesk
    cmd_driver; cmd_verify_driver
    cmd_verify_vulkan
    log_ok "All steps completed!" ;;
  -h|--help|help) usage ;;
  *) usage; exit 1 ;;
esac
