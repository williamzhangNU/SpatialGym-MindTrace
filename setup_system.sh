#!/usr/bin/env bash
# setup_system.sh — NVIDIA driver + Vulkan setup (run as root: sudo bash setup_system.sh)
#
# Installs:
#   - NVIDIA driver        → via .run installer (/usr/bin/nvidia-smi)
#   - Vulkan loader        → libvulkan1 from LunarG SDK (Ubuntu 22.04's 1.3.204 is
#                             too old for 580.x drivers → ERROR_INCOMPATIBLE_DRIVER)
#
# Fixes:
#   - Duplicate Vulkan ICD → removes nvidia ICDs outside /usr/share/ and /etc/vulkan/
#
# Verifies:
#   - nvidia-smi           → driver loaded and GPU visible
#   - vulkaninfo           → Vulkan GPU enumeration
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
log_info()  { echo -e "${BLUE}[INFO]${NC} $*"; }
log_ok()    { echo -e "${GREEN}[ OK ]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_err()   { echo -e "${RED}[ERR ]${NC} $*"; }

DRIVER_MAJOR="${DRIVER_MAJOR:-580}"
DRIVER_VERSION="${DRIVER_VERSION:-580.95.05}"
VULKAN_SDK_VER="${VULKAN_SDK_VER:-1.4.304}"
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a

need_root() { [[ $EUID -eq 0 ]] || { log_err "Run as root: sudo bash $0"; exit 1; }; }

############################################################
# NVIDIA driver via .run installer
############################################################
cmd_driver() {
  need_root
  log_info "Kernel: $(uname -r)"

  if command -v nvidia-smi &>/dev/null; then
    local cur; cur="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
    [[ "${cur}" == "${DRIVER_MAJOR}."* ]] && { log_ok "Driver ${cur} matches ${DRIVER_MAJOR}.x"; return; }
    log_warn "Current ${cur} != target ${DRIVER_MAJOR}.x, upgrading"
  fi

  log_info "Purging existing NVIDIA apt packages …"
  apt-get purge -y '^nvidia-.*' '^libnvidia-.*' '^cuda-.*' 2>/dev/null || true
  apt-get autoremove -y --purge 2>/dev/null || true

  printf 'blacklist nouveau\noptions nouveau modeset=0\n' > /etc/modprobe.d/blacklist-nouveau.conf
  update-initramfs -u 2>/dev/null || true

  apt-get update -y
  apt-get install -y build-essential dkms pkg-config wget "linux-headers-$(uname -r)"

  local run_file="NVIDIA-Linux-x86_64-${DRIVER_VERSION}.run"
  local run_path="/tmp/${run_file}"

  if [[ ! -f "${run_path}" ]]; then
    log_info "Downloading ${run_file} …"
    wget -q --show-progress -O "${run_path}" \
      "https://us.download.nvidia.com/XFree86/Linux-x86_64/${DRIVER_VERSION}/${run_file}" \
      || { log_err "Download failed"; exit 1; }
  fi
  chmod +x "${run_path}"

  log_info "Installing NVIDIA driver ${DRIVER_VERSION} …"
  "${run_path}" --silent --dkms --no-questions --no-backup --ui=none \
    --no-cc-version-check --install-libglvnd \
    || { log_err "NVIDIA installer failed"; exit 1; }
  rm -f "${run_path}"
  log_ok "NVIDIA driver ${DRIVER_VERSION} installed"

  cmd_upgrade_vulkan
  cmd_fix_vulkan_icd

  if lsmod | grep -q nouveau; then
    log_warn "Reboot required (nouveau still loaded)"
  fi
}

############################################################
# Upgrade Vulkan loader (libvulkan1)
# Ubuntu 22.04 ships 1.3.204 which is too old for 580.x drivers.
# Pull a newer version from the LunarG Vulkan SDK repo.
############################################################
cmd_upgrade_vulkan() {
  need_root

  local cur_ver
  cur_ver="$(dpkg-query -W -f='${Version}' libvulkan1 2>/dev/null || echo "none")"
  log_info "Current libvulkan1 version: ${cur_ver}"

  # Add LunarG Vulkan SDK repo
  local codename
  codename="$(lsb_release -cs 2>/dev/null || echo jammy)"
  local keyring="/etc/apt/keyrings/lunarg-signing-key-pub.asc"
  local list="/etc/apt/sources.list.d/lunarg-vulkan.list"

  if [[ ! -f "${keyring}" ]]; then
    log_info "Adding LunarG Vulkan SDK repo (${VULKAN_SDK_VER}) …"
    mkdir -p /etc/apt/keyrings
    wget -qO "${keyring}" https://packages.lunarg.com/lunarg-signing-key-pub.asc
  fi

  echo "deb [signed-by=${keyring}] https://packages.lunarg.com/vulkan/${VULKAN_SDK_VER}/ ${codename} main" \
    > "${list}"

  apt-get update -y
  apt-get install -y libvulkan1 vulkan-tools
  log_ok "libvulkan1 upgraded to $(dpkg-query -W -f='${Version}' libvulkan1)"
}

############################################################
# Fix duplicate Vulkan ICD
############################################################
cmd_fix_vulkan_icd() {
  need_root
  local -a dupes
  mapfile -t dupes < <(
    find /usr /home /opt -name '*nvidia*icd*.json' 2>/dev/null \
      | grep -v '^/usr/share/vulkan/icd\.d/' \
      | grep -v '^/etc/vulkan/icd\.d/'
  )
  (( ${#dupes[@]} == 0 )) && { log_ok "No duplicate NVIDIA Vulkan ICD"; return; }
  log_warn "Removing duplicates: ${dupes[*]}"
  local bak="/tmp/vulkan-icd-backup-$(date +%s)"; mkdir -p "$bak"
  for f in "${dupes[@]}"; do cp -a "$f" "$bak"/ && rm -f "$f"; done
  log_ok "ICD deduped (backup: $bak)"
}

############################################################
# Verify
############################################################
cmd_verify_driver() {
  command -v nvidia-smi &>/dev/null || { log_err "nvidia-smi not found"; exit 1; }
  nvidia-smi
  log_ok "nvidia-smi OK"
}

cmd_verify_vulkan() {
  command -v vulkaninfo &>/dev/null || { sudo apt-get update -y && sudo apt-get install -y vulkan-tools; }
  vulkaninfo 2>/dev/null | grep -E 'deviceName|GPU id' | head -20
  log_ok "Vulkan verify done"
}

############################################################
# Main
############################################################
case "${1:-all}" in
  driver)            cmd_driver ;;
  upgrade-vulkan)    cmd_upgrade_vulkan ;;
  fix-vulkan-icd)    cmd_fix_vulkan_icd ;;
  verify-driver)     cmd_verify_driver ;;
  verify-vulkan)     cmd_verify_vulkan ;;
  all)
    cmd_driver; cmd_verify_driver; cmd_verify_vulkan
    log_ok "All steps completed!" ;;
  -h|--help|help)
    echo "Usage: sudo bash $0 {driver|upgrade-vulkan|fix-vulkan-icd|verify-driver|verify-vulkan|all}" ;;
  *) echo "Unknown: $1"; exit 1 ;;
esac
