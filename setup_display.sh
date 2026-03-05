#!/usr/bin/env bash
# setup_display.sh — Ensure GPU-accelerated :0 + AnyDesk (run as root: sudo bash setup_display.sh)
#
# Installs (if needed):
#   - AnyDesk              → via apt + systemd auto-start on DISPLAY=:0
#   - Xorg + LightDM       → only if no GPU-accelerated :0 exists
#   - XFCE4 desktop        → lightweight desktop for remote access
#
# Logic:
#   1. Fix any broken anydesk dpkg state (from a prior failed run)
#   2. If GPU :0 already exists → skip display creation
#      If not                   → install Xorg + LightDM + XFCE4, create :0
#   3. Install AnyDesk (after display exists, so postinst succeeds)
#   4. Configure AnyDesk systemd override (DISPLAY=:0) + enable + restart
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
log_info()  { echo -e "${BLUE}[INFO]${NC} $*"; }
log_ok()    { echo -e "${GREEN}[ OK ]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_err()   { echo -e "${RED}[ERR ]${NC} $*"; }

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a
_real_user="${SUDO_USER:-$(whoami)}"

need_root() { [[ $EUID -eq 0 ]] || { log_err "Run as root: sudo bash $0"; exit 1; }; }

############################################################
# Check if :0 exists with GPU support
############################################################
has_gpu_display() {
  # Display :0 must be running and have NVIDIA GPU
  [[ -e /tmp/.X11-unix/X0 ]] || return 1
  DISPLAY=:0 nvidia-smi &>/dev/null || return 1
  return 0
}

############################################################
# Install AnyDesk
############################################################
install_anydesk() {
  command -v anydesk &>/dev/null && { log_ok "AnyDesk already installed"; return; }
  log_info "Installing AnyDesk …"
  apt-get update -y && apt-get install -y wget gnupg ca-certificates
  wget -qO - https://keys.anydesk.com/repos/DEB-GPG-KEY \
    | gpg --dearmor -o /etc/apt/trusted.gpg.d/anydesk-archive-keyring.gpg
  echo "deb http://deb.anydesk.com/ all main" > /etc/apt/sources.list.d/anydesk-stable.list
  apt-get update -y && apt-get install -y anydesk
  log_ok "AnyDesk installed"
}

# Clear broken anydesk dpkg state so apt-get works for other packages.
# The postinst fails because it tries to start the service before a display exists.
# We replace it with a no-op, let dpkg mark the package configured, then restore it.
fix_broken_anydesk() {
  dpkg -s anydesk 2>/dev/null | grep -q 'Status:.*half' || return 0
  log_warn "anydesk is in a broken dpkg state, neutralizing postinst …"
  local postinst="/var/lib/dpkg/info/anydesk.postinst"
  if [[ -f "$postinst" ]]; then
    cp "$postinst" "${postinst}.bak"
    printf '#!/bin/sh\nexit 0\n' > "$postinst"
    chmod 755 "$postinst"
  fi
  dpkg --configure anydesk
  # Restore original postinst for future upgrades
  [[ -f "${postinst}.bak" ]] && mv "${postinst}.bak" "$postinst"
  log_ok "anydesk package state cleared"
}

############################################################
# Create GPU :0 via LightDM + Xorg
############################################################
create_gpu_display() {
  log_info "Installing Xorg + LightDM + XFCE4 …"
  apt-get update -y
  apt-get install -y xserver-xorg lightdm lightdm-gtk-greeter xfce4 xfce4-terminal dbus-x11

  nvidia-xconfig --allow-empty-initial-configuration

  mkdir -p /etc/lightdm
  cat > /etc/lightdm/lightdm.conf <<EOF
[LightDM]
logind-check-graphical=false

[Seat:*]
xserver-display-number=0
autologin-user=${_real_user}
autologin-session=xfce
user-session=xfce
EOF

  groupadd -f autologin
  usermod -aG autologin "${_real_user}"

  # Kill anything holding :0
  systemctl stop lightdm gdm gdm3 sddm 2>/dev/null || true
  pkill -f 'Xvfb' 2>/dev/null || true
  pkill -x Xorg 2>/dev/null || true
  pkill -x X 2>/dev/null || true
  sleep 1
  rm -f /tmp/.X0-lock /tmp/.X11-unix/X0

  systemctl enable --now lightdm || { log_err "LightDM failed to start"; exit 1; }
  log_ok "GPU display :0 created (LightDM + XFCE4, autologin=${_real_user})"
}

############################################################
# Ensure AnyDesk auto-starts on :0 via systemd
############################################################
start_anydesk_on_display() {
  # Systemd override: force DISPLAY=:0 for the anydesk service
  mkdir -p /etc/systemd/system/anydesk.service.d
  cat > /etc/systemd/system/anydesk.service.d/display.conf <<EOF
[Service]
Environment="DISPLAY=:0"
EOF
  systemctl daemon-reload
  systemctl enable anydesk
  systemctl restart anydesk
  log_ok "AnyDesk enabled (systemd) and running on DISPLAY=:0"
}

############################################################
# Main
############################################################
need_root

# Fix broken anydesk state from a prior failed run (if any)
fix_broken_anydesk

# Ensure GPU display :0 exists BEFORE installing AnyDesk,
# so anydesk's postinst can start its service successfully.
if has_gpu_display; then
  log_ok "GPU display :0 already exists"
else
  log_info "No GPU display :0 found, creating one …"
  create_gpu_display
fi

install_anydesk
start_anydesk_on_display
log_ok "Done! AnyDesk is operating on GPU-accelerated :0"
