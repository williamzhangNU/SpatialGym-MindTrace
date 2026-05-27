#!/usr/bin/env bash
# setup_display.sh — GPU-accelerated :0 + AnyDesk (run as root: sudo bash setup_display.sh)
#
# Installs (if needed):
#   - Xorg + LightDM + XFCE4  → only if no :0 display exists
#   - AnyDesk                  → via apt + systemd auto-start on DISPLAY=:0
#
# Steps:
#   1. Purge anydesk if in broken dpkg state (from a prior failed run)
#   2. Create GPU display :0 via LightDM + XFCE4 (if not running)
#   3. Install AnyDesk (after display exists so postinst succeeds)
#   4. Configure AnyDesk systemd override (DISPLAY=:0) + enable
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
log_info()  { echo -e "${BLUE}[INFO]${NC} $*"; }
log_ok()    { echo -e "${GREEN}[ OK ]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_err()   { echo -e "${RED}[ERR ]${NC} $*"; }

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a
_real_user="${SUDO_USER:-$(whoami)}"

[[ $EUID -eq 0 ]] || { log_err "Run as root: sudo bash $0"; exit 1; }

# Purge anydesk if in broken dpkg state (from a prior failed run)
if dpkg -s anydesk 2>/dev/null | grep -q 'Status:.*half'; then
  log_warn "Purging broken anydesk package"
  dpkg --purge --force-remove-reinstreq anydesk 2>/dev/null || true
fi

# Create GPU display :0 if not running
if [[ -e /tmp/.X11-unix/X0 ]]; then
  log_ok "Display :0 already exists"
else
  log_info "Creating GPU display :0 …"
  apt-get update -y
  apt-get install -y xserver-xorg lightdm lightdm-gtk-greeter xfce4 xfce4-terminal dbus-x11

  if command -v nvidia-xconfig &>/dev/null; then
    nvidia-xconfig --allow-empty-initial-configuration
  else
    log_warn "nvidia-xconfig not found; relying on Xorg auto-detection"
  fi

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

  systemctl stop lightdm gdm gdm3 sddm 2>/dev/null || true
  pkill -f 'Xvfb' 2>/dev/null || true
  pkill -x Xorg 2>/dev/null || true
  pkill -x X 2>/dev/null || true
  sleep 1
  rm -f /tmp/.X0-lock /tmp/.X11-unix/X0

  systemctl enable --now lightdm || { log_err "LightDM failed to start"; exit 1; }
  log_ok "GPU display :0 created (autologin=${_real_user})"
fi

# Install AnyDesk (display exists first so postinst succeeds)
if command -v anydesk &>/dev/null; then
  log_ok "AnyDesk already installed"
else
  log_info "Installing AnyDesk …"
  apt-get install -y wget gnupg ca-certificates
  wget -qO - https://keys.anydesk.com/repos/DEB-GPG-KEY \
    | gpg --dearmor -o /etc/apt/trusted.gpg.d/anydesk-archive-keyring.gpg
  echo "deb http://deb.anydesk.com/ all main" > /etc/apt/sources.list.d/anydesk-stable.list
  apt-get update -y && apt-get install -y anydesk
  log_ok "AnyDesk installed"
fi

# Ensure AnyDesk runs on :0
mkdir -p /etc/systemd/system/anydesk.service.d
cat > /etc/systemd/system/anydesk.service.d/display.conf <<EOF
[Service]
Environment="DISPLAY=:0"
EOF
systemctl daemon-reload
systemctl enable --now anydesk

log_ok "Done! AnyDesk running on GPU-accelerated :0"
