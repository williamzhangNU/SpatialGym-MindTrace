#!/bin/bash

# Check GUI setup for Isaac Sim
echo "Checking GUI/Display setup..."
echo ""

# Check DISPLAY
echo "DISPLAY: ${DISPLAY:-NOT SET}"
if [ -z "$DISPLAY" ]; then
    echo "⚠️  DISPLAY is not set. Trying to detect..."
    if [ -e /tmp/.X11-unix/X0 ]; then
        export DISPLAY=:0
        echo "✓ Setting DISPLAY=:0"
    else
        echo "✗ Could not detect X server"
    fi
fi

# Check X server sockets
echo ""
echo "X Server sockets:"
ls -la /tmp/.X11-unix/ 2>/dev/null | grep "X[0-9]" || echo "None found"

# Check if xauth/xhost allows connections
echo ""
echo "X11 access check:"
xhost 2>&1 | head -3 || echo "xhost command failed"

echo ""
echo "Users logged in:"
who

echo ""
echo "Current user: $(whoami)"
echo "Current terminal: $TERM"
echo "SSH connection: ${SSH_CONNECTION:-Not SSH}"

echo ""
echo "=========================================="
echo "SOLUTION:"
echo "=========================================="
if [ "$(whoami)" = "root" ]; then
    DISPLAY_OWNER=$(who | grep ":0" | head -1 | awk '{print $1}')
    if [ -n "$DISPLAY_OWNER" ]; then
        echo "⚠️  You are running as ROOT, but DISPLAY is owned by: $DISPLAY_OWNER"
        echo ""
        echo "Option 1 (Recommended): Switch to the display owner:"
        echo "   su - $DISPLAY_OWNER"
        echo "   export DISPLAY=:0"
        echo "   cd /home/user/jingwen/SpatialGym/Navigation/scene_test/isaacsim_scene"
        echo "   ./run_step2_test.sh"
        echo ""
        echo "Option 2: Allow root to access display (run as $DISPLAY_OWNER):"
        echo "   su - $DISPLAY_OWNER"
        echo "   xhost +SI:localuser:root"
        echo "   exit"
        echo "   # Then run scripts as root"
        echo ""
    fi
fi
echo "Option 3: Run from remote desktop session (AnyDesk/TeamViewer)"
echo "   instead of SSH terminal - this ensures proper GUI access."
