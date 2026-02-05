#!/bin/bash

# Fix cache permissions for Isaac Sim
# Run this script as root or with sudo to fix permissions for user account

echo "Fixing Isaac Sim cache directory permissions..."
echo ""

ISAAC_CACHE_DIR="/home/user/isaacsim/kit/cache"

if [ ! -d "$ISAAC_CACHE_DIR" ]; then
    echo "Cache directory not found: $ISAAC_CACHE_DIR"
    exit 1
fi

# Get the user who owns the display (or use 'user' as default)
DISPLAY_OWNER=$(who | grep ":0" | head -1 | awk '{print $1}')
if [ -z "$DISPLAY_OWNER" ]; then
    DISPLAY_OWNER="user"
fi

echo "Setting cache directory owner to: $DISPLAY_OWNER"
echo "Directory: $ISAAC_CACHE_DIR"
echo ""

# Fix ownership
if [ "$(id -u)" = "0" ]; then
    # Get the primary group of the user
    USER_GROUP=$(id -gn "$DISPLAY_OWNER")
    chown -R "$DISPLAY_OWNER:$USER_GROUP" "$ISAAC_CACHE_DIR"
    echo "✓ Changed ownership to $DISPLAY_OWNER:$USER_GROUP"
else
    echo "⚠️  Need root privileges. Run with sudo:"
    echo "   sudo $0"
    exit 1
fi

# Make sure directories are writable
chmod -R u+w "$ISAAC_CACHE_DIR"
echo "✓ Made directories writable"

echo ""
echo "Permissions fixed! You can now run Isaac Sim scripts as $DISPLAY_OWNER"

