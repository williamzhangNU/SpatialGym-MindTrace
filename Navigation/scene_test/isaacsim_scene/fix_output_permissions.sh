#!/bin/bash

# Fix permissions for output directory
# This ensures the output directory is writable by the current user

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="$SCRIPT_DIR/output"

echo "Fixing permissions for output directory..."
echo "Directory: $OUTPUT_DIR"

# Get the current user (not root if running with sudo)
CURRENT_USER=${SUDO_USER:-$USER}
CURRENT_GROUP=$(id -gn $CURRENT_USER)

if [ "$CURRENT_USER" = "root" ] || [ -z "$CURRENT_USER" ]; then
    # If running as root or user not set, try to get the actual user
    if [ -n "$SUDO_USER" ]; then
        CURRENT_USER=$SUDO_USER
        CURRENT_GROUP=$(id -gn $SUDO_USER)
    else
        CURRENT_USER="user"
        CURRENT_GROUP="users"
    fi
fi

echo "Setting ownership to: $CURRENT_USER:$CURRENT_GROUP"

# Create directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

# Fix ownership and permissions
if [ -w "$OUTPUT_DIR" ]; then
    chown -R $CURRENT_USER:$CURRENT_GROUP "$OUTPUT_DIR" 2>/dev/null || sudo chown -R $CURRENT_USER:$CURRENT_GROUP "$OUTPUT_DIR"
    chmod -R 755 "$OUTPUT_DIR" 2>/dev/null || sudo chmod -R 755 "$OUTPUT_DIR"
    echo "✓ Permissions fixed!"
else
    echo "⚠ Cannot write to $OUTPUT_DIR, trying with sudo..."
    sudo chown -R $CURRENT_USER:$CURRENT_GROUP "$OUTPUT_DIR"
    sudo chmod -R 755 "$OUTPUT_DIR"
    echo "✓ Permissions fixed with sudo!"
fi

# Verify
if [ -w "$OUTPUT_DIR/previews" ] 2>/dev/null || [ -w "$OUTPUT_DIR" ] 2>/dev/null; then
    echo "✓ Verification: Output directory is writable"
else
    echo "✗ Warning: Output directory may still not be writable"
    ls -ld "$OUTPUT_DIR"
fi

