#!/bin/bash
set -euo pipefail

# Download the prebuilt app from the latest GitHub release, so no developer tools are needed.
# Create a temporary workspace and remove it automatically when the script exits.
INSTALL_TMP=$(mktemp -d)
trap 'rm -rf "$INSTALL_TMP"' EXIT
# Fetch the zipped app attached to the newest release.
curl -fL https://github.com/AryaDesai/DriftCorrect/releases/latest/download/DriftCorrect.zip -o "$INSTALL_TMP/DriftCorrect.zip"
# Unpack the zip, which holds DriftCorrect.app at its top level.
ditto -xk "$INSTALL_TMP/DriftCorrect.zip" "$INSTALL_TMP"

# Install the app for the current user and open it.
# Create the per-user Applications directory if necessary.
mkdir -p "$HOME/Applications"
# Remove any earlier copy so files from an old version do not linger in the new one.
rm -rf "$HOME/Applications/DriftCorrect.app"
# Copy the downloaded application into the user's Applications folder.
ditto "$INSTALL_TMP/DriftCorrect.app" "$HOME/Applications/DriftCorrect.app"
echo "Installed. Launch DriftCorrect from your Applications folder."
# Launch the newly installed application.
open "$HOME/Applications/DriftCorrect.app"
