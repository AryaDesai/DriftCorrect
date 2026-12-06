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

# Download FFmpeg, which the Convert button uses to read movies in other formats, such as an AVI from Fiji. FFmpeg is
# not part of the app. The installer fetches the same FFmpeg package that the Windows version installs from PyPI, the
# Python package index. The package version and its checksum come from uv.lock of the release that was just installed.
# Find the tag of the newest release, such as v1.1, from the address that the latest release redirects to.
TAG=$(curl -fsI -o /dev/null -w '%{redirect_url}' https://github.com/AryaDesai/DriftCorrect/releases/latest | sed 's#.*/tag/##')
# Find the line of the lockfile that names the package for macOS on this kind of processor, arm64 or x86_64.
LINE=$(curl -fsL "https://raw.githubusercontent.com/AryaDesai/DriftCorrect/$TAG/uv.lock" \
    | grep -o "url = \"[^\"]*/imageio_ffmpeg-[^\"]*-macosx_[0-9_]*_$(uname -m)\.whl\", hash = \"sha256:[0-9a-f]*\"")
# Take the address and the checksum out of that line.
WHEEL_URL=$(echo "$LINE" | sed 's/^url = "\([^"]*\)".*/\1/')
WHEEL_HASH=$(echo "$LINE" | sed 's/.*sha256:\([0-9a-f]*\)"$/\1/')
# Download the package and stop when its checksum differs from the lockfile, which means a broken or altered download.
curl -fL "$WHEEL_URL" -o "$INSTALL_TMP/ffmpeg.whl"
echo "$WHEEL_HASH  $INSTALL_TMP/ffmpeg.whl" | shasum -a 256 -c -
# The package is a zip file. Unpack only the FFmpeg program and copy it into the support folder of DriftCorrect.
unzip -q "$INSTALL_TMP/ffmpeg.whl" 'imageio_ffmpeg/binaries/ffmpeg-*' -d "$INSTALL_TMP/wheel"
FFMPEG_DIR="$HOME/Library/Application Support/DriftCorrect"
mkdir -p "$FFMPEG_DIR"
install -m 755 "$INSTALL_TMP"/wheel/imageio_ffmpeg/binaries/ffmpeg-* "$FFMPEG_DIR/ffmpeg"

# Install the Python version of DriftCorrect, which the app runs for the Region window. uv installs Python 3.12 and the
# packages that uv.lock pins into the support folder, so nothing outside it changes and no administrator access is
# needed. The installer of uv is told not to change the shell profile.
SUPPORT_DIR="$HOME/Library/Application Support/DriftCorrect"
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$SUPPORT_DIR/uv" UV_NO_MODIFY_PATH=1 sh
# Download the source of the release that was just installed, so the Python code matches the app, and replace any
# earlier copy.
curl -fL "https://github.com/AryaDesai/DriftCorrect/archive/refs/tags/$TAG.tar.gz" -o "$INSTALL_TMP/source.tar.gz"
rm -rf "$SUPPORT_DIR/python"
mkdir -p "$SUPPORT_DIR/python"
tar -xzf "$INSTALL_TMP/source.tar.gz" -C "$SUPPORT_DIR/python" --strip-components 1
# Create the Python environment in python/.venv with exactly the locked packages. uv uses only a Python that it installs
# itself in the support folder, so removing another Python from the Mac later cannot break the environment.
UV_PYTHON_INSTALL_DIR="$SUPPORT_DIR/uv/python" UV_PYTHON_PREFERENCE=only-managed \
    "$SUPPORT_DIR/uv/uv" sync --locked --project "$SUPPORT_DIR/python"

echo "Installed. Launch DriftCorrect from your Applications folder."
# Launch the newly installed application.
open "$HOME/Applications/DriftCorrect.app"
