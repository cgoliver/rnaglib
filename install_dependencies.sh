#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ] || [ -z "${1:-}" ]; then
    echo "Error: Missing install path."
    echo "Usage: $0 <install_dir>"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$1"
INSTALL_DIR="$(cd "$1" && pwd)"

# Detect OS and user login shell config
OS=$(uname -s)
case "${SHELL:-}" in
    *zsh*)  SHELLRC="$HOME/.zshrc" ;;
    *bash*) SHELLRC="$HOME/.bashrc" ;;
    *)      SHELLRC="$HOME/.profile" ;;
esac

echo "Detected OS: $OS"
echo "Install dir: $INSTALL_DIR"
echo "Using shell config: $SHELLRC"

# Load compiler module on HPC Linux systems that provide Environment Modules
if [ "$OS" = "Linux" ] && command -v module &> /dev/null; then
    module load gcc/12 2>/dev/null || true
    if [ -d /usr/lib64 ]; then
        export LD_LIBRARY_PATH="/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi

# Set compiler flags based on OS
if [ "$OS" = "Darwin" ]; then
    # macOS - prefer Homebrew GCC for OpenMP support
    if command -v g++-15 &> /dev/null; then
        CXX=g++-15
        USE_OPENMP=1
    elif command -v g++-14 &> /dev/null; then
        CXX=g++-14
        USE_OPENMP=1
    elif command -v g++-13 &> /dev/null; then
        CXX=g++-13
        USE_OPENMP=1
    elif command -v g++-12 &> /dev/null; then
        CXX=g++-12
        USE_OPENMP=1
    else
        CXX=clang++
        USE_OPENMP=0
        echo "Warning: OpenMP not available. Using clang++ without OpenMP."
        echo "For better performance, install GCC via Homebrew: brew install gcc"
    fi
    LIB_FLAGS=""
else
    CXX=g++
    USE_OPENMP=1
    LIB_FLAGS=""
    if [ -d /usr/lib64 ] && [ -e /usr/lib64/libstdc++.so.6 ]; then
        LIB_FLAGS="-L/usr/lib64 -B/usr/lib64"
    fi
fi

echo "Using compiler: $CXX"

WORKDIR="$(mktemp -d)"
cleanup() {
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

append_path() {
    local bin_dir="$1"
    local export_cmd="export PATH=\"\$PATH:${bin_dir}\""
    touch "$SHELLRC"
    grep -qxF "$export_cmd" "$SHELLRC" || echo "$export_cmd" >> "$SHELLRC"
}

download_file() {
    local url="$1"
    if command -v wget &> /dev/null; then
        wget -q "$url"
    elif command -v curl &> /dev/null; then
        curl -fsSLO "$url"
    else
        echo "Error: neither wget nor curl is installed." >&2
        exit 1
    fi
}

#=============================================================================
# CD-HIT Install
#=============================================================================
echo ""
echo "Installing CD-HIT..."
CDHIT_DIR="$WORKDIR/cdhit"
mkdir -p "$CDHIT_DIR"
(
    cd "$CDHIT_DIR"
    download_file https://github.com/weizhongli/cdhit/releases/download/V4.8.1/cd-hit-v4.8.1-2019-0228.tar.gz
    tar -xzf cd-hit-v4.8.1-2019-0228.tar.gz
    cd cd-hit-v4.8.1-2019-0228

    # Patch for macOS without OpenMP
    if [ "$USE_OPENMP" -eq 0 ]; then
        echo "Patching CD-HIT to disable OpenMP..."
        find . \( -name "*.c++" -o -name "*.h" \) -print0 | while IFS= read -r -d '' file; do
            sed -i.bak 's/#include<omp.h>/\/\/#include<omp.h>/' "$file"
            sed -i.bak 's/#include <omp.h>/\/\/#include <omp.h>/' "$file"
            sed -i.bak 's/#pragma omp/\/\/#pragma omp/' "$file"
            sed -i.bak 's/omp_set_num_threads/\/\/omp_set_num_threads/' "$file"
            sed -i.bak 's/omp_get_thread_num()/0/' "$file"
        done
        sed -i.bak 's/-fopenmp//' Makefile
        sed -i.bak 's/LDFLAGS =/LDFLAGS = -Wno-unused-command-line-argument/' Makefile
    else
        sed -i.bak "s/^CC = g++/CC = $CXX/" Makefile
    fi

    # Disable zlib on macOS if headers are unavailable
    if [ "$OS" = "Darwin" ]; then
        if ! [ -f /usr/local/include/zlib.h ] && ! [ -f /opt/homebrew/include/zlib.h ]; then
            sed -i.bak "s/-DWITH_ZLIB//" Makefile
            echo "Warning: zlib not found, building without zlib support"
        fi
    fi

    make CC="$CXX"
    chmod u+x cd-hit
    mkdir -p "${INSTALL_DIR}/cd_hit"
    cp cd-hit "${INSTALL_DIR}/cd_hit/"
)
append_path "${INSTALL_DIR}/cd_hit"
echo "CD-HIT installed successfully"

#=============================================================================
# RNAalign Install (prefer vendored sources to avoid zhanggroup.org 403s)
#=============================================================================
echo ""
echo "Installing RNAalign..."
RNAALIGN_DIR="$WORKDIR/RNAalign"
mkdir -p "$RNAALIGN_DIR"
(
    if [ -f "${SCRIPT_DIR}/.github/vendor/RNAalign/RNAalign.cpp" ]; then
        cp -R "${SCRIPT_DIR}/.github/vendor/RNAalign/." "$RNAALIGN_DIR/"
        cd "$RNAALIGN_DIR"
    else
        cd "$RNAALIGN_DIR"
        download_file https://zhanggroup.org/RNA-align/bin/RNAalign.tar.bz2
        tar -xjf RNAalign.tar.bz2
        cd RNAalign
    fi

    # Replace Linux-only malloc.h with stdlib.h on macOS
    if [ "$OS" = "Darwin" ]; then
        find . \( -name "*.h" -o -name "*.cpp" \) -print0 | xargs -0 sed -i.bak 's/#include <malloc.h>/#include <stdlib.h>/'
    fi

    $CXX -O3 -ffast-math -o RNAalign RNAalign.cpp $LIB_FLAGS
    chmod u+x ./RNAalign
    mkdir -p "${INSTALL_DIR}/RNAalign"
    cp RNAalign "${INSTALL_DIR}/RNAalign/"
)
append_path "${INSTALL_DIR}/RNAalign"
echo "RNAalign installed successfully"

#=============================================================================
# US-Align Install (prefer vendored sources to avoid zhanggroup.org 403s)
#=============================================================================
echo ""
echo "Installing USalign..."
USALIGN_DIR="$WORKDIR/USalign"
mkdir -p "$USALIGN_DIR"
(
    if [ -f "${SCRIPT_DIR}/.github/vendor/USalign/USalign.cpp" ]; then
        cp -R "${SCRIPT_DIR}/.github/vendor/USalign/." "$USALIGN_DIR/"
    else
        cd "$USALIGN_DIR"
        download_file https://zhanggroup.org/US-align/bin/module/USalign.cpp
    fi
    cd "$USALIGN_DIR"

    if [ "$OS" = "Darwin" ]; then
        find . \( -name "*.h" -o -name "*.cpp" \) -print0 | xargs -0 sed -i.bak 's/#include <malloc.h>/#include <stdlib.h>/'
    fi

    $CXX -O3 -ffast-math -o USalign USalign.cpp $LIB_FLAGS
    chmod u+x ./USalign
    mkdir -p "${INSTALL_DIR}/USalign"
    cp USalign "${INSTALL_DIR}/USalign/"
)
append_path "${INSTALL_DIR}/USalign"
echo "USalign installed successfully"

#=============================================================================
# Finish
#=============================================================================
echo ""
echo "Installation complete! Tools installed to: $INSTALL_DIR"
echo "  - ${INSTALL_DIR}/cd_hit/cd-hit"
echo "  - ${INSTALL_DIR}/RNAalign/RNAalign"
echo "  - ${INSTALL_DIR}/USalign/USalign"
echo ""
echo "To use the tools in your current shell, run:"
echo "  source $SHELLRC"
if [ "$USE_OPENMP" -eq 0 ]; then
    echo "NOTE: CD-HIT was compiled without OpenMP (single-threaded)."
    echo "For better performance, install GCC via Homebrew (brew install gcc) and re-run."
fi
