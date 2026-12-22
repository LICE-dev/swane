#!/usr/bin/env bash
# SWANe installer for Linux and macOS.
#
# Builds a working SWANe environment: the conda the user chooses (an
# installed one or a new Miniforge), a Python 3.12 "swane-env" in the
# directory the user chooses, graphviz, TensorFlow on macOS Intel,
# "pip install swane" (then a newer SciPy on macOS), an optional minimal FSL, the Linux system packages
# 3D Slicer needs and a "swane" launcher in ~/.local/bin.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/LICE-dev/swane/main/installer/install_swane.sh | bash
#   bash install_swane.sh [options]        (see --help)
#
# The file is a library of functions plus a main that runs only when the file
# is executed (directly or from a pipe), never when it is sourced: the test
# suite sources it and drives each function against stub executables.
#
# Requires bash >= 3.2 (macOS /bin/bash): no associative arrays, no ${var,,},
# no mapfile.

set -euo pipefail

INSTALLER_URL="https://raw.githubusercontent.com/LICE-dev/swane/main/installer/install_swane.sh"
MINIFORGE_RELEASES_URL="https://github.com/conda-forge/miniforge/releases"
# The Miniforge release installed when no conda is found, pinned with the
# SHA-256 of its four installers (miniforge_sha256). To bump it, update
# MINIFORGE_VERSION and the four hashes together, from that release's
# .sha256 files.
MINIFORGE_VERSION="26.7.2-0"

# The fsl-metal package (Metal GPU ports of FSL tools for Apple Silicon, by
# Chris Rorden: https://github.com/neurolabusc/fsl-metal) offered on macOS
# arm64, pinned like Miniforge: the release tag that holds the asset, the
# package version in its file name, its SHA-256 and the Apple team ID of its
# Developer ID Installer signature. To bump it, update the version, the tag
# and the hash together (from the release page) and rerun the installer CI.
FSL_METAL_RELEASES_URL="https://github.com/neurolabusc/fsl-metal/releases"
FSL_METAL_RELEASE_TAG="0.9.20260227"
FSL_METAL_VERSION="1.0.20260423"
FSL_METAL_SHA256="31f6d44e489e3e955af0274f340785fa2315eabfb17efd65c7c9ed6e4e05bb90"
FSL_METAL_TEAM_ID="68BQDQS28R"
# The oldest macOS the package supports (its Distribution file).
FSL_METAL_MIN_MACOS="14.0"

# The PATH the installer started with, before any conda activation: later
# steps check it for a system "dot" and for ~/.local/bin.
# shellcheck disable=SC2034 # read by the later steps and by the test suite
ORIGINAL_PATH="${PATH:-}"

# Newline-separated list of warnings, repeated in the final summary
# (a string, not an array, for bash 3.2 and "set -u").
SUMMARY_WARNINGS=""

# Options. Defaults keep values from the environment so the test suite can set
# them; main resets them before parsing the command line.
ASSUME_YES="${ASSUME_YES:-0}"
ACCEPT_FSL_LICENSE="${ACCEPT_FSL_LICENSE:-0}"
NO_FSL="${NO_FSL:-0}"
# --fsl-metal, --no-fsl-metal, --remove-fsl-metal (macOS arm64 only).
FSL_METAL="${FSL_METAL:-0}"
NO_FSL_METAL="${NO_FSL_METAL:-0}"
REMOVE_FSL_METAL="${REMOVE_FSL_METAL:-0}"
SWANE_SPEC="${SWANE_SPEC:-swane}"
MINIFORGE_PREFIX="${MINIFORGE_PREFIX:-$HOME/miniforge3}"
# 1 when --miniforge-prefix was given: Miniforge is chosen without asking.
MINIFORGE_PREFIX_SET="${MINIFORGE_PREFIX_SET:-0}"
# The conda root given with --conda-root (empty: choose_conda asks).
CONDA_ROOT_OPTION="${CONDA_ROOT_OPTION:-}"
# Directory that holds the swane-env and swane-fsl environments
# (INSTALL_DIR/swane-env, INSTALL_DIR/swane-fsl). Set by --install-dir or by
# choose_install_dir; empty only before that choice (functions called on
# their own then fall back to conda's own environments directory).
SWANE_INSTALL_DIR="${SWANE_INSTALL_DIR:-}"

# System-wide conda roots probed after the user's own (space-separated;
# overridable so tests never see the machine's real conda).
SWANE_SYSTEM_CONDA_ROOTS="${SWANE_SYSTEM_CONDA_ROOTS-/opt/conda}"

# WSL2 DirectX paravirtualization device probed when writing the launcher
# (overridable so tests never see the host's /dev/dxg).
SWANE_DXG_DEVICE="${SWANE_DXG_DEVICE-/dev/dxg}"

# Terminal the prompts read from. Under "curl ... | bash" stdin is the script
# itself, so prompts must never read stdin. Overridable for tests.
SWANE_TTY="${SWANE_TTY:-/dev/tty}"
# Set once file descriptor 7 is open on SWANE_TTY: it stays open so
# consecutive prompts read consecutive lines.
TTY_OPEN=0

# ---------------------------------------------------------------------------
# Logging (stderr only: stdout carries function results)
# ---------------------------------------------------------------------------

log_info() {
    printf '==> %s\n' "$*" >&2
}

log_warn() {
    printf 'WARNING: %s\n' "$*" >&2
    if [ -n "$SUMMARY_WARNINGS" ]; then
        SUMMARY_WARNINGS="$SUMMARY_WARNINGS
$*"
    else
        SUMMARY_WARNINGS="$*"
    fi
}

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

have_command() {
    command -v "$1" >/dev/null 2>&1
}

# ---------------------------------------------------------------------------
# Prompts (always from the terminal, never from stdin)
# ---------------------------------------------------------------------------

# open_tty: open SWANE_TTY on descriptor 7 once; return 1 if it cannot be opened
# (no controlling terminal, e.g. CI or a detached session).
open_tty() {
    if [ "$TTY_OPEN" = "1" ]; then
        return 0
    fi
    # Probe in a subshell first: a failed "exec" redirection must not be
    # able to end the installer.
    if ! (exec 7<"$SWANE_TTY") 2>/dev/null; then
        return 1
    fi
    exec 7<"$SWANE_TTY"
    TTY_OPEN=1
}

# read_tty VAR PROMPT: show PROMPT on stderr and read one line from the
# terminal into VAR (leading/trailing blanks stripped). Return 1 if no
# terminal is available, 2 at end of input with nothing read (VAR empty).
# Do not call it inside $(...): the terminal descriptor must stay open in the
# installer's own shell.
read_tty() {
    local __read_tty_var="$1" __read_tty_prompt="$2" __read_tty_line=""
    open_tty || return 1
    printf '%s' "$__read_tty_prompt" >&2
    if ! read -r __read_tty_line <&7; then
        # End of input: keep a partial last line, otherwise report it.
        printf '\n' >&2
        if [ -z "$__read_tty_line" ]; then
            printf -v "$__read_tty_var" '%s' ""
            return 2
        fi
    fi
    printf -v "$__read_tty_var" '%s' "$__read_tty_line"
}

# read_yes_no PROMPT NO_TTY_ERROR EOF_ERROR: ask PROMPT on the terminal
# until the answer is y/yes (return 0) or n/no (return 1), in any case.
# There is no default: an empty or unrecognised answer asks again. Die with
# NO_TTY_ERROR without a terminal and with EOF_ERROR at end of input.
read_yes_no() {
    local prompt="$1" no_tty_error="$2" eof_error="$3" answer="" status
    while :; do
        status=0
        read_tty answer "$prompt" || status=$?
        case "$status" in
            1) die "$no_tty_error" ;;
            2) die "$eof_error" ;;
        esac
        case "$answer" in
            [yY] | [yY][eE][sS]) return 0 ;;
            [nN] | [nN][oO]) return 1 ;;
        esac
        log_info "Please type yes or no."
    done
}

# prompt_yes_no QUESTION: return 0 for yes, 1 for no (read_yes_no).
# --yes (ASSUME_YES=1) answers yes without reading the terminal.
prompt_yes_no() {
    local question="$1"
    if [ "$ASSUME_YES" = "1" ]; then
        log_info "$question yes (--yes)"
        return 0
    fi
    read_yes_no "$question [yes/no] " \
        "No terminal available: rerun with --yes" \
        "No answer to \"$question\" (end of input): rerun the installer and type yes or no"
}

# ---------------------------------------------------------------------------
# Platform
# ---------------------------------------------------------------------------

# detect_platform: print the FSL platform name of this machine (the names of
# swane.utils.fsl_conda.host_platform); die on anything but Linux or macOS.
detect_platform() {
    local os arch
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$os" in
        Linux)
            case "$arch" in
                x86_64 | amd64) printf 'linux-64\n' ;;
                aarch64 | arm64) printf 'linux-aarch64\n' ;;
                *) die "Unsupported Linux architecture: $arch (SWANe supports x86_64 and aarch64)" ;;
            esac
            ;;
        Darwin)
            case "$arch" in
                x86_64) printf 'macos-64\n' ;;
                arm64 | aarch64) printf 'macos-M1\n' ;;
                *) die "Unsupported macOS architecture: $arch" ;;
            esac
            ;;
        *)
            die "Unsupported operating system: $os (the SWANe installer supports Linux and macOS only)"
            ;;
    esac
}

is_macos_intel() {
    [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "x86_64" ]
}

# The sysctl refuse_rosetta runs; empty: "sysctl" from PATH, else
# /usr/sbin/sysctl (not always on PATH). Overridable so tests never reach the
# real one.
SWANE_SYSCTL="${SWANE_SYSCTL-}"

# refuse_rosetta: die when this macOS shell runs under Rosetta (an x86_64
# process on Apple Silicon, where "uname -m" says x86_64): everything
# installed from it, Miniforge included, would be x86_64 and stay emulated.
# A missing sysctl key (Intel Macs) or no sysctl at all means not translated.
refuse_rosetta() {
    local sysctl_cmd="$SWANE_SYSCTL" translated=""
    if [ -z "$sysctl_cmd" ]; then
        if have_command sysctl; then
            sysctl_cmd="sysctl"
        elif [ -x /usr/sbin/sysctl ]; then
            sysctl_cmd="/usr/sbin/sysctl"
        else
            return 0
        fi
    fi
    translated="$("$sysctl_cmd" -n sysctl.proc_translated 2>/dev/null </dev/null)" || translated=""
    if [ "$translated" = "1" ]; then
        die "This terminal runs under Rosetta (x86_64 emulation on an Apple Silicon Mac): open a native (arm64) terminal and rerun the installer"
    fi
    return 0
}

# refuse_swane_conda_env: die when an active conda environment, the current
# one (CONDA_PREFIX) or one stacked below it (CONDA_PREFIX_1 ..
# CONDA_PREFIX_<CONDA_SHLVL>, at most 100 levels, missing levels skipped),
# has a directory name starting with "swane" (swane-env, swane-fsl,
# development environments): the installer changes those environments and
# their activation hooks. Other environments (base included) are fine.
refuse_swane_conda_env() {
    local level=0 max_level="${CONDA_SHLVL:-0}" name value base found=""
    case "$max_level" in
        "" | *[!0-9]*) max_level=0 ;;
    esac
    # Real stacks are a few levels deep: a huge value is not looped over.
    if [ "${#max_level}" -gt 3 ] || [ "$max_level" -gt 100 ]; then
        max_level=100
    fi
    while [ "$level" -le "$max_level" ]; do
        if [ "$level" = 0 ]; then
            name="CONDA_PREFIX"
        else
            name="CONDA_PREFIX_$level"
        fi
        level=$((level + 1))
        value="${!name:-}"
        [ -n "$value" ] || continue
        base="$value"
        while [ "${base%/}" != "$base" ]; do
            base="${base%/}"
        done
        case "${base##*/}" in
            swane*) ;;
            *) continue ;;
        esac
        # Listed once (without trailing slashes), even when activated at
        # several levels.
        case ", $found, " in
            *", $base, "*) ;;
            *) found="${found:+$found, }$base" ;;
        esac
    done
    if [ -n "$found" ]; then
        die "The installer cannot run inside a SWANe conda environment (active: $found): run \"conda deactivate\" until no swane* environment is active (or open a new terminal), then rerun the installer"
    fi
    return 0
}

# ---------------------------------------------------------------------------
# Conda discovery
# ---------------------------------------------------------------------------

# physical_dir DIR: print DIR with symlinks resolved, or DIR without trailing
# slashes when it does not exist.
physical_dir() {
    local dir="$1"
    if [ -d "$dir" ]; then
        (cd -P -- "$dir" 2>/dev/null && pwd) && return 0
    fi
    while [ "${#dir}" -gt 1 ] && [ "${dir%/}" != "$dir" ]; do
        dir="${dir%/}"
    done
    printf '%s\n' "$dir"
}

# is_fsl_root DIR: return 0 if DIR is an FSL install (has etc/fslversion or
# is $FSLDIR). FSL ships its own conda, which must never host swane-env.
is_fsl_root() {
    local dir="$1"
    if [ -f "$dir/etc/fslversion" ]; then
        return 0
    fi
    if [ -n "${FSLDIR:-}" ] && [ "$(physical_dir "$dir")" = "$(physical_dir "$FSLDIR")" ]; then
        return 0
    fi
    return 1
}

# is_conda_root DIR: a usable conda root has etc/profile.d/conda.sh and is
# not an FSL install.
is_conda_root() {
    local dir="$1"
    [ -n "$dir" ] || return 1
    [ -f "$dir/etc/profile.d/conda.sh" ] || return 1
    if is_fsl_root "$dir"; then
        log_info "Skipping the conda inside FSL: $dir"
        return 1
    fi
    return 0
}

# list_conda_roots: print, one per line, every usable conda root among the
# one the launcher of a previous run pins, $CONDA_EXE, "conda" on PATH, the
# usual per-user roots, MINIFORGE_PREFIX and SWANE_SYSTEM_CONDA_ROOTS, in
# that order, each once (compared with symlinks resolved); return 1 if there
# is none. A shell started by "curl | bash" has not read the user's rc files,
# so PATH alone is not enough.
list_conda_roots() {
    local candidates="" candidate conda_path root seen="
" physical found=1
    candidates="$(launcher_pin SWANE_CONDA_ROOT)" || candidates=""
    if [ -n "${CONDA_EXE:-}" ]; then
        candidates="$candidates
$(dirname -- "$(dirname -- "$CONDA_EXE")")"
    fi
    conda_path="$(command -v conda 2>/dev/null || true)"
    case "$conda_path" in
        */condabin/conda) candidates="$candidates
${conda_path%/condabin/conda}" ;;
        */bin/conda) candidates="$candidates
${conda_path%/bin/conda}" ;;
    esac
    for candidate in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" "$MINIFORGE_PREFIX"; do
        candidates="$candidates
$candidate"
    done
    # Word splitting is intended: the variable is a space-separated list.
    for root in $SWANE_SYSTEM_CONDA_ROOTS; do
        candidates="$candidates
$root"
    done
    while IFS= read -r candidate; do
        [ -n "$candidate" ] || continue
        physical="$(physical_dir "$candidate")"
        case "$seen" in
            *"
$physical
"*) continue ;;
        esac
        seen="$seen$physical
"
        if is_conda_root "$candidate"; then
            printf '%s\n' "$candidate"
            found=0
        fi
    done <<EOF
$candidates
EOF
    return "$found"
}

# Set by choose_conda: the conda root to use, or empty when Miniforge is to be
# installed into MINIFORGE_PREFIX.
CHOSEN_CONDA_ROOT=""

# read_choice VAR PROMPT NO_TTY_ERROR EOF_ERROR: read_tty VAR PROMPT, dying
# with NO_TTY_ERROR without a terminal and with EOF_ERROR at end of input.
read_choice() {
    local status=0
    read_tty "$1" "$2" || status=$?
    case "$status" in
        1) die "$3" ;;
        2) die "$4" ;;
    esac
    return 0
}

# choose_conda: set CHOSEN_CONDA_ROOT. --conda-root and --miniforge-prefix
# answer without asking; --yes takes the proposal (the first of
# list_conda_roots, or Miniforge when there is none). Otherwise the user
# picks, on the terminal, one of the conda roots found or a new Miniforge
# (choose_miniforge_prefix then asks where). Call it directly, not inside
# $(...).
choose_conda() {
    local roots count=0 root answer index proposal
    CHOSEN_CONDA_ROOT=""
    if [ -n "$CONDA_ROOT_OPTION" ]; then
        is_conda_root "$CONDA_ROOT_OPTION" ||
            die "--conda-root $CONDA_ROOT_OPTION is not a usable conda installation (it needs etc/profile.d/conda.sh and must not be an FSL install)"
        CHOSEN_CONDA_ROOT="$CONDA_ROOT_OPTION"
        log_info "Conda: $CHOSEN_CONDA_ROOT (--conda-root)"
        return 0
    fi
    if [ "$MINIFORGE_PREFIX_SET" = "1" ]; then
        log_info "Conda: Miniforge in $MINIFORGE_PREFIX (--miniforge-prefix)"
        return 0
    fi
    roots="$(list_conda_roots)" || roots=""
    if [ -n "$roots" ]; then
        count="$(printf '%s\n' "$roots" | wc -l | tr -d ' ')"
        proposal="${roots%%
*}"
    else
        proposal="Download and install a new Miniforge"
    fi
    if [ "$ASSUME_YES" = "1" ]; then
        CHOSEN_CONDA_ROOT="${roots%%
*}"
        log_info "Conda: ${CHOSEN_CONDA_ROOT:-Miniforge in $MINIFORGE_PREFIX} (--yes)"
        return 0
    fi
    if [ "$count" = "0" ]; then
        log_info "No conda installation found. The choices are:"
    else
        log_info "Conda installations found. The choices are:"
    fi
    index=0
    while IFS= read -r root; do
        [ -n "$root" ] || continue
        index=$((index + 1))
        printf '  %d) %s\n' "$index" "$root" >&2
    done <<EOF
$roots
EOF
    printf '  %d) Download and install a new Miniforge\n' "$((count + 1))" >&2
    while :; do
        read_choice answer "Type yes to use 1 ($proposal), or the number of another choice: " \
            "No terminal available to choose the conda: rerun with --yes, --conda-root DIR or --miniforge-prefix DIR" \
            "No conda chosen (end of input): rerun the installer and type yes or a number, or rerun with --yes, --conda-root DIR or --miniforge-prefix DIR"
        case "$answer" in
            [yY] | [yY][eE][sS]) index=1 ;;
            *[!0-9]* | "") index=0 ;;
            *)
                # Leading zeros dropped: "08" is not an octal error.
                index="$(printf '%s\n' "$answer" | sed 's/^0*//')"
                # Very long numbers are never a valid choice.
                [ "${#index}" -le 4 ] || index=0
                ;;
        esac
        if [ -n "$index" ] && [ "$index" -ge 1 ] && [ "$index" -le "$count" ]; then
            CHOSEN_CONDA_ROOT="$(printf '%s\n' "$roots" | sed -n "${index}p")"
            log_info "Conda: $CHOSEN_CONDA_ROOT"
            return 0
        fi
        if [ "$index" = "$((count + 1))" ]; then
            choose_miniforge_prefix
            return 0
        fi
        log_info "Please type yes or a number from 1 to $((count + 1))."
    done
}

# choose_miniforge_prefix: ask on the terminal where Miniforge goes and set
# MINIFORGE_PREFIX. The proposal is MINIFORGE_PREFIX when it does not exist
# yet; the answer must be a directory that does not exist (an existing conda
# is chosen from the list of choose_conda instead).
choose_miniforge_prefix() {
    local answer dir prompt
    while :; do
        if [ -e "$MINIFORGE_PREFIX" ] || [ -L "$MINIFORGE_PREFIX" ]; then
            prompt="Type the directory to install Miniforge into (it must not exist yet): "
        else
            log_info "Miniforge will be installed in: $MINIFORGE_PREFIX"
            prompt="Type yes to continue, or another directory: "
        fi
        read_choice answer "$prompt" \
            "No terminal available to choose where Miniforge goes: rerun with --miniforge-prefix DIR" \
            "No Miniforge directory chosen (end of input): rerun the installer, or rerun with --miniforge-prefix DIR"
        case "$answer" in
            "")
                continue
                ;;
            [yY] | [yY][eE][sS])
                if [ ! -e "$MINIFORGE_PREFIX" ] && [ ! -L "$MINIFORGE_PREFIX" ]; then
                    log_info "Conda: Miniforge in $MINIFORGE_PREFIX"
                    return 0
                fi
                continue
                ;;
        esac
        dir="$(normalize_dir "$answer")"
        if [ -e "$dir" ] || [ -L "$dir" ]; then
            if is_conda_root "$dir"; then
                log_info "$dir is already a conda installation: rerun the installer and choose it from the list, or type another directory."
            else
                log_info "$dir already exists: type a directory that does not exist yet."
            fi
            continue
        fi
        MINIFORGE_PREFIX="$dir"
        log_info "Conda: Miniforge in $MINIFORGE_PREFIX"
        return 0
    done
}

# ---------------------------------------------------------------------------
# Miniforge
# ---------------------------------------------------------------------------

# download URL OUT: fetch URL into the file OUT with curl, or wget if curl is
# missing.
download() {
    local url="$1" out="$2"
    if have_command curl; then
        curl -fsSL -o "$out" "$url"
    elif have_command wget; then
        wget -qO "$out" "$url"
    else
        die "Neither curl nor wget is available: install one of them and rerun"
    fi
}

# sha256_of FILE: print the SHA-256 of FILE (sha256sum on Linux, shasum on
# macOS); used for Miniforge and fsl-metal.
sha256_of() {
    local file="$1" line
    if have_command sha256sum; then
        line="$(sha256sum "$file")"
    elif have_command shasum; then
        line="$(shasum -a 256 "$file")"
    else
        die "Neither sha256sum nor shasum is available to verify the download"
    fi
    printf '%s\n' "${line%% *}"
}

# miniforge_asset: print the name of the MINIFORGE_VERSION installer for this
# machine, Miniforge3-<version>-<Linux|MacOSX>-<arch>.sh, with the machine
# name normalised as detect_platform accepts it (Linux amd64 -> x86_64,
# arm64 -> aarch64; macOS aarch64 -> arm64); die on any other platform.
miniforge_asset() {
    local os arch
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$os/$arch" in
        Linux/x86_64 | Linux/amd64) printf 'Miniforge3-%s-Linux-x86_64.sh\n' "$MINIFORGE_VERSION" ;;
        Linux/aarch64 | Linux/arm64) printf 'Miniforge3-%s-Linux-aarch64.sh\n' "$MINIFORGE_VERSION" ;;
        Darwin/x86_64) printf 'Miniforge3-%s-MacOSX-x86_64.sh\n' "$MINIFORGE_VERSION" ;;
        Darwin/arm64 | Darwin/aarch64) printf 'Miniforge3-%s-MacOSX-arm64.sh\n' "$MINIFORGE_VERSION" ;;
        *) die "No Miniforge installer for this platform: $os $arch" ;;
    esac
}

# miniforge_sha256 NAME: print the SHA-256 of the Miniforge installer NAME
# (one of the four miniforge_asset names of MINIFORGE_VERSION); return 1 for
# any other name.
miniforge_sha256() {
    case "$1" in
        "Miniforge3-$MINIFORGE_VERSION-Linux-x86_64.sh")
            printf '%s\n' 281b0ac7d550802efc81af633225a5e6116d29ae72f3ab4eae7168c3931a4c05
            ;;
        "Miniforge3-$MINIFORGE_VERSION-Linux-aarch64.sh")
            printf '%s\n' 89b786c8d2c8b0fda7553914c1314ae4ddaa094503802f279377b19ac4463cb2
            ;;
        "Miniforge3-$MINIFORGE_VERSION-MacOSX-x86_64.sh")
            printf '%s\n' b00e7798658f92721a3ae2f6b9832695ffc6baf07758894d726268055359f6c5
            ;;
        "Miniforge3-$MINIFORGE_VERSION-MacOSX-arm64.sh")
            printf '%s\n' d70bfa2e97afcda96927c9b9ca0e2316cb7750e4ce651c94388267cbe9588711
            ;;
        *) return 1 ;;
    esac
}

# install_miniforge PREFIX: download the Miniforge MINIFORGE_VERSION
# installer for this platform, verify it against the SHA-256 embedded in
# this script (miniforge_sha256) and install it in batch mode into PREFIX;
# print PREFIX. Never runs "conda init": the user's shell startup files are
# not touched.
install_miniforge() {
    local prefix="$1" name url workdir expected actual
    if is_fsl_root "$prefix"; then
        die "$prefix is an FSL installation: choose another --miniforge-prefix"
    fi
    if [ -f "$prefix/etc/profile.d/conda.sh" ]; then
        log_info "Miniforge already installed in $prefix"
        printf '%s\n' "$prefix"
        return 0
    fi
    if [ -e "$prefix" ]; then
        die "$prefix exists but is not a conda installation: remove it or choose another --miniforge-prefix"
    fi
    name="$(miniforge_asset)" || exit 1
    expected="$(miniforge_sha256 "$name")" || die "No SHA-256 recorded for $name"
    url="$MINIFORGE_RELEASES_URL/download/$MINIFORGE_VERSION/$name"
    workdir="$(mktemp -d "${TMPDIR:-/tmp}/swane-miniforge.XXXXXX")" || die "Could not create a temporary directory"
    log_info "Downloading $url"
    if ! download "$url" "$workdir/$name"; then
        rm -rf "$workdir"
        die "Could not download Miniforge from $url"
    fi
    actual="$(sha256_of "$workdir/$name" | tr 'A-F' 'a-f')"
    if [ "$expected" != "$actual" ]; then
        rm -rf "$workdir"
        die "Miniforge checksum mismatch for $name (expected '$expected', got '$actual'): download not used"
    fi
    log_info "Installing Miniforge into $prefix"
    # The Miniforge installer prints to stdout: keep stdout for the result.
    if ! bash "$workdir/$name" -b -p "$prefix" >&2; then
        rm -rf "$workdir"
        die "The Miniforge installer failed"
    fi
    rm -rf "$workdir"
    [ -f "$prefix/etc/profile.d/conda.sh" ] || die "Miniforge installed into $prefix without etc/profile.d/conda.sh"
    printf '%s\n' "$prefix"
}

# ---------------------------------------------------------------------------
# Linux system packages and locale (sudo steps: asked once, warn and continue)
# ---------------------------------------------------------------------------

# Packages the 3D Slicer binaries need (the list of the Windows/Linux test
# workflow, without the virtual display server), plus fonts-noto-core (provides
# Unicode symbols such as INFOCHAR on minimal/WSL installs), xdg-utils (provides
# xdg-open for QDesktopServices.openUrl), tcsh (FreeSurfer's recon-all runs
# /bin/tcsh) and unzip (FreeSurfer's fs_install_mcr unpacks the MATLAB Runtime
# with it), then libasound2t64 or libasound2 depending on the release.
APT_PACKAGES="libegl1 libgl1 libopengl0 libgl1-mesa-dev libglu1-mesa libpulse0 libpulse-mainloop-glib0 libnss3 libx11-xcb1 libxdamage1 libxss1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-sync1 libxcb-xfixes0 libxcb-xinerama0 libxcb-xkb1 libpcre2-16-0 libsm6 fonts-noto-core xdg-utils dc bc tcsh unzip"

# What to do by hand when the en_US.UTF-8 locale is missing. The installer
# only runs "locale-gen en_US.UTF-8" and never edits files under /etc: where
# locale-gen generates only the locales enabled in the system's
# configuration (Debian), that is up to the user.
LOCALE_HINT="enable en_US.UTF-8 in your system's locale configuration and generate it (sudo locale-gen en_US.UTF-8 on Ubuntu), or FSL may report a missing locale"

is_linux() {
    [ "$(uname -s)" = "Linux" ]
}

is_macos() {
    [ "$(uname -s)" = "Darwin" ]
}

# is_wsl_gpu: return 0 on Linux when WSL2's /dev/dxg character device is
# present (overridable via SWANE_DXG_DEVICE for tests).
is_wsl_gpu() {
    is_linux && [ -n "$SWANE_DXG_DEVICE" ] && [ -c "$SWANE_DXG_DEVICE" ]
}

# is_root: return 0 if the effective user is root ("id -u" prints 0; a
# missing or failing id counts as not root).
is_root() {
    [ "$(id -u 2>/dev/null)" = "0" ]
}

# can_run_privileged: return 0 if we are root or sudo exists.
can_run_privileged() {
    is_root || have_command sudo
}

# run_privileged CMD ARGS...: run a command directly as root (never through
# sudo, even where it exists), otherwise through sudo. "--yes" never implies
# "sudo -n": the password prompt, if any, is the user's.
run_privileged() {
    if is_root; then
        "$@"
    else
        sudo "$@"
    fi
}

# apt_install_hint: print the apt-get command that installs the packages
# 3D Slicer needs (the manual form of install_linux_packages), as a shell
# command users can paste. Its libasound2 alternative is APT_ALSA_NOTE,
# prose kept outside the command.
apt_install_hint() {
    printf 'apt-get install --no-install-recommends %s libasound2t64\n' "$APT_PACKAGES"
}
APT_ALSA_NOTE="on releases without libasound2t64, install libasound2 instead"

# deb_installed PACKAGE ARCH: return 0 if dpkg reports PACKAGE installed:
# PACKAGE:ARCH (the native architecture; on a multi-arch host dpkg-query
# prints one status per architecture) when dpkg knows it, else the plain
# name (an "Architecture: all" package). ARCH may be empty.
deb_installed() {
    local status=""
    if [ -n "$2" ]; then
        # shellcheck disable=SC2016 # a dpkg-query format, not an expansion
        status="$(dpkg-query -W -f='${Status}\n' "$1:$2" 2>/dev/null)" || status=""
    fi
    if [ -z "$status" ]; then
        # shellcheck disable=SC2016 # a dpkg-query format, not an expansion
        status="$(dpkg-query -W -f='${Status}\n' "$1" 2>/dev/null)" || status=""
    fi
    # "<want> ok installed": "install", or "hold" for a package the user put
    # on hold (still installed).
    case "$(printf '%s\n' "$status" | head -n 1)" in
        *" ok installed") return 0 ;;
    esac
    return 1
}

# linux_packages_installed: return 0 if dpkg reports every APT_PACKAGES
# package and libasound2t64 or libasound2 installed; return 1 otherwise, or
# when there is no dpkg-query (the packages are then installed again, which
# is harmless).
linux_packages_installed() {
    local arch pkg
    have_command dpkg-query || return 1
    arch="$(dpkg --print-architecture 2>/dev/null)" || arch=""
    # Word splitting is intended: the variable is a space-separated list.
    for pkg in $APT_PACKAGES; do
        deb_installed "$pkg" "$arch" || return 1
    done
    deb_installed libasound2t64 "$arch" || deb_installed libasound2 "$arch"
}

# install_linux_packages: install APT_PACKAGES and libasound2t64 (or
# libasound2) with apt-get, through run_privileged. No-op off Linux. Only
# linux_system_step decides whether it runs. Every failure is a warning,
# never an error: SWANe itself works without them, only 3D Slicer needs
# them. Call it directly (not inside $(...)) so the warnings reach
# SUMMARY_WARNINGS.
install_linux_packages() {
    is_linux || return 0
    log_info "Installing system packages for 3D Slicer"
    # DPkg::Lock::Timeout: wait up to 5 minutes for the dpkg lock (held by
    # unattended-upgrades on a freshly booted machine) instead of failing.
    if ! run_privileged apt-get -o DPkg::Lock::Timeout=300 update; then
        log_warn "apt-get update failed: the package lists may be stale"
    fi
    # Word splitting is intended: the variable is a space-separated list.
    # shellcheck disable=SC2086
    if ! run_privileged apt-get -o DPkg::Lock::Timeout=300 install -y --no-install-recommends $APT_PACKAGES; then
        log_warn "Installing the system packages failed: 3D Slicer may not start. Install manually: $APT_PACKAGES"
    fi
    if ! run_privileged apt-get -o DPkg::Lock::Timeout=300 install -y --no-install-recommends libasound2t64 &&
        ! run_privileged apt-get -o DPkg::Lock::Timeout=300 install -y --no-install-recommends libasound2; then
        log_warn "Installing libasound2t64 / libasound2 failed: 3D Slicer may not start"
    fi
    return 0
}

# has_en_us_locale: return 0 if "locale -a" lists en_US.utf8 / en_US.UTF-8
# (any case, with or without the dash).
has_en_us_locale() {
    local listing
    listing="$(locale -a 2>/dev/null || true)"
    printf '%s\n' "$listing" | grep -Eiq '^en_US\.utf-?8$'
}

# ensure_locale: generate the en_US.UTF-8 locale (the FSL check needs it)
# with "locale-gen en_US.UTF-8" through run_privileged, then check that it
# exists. No file under /etc is ever edited. No-op off Linux or when the
# locale already exists; only linux_system_step decides whether it runs.
# Failures are warnings.
ensure_locale() {
    is_linux || return 0
    if has_en_us_locale; then
        return 0
    fi
    log_info "Generating the en_US.UTF-8 locale"
    # Minimal images (Docker's ubuntu and debian) lack the locales package.
    if ! have_command locale-gen; then
        log_warn "locale-gen not found (install the locales package, e.g. apt-get install locales, then rerun): $LOCALE_HINT"
        return 0
    fi
    if ! run_privileged locale-gen en_US.UTF-8; then
        log_warn "locale-gen en_US.UTF-8 failed: $LOCALE_HINT"
        return 0
    fi
    if ! has_en_us_locale; then
        log_warn "The en_US.UTF-8 locale is still missing after locale-gen en_US.UTF-8: $LOCALE_HINT"
    fi
    return 0
}

# linux_system_step: the Linux system setup, the only place that decides
# whether anything runs with sudo. No-op off Linux.
#   - apt-get, and root or sudo: when packages (checked with dpkg-query)
#     or the en_US.UTF-8 locale are missing, ONE question names the steps
#     that would run privileged (--yes answers yes; no terminal without
#     --yes stops the installer, as every prompt does). Yes: they run, as
#     root directly (never through sudo), otherwise with sudo. No: nothing
#     runs, and one warning gives the commands to run by hand (without
#     sudo for root). Nothing missing: no question.
#   - apt-get without sudo (non-root): warnings with the manual commands.
#   - no apt-get: warnings only, never sudo (locale-gen alone could not
#     enable a locale such systems configure under /etc).
# Call it directly (not inside $(...)): it reads the terminal and warns.
linux_system_step() {
    local need_packages=0 need_locale=0 reasons="" commands="" sudo="" ran
    is_linux || return 0
    has_en_us_locale || need_locale=1
    if ! have_command apt-get; then
        log_warn "apt-get not found: install these packages with your system package manager (3D Slicer needs them): $APT_PACKAGES, and libasound2t64 or libasound2"
        if [ "$need_locale" = 1 ]; then
            log_warn "The en_US.UTF-8 locale is missing: $LOCALE_HINT"
        fi
        return 0
    fi
    linux_packages_installed || need_packages=1
    if [ "$need_packages" = 0 ] && [ "$need_locale" = 0 ]; then
        log_info "The system packages for 3D Slicer and the en_US.UTF-8 locale are already installed"
        return 0
    fi
    if ! can_run_privileged; then
        if [ "$need_packages" = 1 ]; then
            log_warn "sudo not found and not running as root: install the packages 3D Slicer needs as root ($APT_ALSA_NOTE): $(apt_install_hint)"
        fi
        if [ "$need_locale" = 1 ]; then
            log_warn "The en_US.UTF-8 locale is missing and sudo is not available: $LOCALE_HINT"
        fi
        return 0
    fi
    if is_root; then
        log_info "Linux system setup: these steps run as root:"
    else
        log_info "Linux system setup: these steps run with sudo, which may ask for your password:"
    fi
    if [ "$need_packages" = 1 ]; then
        log_info "  - install the system packages 3D Slicer needs: apt-get update, then apt-get install $APT_PACKAGES, and libasound2t64 or libasound2"
    fi
    if [ "$need_locale" = 1 ]; then
        log_info "  - generate the en_US.UTF-8 locale FSL needs: locale-gen en_US.UTF-8"
    fi
    if prompt_yes_no "Run the Linux system setup steps above?"; then
        if [ "$need_packages" = 1 ]; then
            install_linux_packages
        fi
        if [ "$need_locale" = 1 ]; then
            ensure_locale
        fi
        return 0
    fi
    # The reasons first, then every manual command as one shell line that
    # can be pasted as is (nothing but commands after "run:"): with sudo
    # for a regular user, as they are for root (who may have no sudo).
    if is_root; then
        ran="nothing was run"
    else
        sudo="sudo "
        ran="nothing was run with sudo"
    fi
    if [ "$need_packages" = 1 ]; then
        reasons="3D Slicer may not start without its system packages ($APT_ALSA_NOTE)"
        commands="${sudo}apt-get update && ${sudo}$(apt_install_hint)"
    fi
    if [ "$need_locale" = 1 ]; then
        reasons="${reasons:+$reasons, and }FSL may report a missing locale"
        commands="${commands:+$commands; }${sudo}locale-gen en_US.UTF-8"
    fi
    log_warn "Linux system setup declined, $ran: $reasons. To set it up by hand, run: $commands"
    return 0
}

# ---------------------------------------------------------------------------
# swane-env (the conda environment SWANe runs in)
# ---------------------------------------------------------------------------

SWANE_ENV_NAME="swane-env"
SWANE_ENV_PYTHON="3.12"
# PyPI has no recent TensorFlow wheels for macOS Intel (setup.py leaves it out
# of the pip requirements there): it comes from conda-forge on that platform,
# requested on every create and update of swane-env.
SWANE_TENSORFLOW_SPEC="tensorflow>=2.18"
# SciPy installed over the one pip picks for SWANe, on macOS only. SciPy
# < 1.17 wheels ship gfortran-built extension modules (PROPACK, but also
# scipy.integrate and scipy.optimize ones) that recent macOS releases refuse
# to load; 1.17.1 has none. antspyx (every release up to 0.6.3) requires
# scipy < 1.16, so pip never picks a fixed SciPy by itself: it is installed
# afterwards, and pip's warning about the antspyx requirement is expected.
# Capped below the next minor release not yet verified with SWANe (antspyx
# and nilearn are not tested against it): raise the cap after the macOS CI
# passes on it.
SWANE_MACOS_SCIPY_SPEC="scipy>=1.17.1,<1.19"
# First conda release whose default solver is libmamba.
SWANE_MIN_FAST_CONDA="23.10"
# Oldest SWANe this installer works with: the first release with
# swane.utils.fsl_conda (the FSL step reads the FSL release from it).
SWANE_MIN_VERSION="0.2.5"
# Prefix of swane-env, set by ensure_swane_env. A global rather than stdout:
# ensure_swane_env warns and dies, which would be lost inside $(...).
SWANE_ENV_PREFIX=""

# conda_exe ROOT: print the conda executable of the root ROOT (bin/conda,
# else condabin/conda); return 1 if there is none.
conda_exe() {
    if [ -x "$1/bin/conda" ]; then
        printf '%s\n' "$1/bin/conda"
    elif [ -x "$1/condabin/conda" ]; then
        printf '%s\n' "$1/condabin/conda"
    else
        return 1
    fi
}

# conda_cmd ROOT ARGS...: run the conda of the root ROOT (see conda_exe)
# without activating it.
conda_cmd() {
    local root="$1" exe
    shift
    exe="$(conda_exe "$root")" ||
        die "No conda executable in $root (bin/conda or condabin/conda)"
    "$exe" ${1+"$@"}
}

# env_in_fsl PREFIX: return 0 if the environment PREFIX belongs to an FSL
# install: its conda root (PREFIX/../..) is an FSL root, or PREFIX lies under
# $FSLDIR. swane-env must never live inside FSL.
env_in_fsl() {
    local dir env_root fsl_dir
    dir="$(physical_dir "$1")"
    env_root="$(dirname -- "$(dirname -- "$dir")")"
    if is_fsl_root "$env_root"; then
        return 0
    fi
    if [ -n "${FSLDIR:-}" ]; then
        fsl_dir="$(physical_dir "$FSLDIR")"
        case "$dir/" in
            "$fsl_dir/"*) return 0 ;;
        esac
    fi
    return 1
}

# find_env_prefix ROOT NAME: print the prefix, as conda lists it, of an
# environment from "conda env list --json" whose directory name is exactly
# NAME. The list also holds the environments of other conda installs (all
# share ~/.conda/environments.txt), so matches inside an FSL install are
# skipped, a match in ROOT/envs is preferred, and otherwise the first
# remaining match is taken. Return 1 if there is none, 2 if the list cannot
# be read. The JSON is parsed by the root's own Python, in isolated mode (-I)
# so nothing in the current directory or the user's site-packages can be
# imported. With SWANE_INSTALL_DIR set only INSTALL_DIR/NAME counts (an
# environment there, i.e. with a conda-meta directory): the conda list and the
# other conda installs are not consulted.
find_env_prefix() {
    local root="$1" name="$2" listing matches candidate dir own_envs first=""
    if [ -n "$SWANE_INSTALL_DIR" ]; then
        [ -d "$SWANE_INSTALL_DIR/$name/conda-meta" ] || return 1
        printf '%s\n' "$SWANE_INSTALL_DIR/$name"
        return 0
    fi
    listing="$(conda_cmd "$root" env list --json </dev/null)" || return 2
    matches="$(printf '%s\n' "$listing" | "$root/bin/python" -I -c '
import json
import os
import sys

for env in json.load(sys.stdin).get("envs", []):
    if os.path.basename(os.path.normpath(env)) == sys.argv[1]:
        print(env)
' "$name")" || return 2
    own_envs="$(physical_dir "$root")/envs"
    while IFS= read -r candidate; do
        [ -n "$candidate" ] || continue
        if env_in_fsl "$candidate"; then
            log_info "Skipping $candidate: it is inside an FSL installation"
            continue
        fi
        dir="$(physical_dir "$candidate")"
        if [ "$(dirname -- "$dir")" = "$own_envs" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
        [ -n "$first" ] || first="$candidate"
    done <<EOF
$matches
EOF
    [ -n "$first" ] || return 1
    printf '%s\n' "$first"
}

# conda_create_env ROOT NAME ARGS...: "conda create -y" the environment NAME
# with ARGS: by name in conda's environments directory, or with SWANE_INSTALL_DIR
# set at INSTALL_DIR/NAME. Dies, creating nothing, when that directory exists
# and is not a conda environment: "conda create -y" would delete it. Output
# is left to the caller's redirections.
conda_create_env() {
    local root="$1" name="$2" target
    shift 2
    if [ -z "$SWANE_INSTALL_DIR" ]; then
        conda_cmd "$root" create -y -n "$name" ${1+"$@"}
        return
    fi
    target="$SWANE_INSTALL_DIR/$name"
    if [ -e "$target" ] || [ -L "$target" ]; then
        if [ ! -d "$target" ] || [ -n "$(ls -A -- "$target" 2>/dev/null)" ]; then
            die "$target exists and is not a conda environment: remove it or choose another --install-dir"
        fi
    fi
    mkdir -p -- "$SWANE_INSTALL_DIR" || die "Could not create $SWANE_INSTALL_DIR"
    conda_cmd "$root" create -y -p "$target" ${1+"$@"}
}

# version_lt A B: return 0 if the dotted version A is lower than B. Compared
# number by number; a missing number counts as 0 and anything after the
# leading digits of a number ("4rc1") is ignored.
version_lt() {
    local a="$1." b="$2." x y
    while [ -n "$a" ] || [ -n "$b" ]; do
        x="${a%%.*}"
        a="${a#*.}"
        y="${b%%.*}"
        b="${b#*.}"
        x="${x%%[!0-9]*}"
        y="${y%%[!0-9]*}"
        x="${x:-0}"
        y="${y:-0}"
        if [ "$x" -lt "$y" ]; then
            return 0
        fi
        if [ "$x" -gt "$y" ]; then
            return 1
        fi
    done
    return 1
}

# warn_old_conda ROOT: warn (recorded for the summary) when the conda of ROOT
# is older than SWANE_MIN_FAST_CONDA, whose classic solver can take very long
# on swane-env. Never fails. Call it directly, not inside $(...).
warn_old_conda() {
    local root="$1" output version
    output="$(conda_cmd "$root" --version 2>&1 </dev/null)" || output=""
    version="$(printf '%s\n' "$output" | sed -n 's/^conda \([0-9][0-9.]*\).*/\1/p' | head -n 1)" || version=""
    if [ -z "$version" ]; then
        log_info "Could not read the conda version in $root"
        return 0
    fi
    if version_lt "$version" "$SWANE_MIN_FAST_CONDA"; then
        log_warn "conda $version in $root is older than $SWANE_MIN_FAST_CONDA (no libmamba solver by default): creating $SWANE_ENV_NAME may be very slow; consider updating conda"
    fi
    return 0
}

# system_has_dot: return 0 if a "dot" executable (graphviz) is on the PATH the
# installer started with, before any conda activation. The PATH is walked by
# hand: "command -v" would also see the shell's hash table.
system_has_dot() {
    local rest="$ORIGINAL_PATH:" dir
    while [ -n "$rest" ]; do
        dir="${rest%%:*}"
        rest="${rest#*:}"
        # An empty entry means the current directory: never trusted here.
        if [ -n "$dir" ] && [ -f "$dir/dot" ] && [ -x "$dir/dot" ]; then
            return 0
        fi
    done
    return 1
}

# swane_env_packages [PREFIX]: print the conda-forge packages swane-env needs
# besides Python, space-separated (possibly nothing): graphviz unless
# system_has_dot, SWANE_TENSORFLOW_SPEC on macOS Intel. With PREFIX (an
# existing swane-env) graphviz is left out when PREFIX/bin/dot exists; the
# TensorFlow spec is always listed on macOS Intel, so every update solve
# keeps (or brings) TensorFlow within it, whatever is installed already.
swane_env_packages() {
    local prefix="${1:-}" packages=""
    if ! system_has_dot; then
        if [ -z "$prefix" ] || [ ! -x "$prefix/bin/dot" ]; then
            packages="graphviz"
        fi
    fi
    if is_macos_intel; then
        packages="${packages:+$packages }$SWANE_TENSORFLOW_SPEC"
    fi
    printf '%s\n' "$packages"
}

# launcher_pin NAME: print the value of the pinned assignment NAME='...' of
# the launcher a previous run wrote (~/.local/bin/swane, one single-quoted
# line each, see write_launcher). Return 1 if there is no such launcher (a
# file without SWANE_LAUNCHER_MARKER is not ours) or no such line.
launcher_pin() {
    local file="$HOME/.local/bin/swane" line
    [ -f "$file" ] && [ ! -L "$file" ] && grep -q "^$SWANE_LAUNCHER_MARKER" "$file" 2>/dev/null || return 1
    line="$(sed -n "s/^$1='\\(.*\\)'\$/\\1/p" "$file" | head -n 1)"
    [ -n "$line" ] || return 1
    printf '%s\n' "$line" | sed "s/'\\\\''/'/g"
}

# previous_env: print the swane-env the launcher of a previous run pins, when
# it is still an environment (has conda-meta); return 1 otherwise.
previous_env() {
    local pinned_env
    pinned_env="$(launcher_pin SWANE_ENV_PREFIX)" || return 1
    [ "$(basename -- "$pinned_env")" = "$SWANE_ENV_NAME" ] || return 1
    [ -d "$pinned_env/conda-meta" ] || return 1
    printf '%s\n' "$pinned_env"
}

# proposed_install_dir ROOT: print the directory choose_install_dir proposes
# for the conda ROOT (which may not exist yet: a Miniforge to install). The
# directory of the previous run's swane-env when that run used ROOT too;
# otherwise ROOT/envs when it can be written (or created), else
# ~/.conda/envs, where conda itself puts environments of a root the user
# cannot write.
proposed_install_dir() {
    local root="$1" pinned_root pinned_env
    if pinned_env="$(previous_env)" && pinned_root="$(launcher_pin SWANE_CONDA_ROOT)" &&
        [ "$(physical_dir "$pinned_root")" = "$(physical_dir "$root")" ]; then
        dirname -- "$pinned_env"
        return 0
    fi
    if [ -d "$root/envs" ]; then
        [ -w "$root/envs" ] && printf '%s\n' "$root/envs" && return 0
    elif [ ! -e "$root" ] || [ -w "$root" ]; then
        printf '%s\n' "$root/envs"
        return 0
    fi
    printf '%s\n' "$HOME/.conda/envs"
}

# choose_install_dir ROOT: set SWANE_INSTALL_DIR, where swane-env and
# swane-fsl are looked for and created, for the conda ROOT. --install-dir
# answers without asking and --yes takes the proposal (proposed_install_dir);
# otherwise the user confirms the proposal or types another directory on the
# terminal. A swane-env of a previous run left elsewhere stays untouched, with
# a warning (repeated in the summary) that the launcher now starts the new
# one. Call it directly, not inside $(...).
choose_install_dir() {
    local root="$1" proposal answer dir pinned_env
    if [ -n "$SWANE_INSTALL_DIR" ]; then
        log_info "SWANe environments directory: $SWANE_INSTALL_DIR (--install-dir)"
    else
        proposal="$(proposed_install_dir "$root")"
        if [ "$ASSUME_YES" = "1" ]; then
            SWANE_INSTALL_DIR="$proposal"
            log_info "SWANe environments directory: $SWANE_INSTALL_DIR (--yes)"
        fi
    fi
    while [ -z "$SWANE_INSTALL_DIR" ]; do
        log_info "The SWANe environments ($SWANE_ENV_NAME, $SWANE_FSL_ENV_NAME) will be installed in: $proposal"
        read_choice answer "Type yes to continue, or another directory: " \
            "No terminal available to choose where the SWANe environments go: rerun with --yes or --install-dir DIR" \
            "No directory chosen for the SWANe environments (end of input): rerun the installer and type yes or a directory, or rerun with --yes or --install-dir DIR"
        case "$answer" in
            "") continue ;;
            [yY] | [yY][eE][sS]) dir="$proposal" ;;
            *) dir="$(normalize_dir "$answer")" ;;
        esac
        if [ -e "$dir" ] && [ ! -d "$dir" ]; then
            log_info "$dir is not a directory: type another one."
            continue
        fi
        SWANE_INSTALL_DIR="$dir"
        log_info "SWANe environments directory: $SWANE_INSTALL_DIR"
    done
    if pinned_env="$(previous_env)" &&
        [ "$(physical_dir "$(dirname -- "$pinned_env")")" != "$(physical_dir "$SWANE_INSTALL_DIR")" ]; then
        log_warn "A $SWANE_ENV_NAME from a previous run remains in $pinned_env, untouched; $SWANE_ENV_NAME in $SWANE_INSTALL_DIR is now the one the launcher starts"
    fi
    return 0
}

# env_remove_hint ROOT PREFIX: print, for an error message, a new line with
# the command that removes the environment PREFIX with the conda of ROOT
# (both quoted for the shell); print nothing if ROOT has no conda. Check first
# that nothing else (e.g. an FSL install) uses PREFIX: the command deletes it.
env_remove_hint() {
    local exe
    exe="$(conda_exe "$1")" || return 0
    printf '\nIf nothing else uses %s, remove it with:\n    %s env remove -y -p %s' \
        "$2" "$(shell_quote "$exe")" "$(shell_quote "$2")"
}

# is_vcs_spec SPEC: succeed if the pip SPEC is a VCS URL (git+, hg+, svn+,
# bzr+), bare or as "name @ URL".
is_vcs_spec() {
    case "$1" in
        git+* | hg+* | svn+* | bzr+* | *@*git+* | *@*hg+* | *@*svn+* | *@*bzr+*) return 0 ;;
        *) return 1 ;;
    esac
}

# ensure_swane_env ROOT SWANE_SPEC: create swane-env in the conda ROOT (Python
# SWANE_ENV_PYTHON plus swane_env_packages), or update an existing one (same
# Python required; swane_env_packages installed into it), then
# "pip install -U SWANE_SPEC" into it (plus "pip install --force-reinstall
# --no-deps SWANE_SPEC" for a VCS URL, and "pip install -U
# SWANE_MACOS_SCIPY_SPEC" on macOS), and die if that SWANe is older than
# SWANE_MIN_VERSION (it has no swane.utils.fsl_conda). Sets SWANE_ENV_PREFIX
# and prints nothing on stdout (conda and pip output goes to stderr). Call it
# directly, not inside $(...).
#
# Every solve uses conda-forge only (never the "defaults" channel), whatever
# the user's .condarc says. pip runs with PYTHONNOUSERSITE=1 so packages in
# ~/.local are not taken as already installed.
ensure_swane_env() {
    local root="$1" spec="$2" prefix="" version packages rc=0 output too_old
    SWANE_ENV_PREFIX=""
    prefix="$(find_env_prefix "$root" "$SWANE_ENV_NAME")" || rc=$?
    case "$rc" in
        0)
            log_info "Updating the existing $SWANE_ENV_NAME environment in $prefix"
            if [ ! -x "$prefix/bin/python" ]; then
                die "$SWANE_ENV_NAME in $prefix has no Python; remove it or rename it, then rerun$(env_remove_hint "$root" "$prefix")"
            fi
            version="$("$prefix/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' </dev/null)" || version="unknown"
            if [ "$version" != "$SWANE_ENV_PYTHON" ]; then
                die "$SWANE_ENV_NAME in $prefix uses Python $version; remove it or rename it, then rerun$(env_remove_hint "$root" "$prefix")"
            fi
            packages="$(swane_env_packages "$prefix")"
            if [ -n "$packages" ]; then
                log_info "Installing into $SWANE_ENV_NAME: $packages"
                # Word splitting is intended: a space-separated list. "-p"
                # targets the very environment checked above.
                # shellcheck disable=SC2086
                conda_cmd "$root" install -y -p "$prefix" --override-channels --strict-channel-priority -c conda-forge $packages </dev/null >&2 ||
                    die "Could not install $packages into $SWANE_ENV_NAME"
            fi
            ;;
        1)
            packages="$(swane_env_packages)"
            log_info "Creating the $SWANE_ENV_NAME environment (Python $SWANE_ENV_PYTHON${packages:+ $packages})"
            # shellcheck disable=SC2086 # word splitting intended, as above
            conda_create_env "$root" "$SWANE_ENV_NAME" --override-channels --strict-channel-priority -c conda-forge "python=$SWANE_ENV_PYTHON" $packages </dev/null >&2 ||
                die "Could not create the $SWANE_ENV_NAME environment"
            prefix="$(find_env_prefix "$root" "$SWANE_ENV_NAME")" ||
                die "conda does not list $SWANE_ENV_NAME after creating it"
            ;;
        *)
            die "Could not list the conda environments of $root"
            ;;
    esac
    log_info "Installing $spec into $SWANE_ENV_NAME"
    PYTHONNOUSERSITE=1 "$prefix/bin/python" -m pip install -U "$spec" </dev/null >&2 ||
        die "pip install -U $spec failed in $SWANE_ENV_NAME"
    # pip keeps an installed SWANe whose version equals the one a VCS URL
    # gives, so new commits on a branch would never be installed: reinstall
    # SWANe alone from that URL (its dependencies were handled just above).
    if is_vcs_spec "$spec"; then
        log_info "Reinstalling SWANe from $spec"
        PYTHONNOUSERSITE=1 "$prefix/bin/python" -m pip install --force-reinstall --no-deps "$spec" </dev/null >&2 ||
            die "pip install --force-reinstall --no-deps $spec failed in $SWANE_ENV_NAME"
    fi
    # After every "pip install -U SWANE_SPEC", which puts back the SciPy
    # antspyx asks for (see SWANE_MACOS_SCIPY_SPEC).
    if is_macos; then
        log_info "Installing $SWANE_MACOS_SCIPY_SPEC into $SWANE_ENV_NAME (macOS cannot load older SciPy builds; pip's warning that antspyx requires scipy<1.16 is expected)"
        PYTHONNOUSERSITE=1 "$prefix/bin/python" -m pip install -U "$SWANE_MACOS_SCIPY_SPEC" </dev/null >&2 ||
            die "pip install -U $SWANE_MACOS_SCIPY_SPEC failed in $SWANE_ENV_NAME"
    fi
    # Isolated mode (-I): a SWANe checkout in the current directory must not
    # stand in for the installed one. "Too old" only when the module is
    # missing or the version is below SWANE_MIN_VERSION; any other failure
    # (e.g. a dependency that cannot be loaded) is shown as Python reports it.
    if ! output="$(PYTHONNOUSERSITE=1 "$prefix/bin/python" -I -c 'import swane.utils.fsl_conda' </dev/null 2>&1)"; then
        version="$(PYTHONNOUSERSITE=1 "$prefix/bin/python" -I -c 'import swane; print(swane.__version__)' </dev/null 2>/dev/null)" || version=""
        case "$output" in
            *"No module named 'swane.utils.fsl_conda'"*) too_old=1 ;;
            *) too_old=0 ;;
        esac
        if [ -n "$version" ] && version_lt "$version" "$SWANE_MIN_VERSION"; then
            too_old=1
        fi
        if [ "$too_old" = 1 ]; then
            die "The installed SWANe (${version:-unknown version}) is too old for this installer: it needs SWANe $SWANE_MIN_VERSION or newer"
        fi
        printf '%s\n' "$output" >&2
        die "The installed SWANe (${version:-unknown version}) cannot be imported in $SWANE_ENV_NAME: $(printf '%s\n' "$output" | tail -n 1)"
    fi
    # shellcheck disable=SC2034 # read by main and by the test suite
    SWANE_ENV_PREFIX="$prefix"
}

# ---------------------------------------------------------------------------
# FSL (optional; installed into its own conda environment, never swane-env)
# ---------------------------------------------------------------------------

FSL_CHANNEL="https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/"
FSL_LICENSE_URL="https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html"
SWANE_FSL_ENV_NAME="swane-fsl"
# Written into the FSL environment this installer created: a later run may
# update that FSL without asking again (its licence was already accepted).
SWANE_FSL_MARKER="etc/swane_installer_fsl"
FSL_NEEDED_MESSAGE="SWANe needs FSL; rerun the installer or install FSL from fsl.fmrib.ox.ac.uk"
# FSL command wrappers an FSL must have in share/fsl/bin to be used (and
# create_fsl_wrappers requires after createFSLWrapper).
FSL_REQUIRED_WRAPPERS="bet flirt fsl-cluster"
# System-wide FSL locations probed after $FSLDIR, the hook and ~/fsl
# (space-separated; overridable so tests never see the machine's real FSL).
SWANE_SYSTEM_FSL_DIRS="${SWANE_SYSTEM_FSL_DIRS-/usr/local/fsl}"
# Set by install_or_update_fsl: the swane-fsl prefix and what was done to it
# ("installed" or "updated"). Globals rather than stdout: the function warns
# and dies, which would be lost inside $(...).
SWANE_FSL_PREFIX=""
SWANE_FSL_ACTION=""
# Set by fsl_step for the summary: FSL_RESULT_STATE is installed, updated,
# existing or skipped; FSL_RESULT_DIR the FSLDIR of the hook (empty when
# skipped); FSL_RESULT_VERSION the first line of its etc/fslversion.
# shellcheck disable=SC2034 # read by main and by the test suite
FSL_RESULT_STATE=""
# shellcheck disable=SC2034 # read by main and by the test suite
FSL_RESULT_DIR=""
# shellcheck disable=SC2034 # read by main and by the test suite
FSL_RESULT_VERSION=""

# fsl_hook_activate / fsl_hook_deactivate ENV_PREFIX: print the paths of the
# hook scripts "conda activate" / "conda deactivate" source for swane-env.
fsl_hook_activate() {
    printf '%s\n' "$1/etc/conda/activate.d/swane-fsl.sh"
}

fsl_hook_deactivate() {
    printf '%s\n' "$1/etc/conda/deactivate.d/swane-fsl.sh"
}

# shell_quote TEXT: print TEXT as one single-quoted POSIX shell word.
shell_quote() {
    printf "'%s'\n" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

# hook_written_fsldir ENV_PREFIX: print the FSLDIR the activation hook of
# ENV_PREFIX sets, whether or not that directory still exists; return 1 if
# there is no hook or it holds no FSLDIR line written by write_fsl_hook.
hook_written_fsldir() {
    local file line
    file="$(fsl_hook_activate "$1")"
    [ -f "$file" ] || return 1
    line="$(sed -n "s/^    FSLDIR='\\(.*\\)'\$/\\1/p" "$file" | head -n 1)"
    [ -n "$line" ] || return 1
    printf '%s\n' "$line" | sed "s/'\\\\''/'/g"
}

# hook_fsldir ENV_PREFIX: print the FSLDIR of the activation hook if that
# directory holds an FSL (etc/fslversion); return 1 otherwise, so a hook to a
# deleted FSL counts as no FSL.
hook_fsldir() {
    local dir
    dir="$(hook_written_fsldir "$1")" || return 1
    [ -f "$dir/etc/fslversion" ] || return 1
    printf '%s\n' "$dir"
}

# find_existing_fsl ENV_PREFIX: print the first FSL (a directory with
# etc/fslversion) among $FSLDIR, the hook of ENV_PREFIX, ~/fsl and
# SWANE_SYSTEM_FSL_DIRS; return 1 if there is none. A shell started by
# "curl | bash" or the Linux menu has not read the user's rc files, so
# FSLDIR alone is not enough.
find_existing_fsl() {
    local dir hook_dir=""
    hook_dir="$(hook_fsldir "$1")" || hook_dir=""
    for dir in "${FSLDIR:-}" "$hook_dir" "$HOME/fsl"; do
        if [ -n "$dir" ] && [ -f "$dir/etc/fslversion" ]; then
            printf '%s\n' "$dir"
            return 0
        fi
    done
    # Word splitting is intended: the variable is a space-separated list.
    for dir in $SWANE_SYSTEM_FSL_DIRS; do
        if [ -f "$dir/etc/fslversion" ]; then
            printf '%s\n' "$dir"
            return 0
        fi
    done
    return 1
}

# fsl_version_of DIR: print the first line of DIR/etc/fslversion as written
# (FSL's own installer may append ":<build hash>").
fsl_version_of() {
    local line=""
    [ -f "$1/etc/fslversion" ] || return 1
    IFS= read -r line <"$1/etc/fslversion" || [ -n "$line" ] || return 1
    printf '%s\n' "$line"
}

# fsl_version_ge DIR MIN: return 0 if the FSL in DIR is release MIN or later.
# The first line of etc/fslversion is compared without anything after ":",
# number by number (see version_lt).
fsl_version_ge() {
    local dir="$1" min="$2" line
    [ -f "$dir/etc/fslversion" ] || return 1
    line="$(fsl_version_of "$dir")" || return 1
    line="$(printf '%s' "${line%%:*}" | tr -d ' \t\r')"
    [ -n "$line" ] || return 1
    ! version_lt "$line" "$min"
}

# is_installer_fsl DIR: return 0 if DIR is the FSL environment this installer
# created (it holds SWANE_FSL_MARKER).
is_installer_fsl() {
    [ -f "$1/$SWANE_FSL_MARKER" ]
}

# fsl_min_version ENV_PREFIX: print DependencyManager.MIN_FSL_VERSION of the
# SWANe installed in ENV_PREFIX (read by swane.utils.fsl_conda without
# importing SWANe's GUI); return 1 if it cannot be read.
fsl_min_version() {
    local out
    out="$(PYTHONNOUSERSITE=1 "$1/bin/python" -I -c 'from swane.utils.fsl_conda import min_fsl_version; print(min_fsl_version())' </dev/null)" || return 1
    case "$out" in
        "" | *[!0-9.]*) return 1 ;;
    esac
    printf '%s\n' "$out"
}

# fsl_license_notice: tell the user, before the licence is accepted, what
# installing FSL implies (in this installer's own words) and where the
# licence is.
fsl_license_notice() {
    log_info "FSL is free for non-commercial use only, under its own licence."
    log_info "Installing FSL means accepting the FSL licence: read it first at $FSL_LICENSE_URL"
}

# confirm_fsl_install: return 0 if FSL may be installed: the user answers yes
# to installing it (--yes does), reads the licence notice, then accepts the
# FSL licence by answering yes, with the answers of prompt_yes_no
# (read_yes_no; only --accept-fsl-license skips that, still after the
# notice; --yes never does). --no-fsl returns 1 without asking. Call it directly, not inside
# $(...): it reads the terminal.
confirm_fsl_install() {
    if [ "$NO_FSL" = "1" ]; then
        return 1
    fi
    if ! prompt_yes_no "Install a minimal FSL (FMRIB Software Library) for SWANe, in its own conda environment $SWANE_FSL_ENV_NAME?"; then
        return 1
    fi
    fsl_license_notice
    if [ "$ACCEPT_FSL_LICENSE" = "1" ]; then
        log_info "FSL licence accepted (--accept-fsl-license)"
        return 0
    fi
    log_info "Type yes to accept it, or no to install SWANe without FSL; press Ctrl+C to stop the installer."
    if read_yes_no "Type yes to accept the FSL licence, or no to decline it: " \
        "No terminal available to accept the FSL licence: rerun with --accept-fsl-license (or --no-fsl)" \
        "No answer to the FSL licence (end of input): rerun the installer and type yes or no, or rerun with --accept-fsl-license (or --no-fsl)"; then
        return 0
    fi
    log_info "FSL licence not accepted"
    return 1
}

# find_swane_fsl_env ROOT: find_env_prefix ROOT swane-fsl, with FSLDIR unset.
# find_env_prefix skips environments under $FSLDIR (an FSL install), and a
# shell where swane-env is active has FSLDIR set to swane-fsl itself by the
# hook: the lookup must still find it.
find_swane_fsl_env() (
    unset FSLDIR
    find_env_prefix "$1" "$SWANE_FSL_ENV_NAME"
)

# find_installer_fsl ROOT ENV_PREFIX: print the prefix of the swane-fsl
# environment this installer created, found through $FSLDIR or the hook of
# ENV_PREFIX (a directory with SWANE_FSL_MARKER), else by name in the conda
# environment list. Return 1 if there is none (a listed prefix that no longer
# exists counts as none), 2 if the list cannot be read, 3 (printing the
# prefix) if an environment of that name exists without the marker.
find_installer_fsl() {
    local root="$1" env_prefix="$2" dir hook_dir="" rc=0
    hook_dir="$(hook_written_fsldir "$env_prefix")" || hook_dir=""
    for dir in "${FSLDIR:-}" "$hook_dir"; do
        if [ -n "$dir" ] && is_installer_fsl "$dir"; then
            printf '%s\n' "$dir"
            return 0
        fi
    done
    dir="$(find_swane_fsl_env "$root")" || rc=$?
    case "$rc" in
        0) ;;
        1) return 1 ;;
        *) return 2 ;;
    esac
    [ -d "$dir" ] || return 1
    printf '%s\n' "$dir"
    if is_installer_fsl "$dir"; then
        return 0
    fi
    return 3
}

# fsl_executables ENV_PREFIX PREFIX: print, one per line, the names of the
# programs FSL's own packages installed in PREFIX/bin: the direct bin/<name>
# entries (no subdirectory, no leading dot) of every PREFIX/conda-meta record
# whose channel or package URL is FSL_CHANNEL. Programs of other packages
# (graphviz's "cluster", python, conda...) are never listed. The records are
# read by the Python of ENV_PREFIX, in isolated mode (the program comes on
# stdin).
fsl_executables() {
    PYTHONNOUSERSITE=1 "$1/bin/python" -I - "$FSL_CHANNEL" "$2" <<'EOF'
import glob
import json
import os
import sys

channel = sys.argv[1].rstrip("/")
names = set()
for path in sorted(glob.glob(os.path.join(sys.argv[2], "conda-meta", "*.json"))):
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    sources = [str(record.get(key) or "").rstrip("/") for key in ("channel", "url")]
    if not any(s == channel or s.startswith(channel + "/") for s in sources):
        continue
    for name in record.get("files") or ():
        parts = str(name).split("/")
        if (
            len(parts) == 2
            and parts[0] == "bin"
            and parts[1]
            and not parts[1].startswith(".")
            and not any(c.isspace() for c in parts[1])
        ):
            names.add(parts[1])
for name in sorted(names):
    print(name)
EOF
}

# create_fsl_wrappers ENV_PREFIX PREFIX: create FSL's command wrappers in
# PREFIX/share/fsl/bin (the only FSL directory the hook puts on PATH) for the
# programs of FSL's own packages (fsl_executables), with the createFSLWrapper
# of the fsl-installer package. Its exit status tells nothing (it is 0 also
# when nothing was created), so the FSL_REQUIRED_WRAPPERS (bet, flirt,
# fsl-cluster) are checked afterwards: die if one is missing.
create_fsl_wrappers() {
    local env_prefix="$1" prefix="$2" names tool
    local -a targets=()
    [ -x "$prefix/bin/createFSLWrapper" ] ||
        die "No createFSLWrapper in $prefix/bin (package fsl-installer): cannot create FSL's command wrappers"
    names="$(fsl_executables "$env_prefix" "$prefix")" ||
        die "Could not read the package records in $prefix/conda-meta"
    while IFS= read -r tool; do
        if [ -n "$tool" ]; then
            targets+=("$tool")
        fi
    done <<EOF
$names
EOF
    [ "${#targets[@]}" -gt 0 ] ||
        die "No program of FSL's packages found in $prefix/conda-meta"
    log_info "Creating FSL's command wrappers in $prefix/share/fsl/bin (${#targets[@]} programs)"
    FSLDIR="$prefix" PREFIX="$prefix" FSL_CREATE_WRAPPER_SCRIPTS=1 PYTHONNOUSERSITE=1 \
        "$prefix/bin/createFSLWrapper" "${targets[@]}" </dev/null >&2 ||
        die "createFSLWrapper failed in $prefix"
    # Word splitting is intended: the variable is a space-separated list.
    for tool in $FSL_REQUIRED_WRAPPERS; do
        if [ ! -f "$prefix/share/fsl/bin/$tool" ] || [ ! -x "$prefix/share/fsl/bin/$tool" ]; then
            die "createFSLWrapper did not create $prefix/share/fsl/bin/$tool"
        fi
    done
}

# install_or_update_fsl ROOT ENV_PREFIX [TARGET]: install the minimal FSL
# release SWANe needs (resolved by swane.utils.fsl_conda of the SWANe in
# ENV_PREFIX, fsl-installer included) into the swane-fsl environment of the
# conda ROOT: "conda install" into TARGET or the swane-fsl this installer made
# earlier, otherwise "conda create". Then create FSL's command wrappers
# (create_fsl_wrappers) and write etc/fslversion (FSL's packages do not) and
# the marker. Sets SWANE_FSL_PREFIX and SWANE_FSL_ACTION; prints nothing on
# stdout. Call it directly, not inside $(...).
install_or_update_fsl() {
    local root="$1" env_prefix="$2" target="${3:-}" output release specs prefix="" rc=0
    SWANE_FSL_PREFIX=""
    SWANE_FSL_ACTION=""
    log_info "Resolving the FSL release SWANe needs for this platform"
    output="$(PYTHONNOUSERSITE=1 "$env_prefix/bin/python" -I -m swane.utils.fsl_conda --format github </dev/null)" ||
        die "Could not resolve the FSL release to install (is fsl.fmrib.ox.ac.uk reachable?)"
    release="$(printf '%s\n' "$output" | sed -n 's/^release=//p' | head -n 1)"
    specs="$(printf '%s\n' "$output" | sed -n 's/^specs=//p' | head -n 1)"
    case "$release" in
        "" | *[!0-9.]*) die "The FSL resolver printed no valid release: $output" ;;
    esac
    [ -n "$specs" ] || die "The FSL resolver printed no packages for FSL $release"
    if [ -n "$target" ]; then
        prefix="$target"
    else
        prefix="$(find_installer_fsl "$root" "$env_prefix")" || rc=$?
        case "$rc" in
            0 | 1) ;;
            3)
                die "$SWANE_FSL_ENV_NAME exists in $prefix but is not marked as installed by this installer (a previous install may have failed): remove it with \"$(conda_exe "$root" || printf 'conda')\" env remove -p \"$prefix\" and rerun"
                ;;
            *) die "Could not list the conda environments of $root" ;;
        esac
    fi
    # Word splitting of the specs is intended (a space-separated list);
    # globbing is not.
    set -f
    if [ -n "$prefix" ]; then
        log_info "Updating FSL in $prefix to release $release"
        # shellcheck disable=SC2086
        conda_cmd "$root" install -y -p "$prefix" --override-channels --strict-channel-priority -c "$FSL_CHANNEL" -c conda-forge $specs </dev/null >&2 ||
            die "Could not update FSL in $prefix"
        SWANE_FSL_ACTION="updated"
    else
        log_info "Installing FSL $release into the conda environment $SWANE_FSL_ENV_NAME"
        # shellcheck disable=SC2086
        conda_create_env "$root" "$SWANE_FSL_ENV_NAME" --override-channels --strict-channel-priority -c "$FSL_CHANNEL" -c conda-forge $specs </dev/null >&2 ||
            die "Could not create the $SWANE_FSL_ENV_NAME environment"
        prefix="$(find_swane_fsl_env "$root")" ||
            die "conda does not list $SWANE_FSL_ENV_NAME after creating it"
        SWANE_FSL_ACTION="installed"
    fi
    set +f
    create_fsl_wrappers "$env_prefix" "$prefix"
    mkdir -p "$prefix/etc" || die "Could not create $prefix/etc"
    printf '%s\n' "$release" >"$prefix/etc/fslversion" || die "Could not write $prefix/etc/fslversion"
    : >"$prefix/$SWANE_FSL_MARKER" || die "Could not write $prefix/$SWANE_FSL_MARKER"
    SWANE_FSL_PREFIX="$prefix"
}

# write_fsl_hook ENV_PREFIX FSLDIR: write the activation hooks of swane-env.
# activate.d/swane-fsl.sh saves FSLDIR and FSLOUTPUTTYPE, exports FSLDIR and
# FSLOUTPUTTYPE=NIFTI_GZ, and puts FSL's command wrappers,
# $FSLDIR/share/fsl/bin, first on PATH (ahead of swane-env's own bin) unless
# that entry is already on PATH ahead of swane-env's bin; an entry of the
# user's that comes after it stays, and a copy goes first. $FSLDIR/bin (the
# bin of a whole conda environment: python, conda...) never goes on PATH,
# and nothing is removed from it. deactivate.d/swane-fsl.sh removes the
# entry again (its first occurrence), only if the activation added it, and
# restores the variables, unsetting those that were unset before. Both are POSIX sh, sourced by conda in the user's shell (bash,
# zsh...), and safe under "set -u".
write_fsl_hook() {
    local prefix="$1" dir="$2" quoted activate deactivate
    case "$dir" in
        *"
"*) die "The FSL directory name contains a newline: $dir" ;;
    esac
    quoted="$(shell_quote "$dir")"
    activate="$(fsl_hook_activate "$prefix")"
    deactivate="$(fsl_hook_deactivate "$prefix")"
    mkdir -p "$(dirname -- "$activate")" "$(dirname -- "$deactivate")" ||
        die "Could not create the activation hook directories of $prefix"
    {
        cat <<'EOF'
# Written by the SWANe installer (rerun it rather than editing this file).
# Sourced by "conda activate swane-env": points SWANe at FSL. Only FSL's
# command wrappers, $FSLDIR/share/fsl/bin, go on PATH, never $FSLDIR/bin
# (the bin of a whole conda environment, with its own python and conda).
# The entry goes first, ahead of swane-env's own bin, so an FSL wrapper wins
# over a program of the same name in swane-env (graphviz's "cluster"). An
# entry already on PATH ahead of swane-env's bin is left where it is; one
# after it (the user's profile set up this FSL, then conda put the env's bin
# in front of it) stays too, and a copy goes first. Nothing is removed.
if [ -z "${_SWANE_FSL_ACTIVE+x}" ]; then
    _SWANE_FSL_ACTIVE=1
    unset _SWANE_OLD_FSLDIR _SWANE_OLD_FSLOUTPUTTYPE _SWANE_FSL_ADDED
    if [ -n "${FSLDIR+x}" ]; then
        _SWANE_OLD_FSLDIR="$FSLDIR"
    fi
    if [ -n "${FSLOUTPUTTYPE+x}" ]; then
        _SWANE_OLD_FSLOUTPUTTYPE="$FSLOUTPUTTYPE"
    fi
EOF
        printf '    FSLDIR=%s\n' "$quoted"
        cat <<'EOF'
    FSLOUTPUTTYPE=NIFTI_GZ
    export FSLDIR FSLOUTPUTTYPE
    _SWANE_FSL_ENTRY="$FSLDIR/share/fsl/bin"
    # Put (a copy of) the entry first when it is absent, or when swane-env's
    # bin comes before its first occurrence (_SWANE_P: what precedes it).
    _SWANE_P=":${PATH-}:"
    _SWANE_P="${_SWANE_P%%":$_SWANE_FSL_ENTRY:"*}:"
    case ":${PATH-}:" in
        *":$_SWANE_FSL_ENTRY:"*)
            if [ -n "${CONDA_PREFIX-}" ] &&
                [ "${_SWANE_P#*":$CONDA_PREFIX/bin:"}" != "$_SWANE_P" ]; then
                # Only after swane-env's bin: a copy goes first.
                PATH="$_SWANE_FSL_ENTRY:$PATH"
                export PATH
                _SWANE_FSL_ADDED=1
            elif [ "${_SWANE_FSL_LEFT-}" = "$_SWANE_FSL_ENTRY" ]; then
                # Ahead of swane-env's bin: the user's own entry, left alone,
                # unless the deactivation just before removed it as ours
                # (conda reactivating swane-env exports a PATH computed
                # before deactivate.d ran, with the entry still in it): then
                # it is ours again.
                _SWANE_FSL_ADDED=1
            fi
            ;;
        *)
            PATH="$_SWANE_FSL_ENTRY${PATH:+:$PATH}"
            export PATH
            _SWANE_FSL_ADDED=1
            ;;
    esac
    unset _SWANE_FSL_LEFT _SWANE_P
fi
EOF
    } >"$activate" || die "Could not write $activate"
    cat >"$deactivate" <<'EOF' || die "Could not write $deactivate"
# Written by the SWANe installer (rerun it rather than editing this file).
# Sourced by "conda deactivate": undoes activate.d/swane-fsl.sh. conda may
# already have rewritten PATH (dropping swane-env's own bin) when this runs,
# so the current PATH is edited, never replaced by a saved one: only the
# $FSLDIR/share/fsl/bin entry the activation added goes, wherever it is now.
#
# Known limitation: when swane-env is replaced by another environment
# without stacking ("conda activate other" from inside swane-env), conda
# exports a PATH it computed before this script ran, so in that environment
# the FSL entry stays on PATH (with FSLDIR back to its previous value).
# _SWANE_FSL_LEFT names the entry removed here, so that the next activation
# of swane-env takes such a leftover entry as its own instead of leaving it
# behind on the following deactivation.
if [ -n "${_SWANE_FSL_ACTIVE+x}" ]; then
    if [ -n "${_SWANE_FSL_ADDED+x}" ] && [ -n "${_SWANE_FSL_ENTRY-}" ]; then
        # The first occurrence: the activation put the entry first.
        _SWANE_P=":${PATH-}:"
        case "$_SWANE_P" in
            *":$_SWANE_FSL_ENTRY:"*)
                _SWANE_P="${_SWANE_P%%":$_SWANE_FSL_ENTRY:"*}:${_SWANE_P#*":$_SWANE_FSL_ENTRY:"}"
                _SWANE_P="${_SWANE_P#:}"
                PATH="${_SWANE_P%:}"
                export PATH
                _SWANE_FSL_LEFT="$_SWANE_FSL_ENTRY"
                ;;
        esac
        unset _SWANE_P
    fi
    if [ -n "${_SWANE_OLD_FSLDIR+x}" ]; then
        FSLDIR="$_SWANE_OLD_FSLDIR"
        export FSLDIR
    else
        unset FSLDIR
    fi
    if [ -n "${_SWANE_OLD_FSLOUTPUTTYPE+x}" ]; then
        FSLOUTPUTTYPE="$_SWANE_OLD_FSLOUTPUTTYPE"
        export FSLOUTPUTTYPE
    else
        unset FSLOUTPUTTYPE
    fi
    unset _SWANE_FSL_ACTIVE _SWANE_FSL_ADDED _SWANE_FSL_ENTRY \
        _SWANE_OLD_FSLDIR _SWANE_OLD_FSLOUTPUTTYPE
fi
EOF
    log_info "FSL for $SWANE_ENV_NAME: FSLDIR=$dir (in $activate)"
}

# remove_stale_fsl_hook ENV_PREFIX: delete both hook files when the hook
# points at a directory that no longer holds FSL (e.g. swane-fsl removed by
# hand); a valid hook is kept.
remove_stale_fsl_hook() {
    local env_prefix="$1" activate deactivate dir
    activate="$(fsl_hook_activate "$env_prefix")"
    deactivate="$(fsl_hook_deactivate "$env_prefix")"
    if [ ! -e "$activate" ] && [ ! -e "$deactivate" ]; then
        return 0
    fi
    if hook_fsldir "$env_prefix" >/dev/null; then
        return 0
    fi
    dir="$(hook_written_fsldir "$env_prefix")" || dir="an unreadable FSLDIR"
    log_info "Removing the FSL activation hook of $SWANE_ENV_NAME: $dir no longer holds FSL"
    rm -f "$activate" "$deactivate"
}

# fsl_set_result STATE DIR: publish the FSL_RESULT_* globals.
fsl_set_result() {
    # shellcheck disable=SC2034 # read by main and by the test suite
    FSL_RESULT_STATE="$1"
    # shellcheck disable=SC2034 # read by main and by the test suite
    FSL_RESULT_DIR="$2"
    # shellcheck disable=SC2034 # read by main and by the test suite
    FSL_RESULT_VERSION=""
    if [ -n "$2" ]; then
        # shellcheck disable=SC2034 # read by main and by the test suite
        FSL_RESULT_VERSION="$(fsl_version_of "$2")" || FSL_RESULT_VERSION=""
    fi
}

# fsl_install_and_wire ROOT ENV_PREFIX [TARGET]: install_or_update_fsl, then
# point the hook at the result.
fsl_install_and_wire() {
    install_or_update_fsl "$@"
    write_fsl_hook "$2" "$SWANE_FSL_PREFIX"
    fsl_set_result "$SWANE_FSL_ACTION" "$SWANE_FSL_PREFIX"
}

# fsl_has_wrappers DIR: return 0 if the FSL in DIR has FSL's command wrappers
# (executable share/fsl/bin/<tool> for each FSL_REQUIRED_WRAPPERS tool): the
# hook puts only $FSLDIR/share/fsl/bin on PATH, never $FSLDIR/bin.
fsl_has_wrappers() {
    local tool
    # Word splitting is intended: the variable is a space-separated list.
    for tool in $FSL_REQUIRED_WRAPPERS; do
        if [ ! -f "$1/share/fsl/bin/$tool" ] || [ ! -x "$1/share/fsl/bin/$tool" ]; then
            return 1
        fi
    done
}

# fsl_unusable_reason DIR MIN: print why the FSL in DIR cannot be used as it
# is (fsl_use_dir returned 1 for it), as the end of "FSL <version> in DIR ...".
fsl_unusable_reason() {
    if fsl_version_ge "$1" "$2"; then
        printf '%s\n' "lacks the FSL command wrappers $FSL_REQUIRED_WRAPPERS (executables in $1/share/fsl/bin; SWANe puts only \$FSLDIR/share/fsl/bin on PATH)"
    else
        printf '%s\n' "is older than $2, the oldest release SWANe supports"
    fi
}

# fsl_use_dir ROOT ENV_PREFIX DIR MIN: wire the FSL in DIR when it is release
# MIN or later and has FSL's command wrappers (fsl_has_wrappers); update it
# first when it is this installer's own FSL, older or without wrappers.
# Return 1, doing nothing, for any other FSL.
fsl_use_dir() {
    local root="$1" env_prefix="$2" dir="$3" min="$4" version
    version="$(fsl_version_of "$dir")" || version="unknown"
    if fsl_version_ge "$dir" "$min" && fsl_has_wrappers "$dir"; then
        log_info "Using FSL $version in $dir"
        write_fsl_hook "$env_prefix" "$dir"
        fsl_set_result existing "$dir"
        return 0
    fi
    if is_installer_fsl "$dir"; then
        log_info "FSL $version in $dir (installed by this installer) $(fsl_unusable_reason "$dir" "$min"): updating it"
        fsl_install_and_wire "$root" "$env_prefix" "$dir"
        return 0
    fi
    return 1
}

# fsl_step ROOT ENV_PREFIX: the FSL step of the installer.
#   - no FSL found: ask (install + licence), install swane-fsl, hook to it;
#   - FSL >= MIN_FSL_VERSION with FSL's command wrappers
#     ($FSLDIR/share/fsl/bin/bet): hook to it, nothing installed;
#   - this installer's swane-fsl, older or without wrappers: update it
#     without asking;
#   - another FSL, older or without wrappers: warn, leave it untouched, ask,
#     install swane-fsl (unless the hook already points at this installer's
#     swane-fsl).
# Declined or --no-fsl: warn and write no hook (a stale one is removed);
# --no-fsl keeps a valid hook, reported as the existing FSL.
# Sets FSL_RESULT_*; call it directly, not inside $(...).
fsl_step() {
    local root="$1" env_prefix="$2" min found="" hook_dir="" version reason
    fsl_set_result "" ""
    if [ "$NO_FSL" = "1" ]; then
        remove_stale_fsl_hook "$env_prefix"
        if hook_dir="$(hook_fsldir "$env_prefix")"; then
            log_info "FSL not installed or updated (--no-fsl); $SWANE_ENV_NAME keeps using the FSL in $hook_dir"
            fsl_set_result existing "$hook_dir"
        else
            log_warn "$FSL_NEEDED_MESSAGE"
            fsl_set_result skipped ""
        fi
        return 0
    fi
    min="$(fsl_min_version "$env_prefix")" ||
        die "Could not read the minimum FSL version from SWANe in $env_prefix"
    found="$(find_existing_fsl "$env_prefix")" || found=""
    if [ -n "$found" ]; then
        if fsl_use_dir "$root" "$env_prefix" "$found" "$min"; then
            return 0
        fi
        version="$(fsl_version_of "$found")" || version="unknown"
        reason="$(fsl_unusable_reason "$found" "$min")"
        hook_dir="$(hook_fsldir "$env_prefix")" || hook_dir=""
        if [ -n "$hook_dir" ] && [ "$hook_dir" != "$found" ] && is_installer_fsl "$hook_dir"; then
            log_info "Leaving FSL $version in $found aside (it $reason): $SWANE_ENV_NAME uses the FSL this installer made in $hook_dir"
            fsl_use_dir "$root" "$env_prefix" "$hook_dir" "$min"
            return 0
        fi
        log_warn "FSL $version in $found $reason: it is left untouched, and a separate FSL can be installed for SWANe"
    fi
    if confirm_fsl_install; then
        fsl_install_and_wire "$root" "$env_prefix"
        return 0
    fi
    remove_stale_fsl_hook "$env_prefix"
    log_warn "$FSL_NEEDED_MESSAGE"
    fsl_set_result skipped ""
}

# ---------------------------------------------------------------------------
# FSL Metal tools (macOS Apple Silicon)
# ---------------------------------------------------------------------------
#
# fsl-metal (FSL_METAL_RELEASES_URL) ships Metal GPU ports of FSL tools as a
# signed .pkg whose own installer replaces FSL's eddy, bedpostx, topup...
# This installer never runs that .pkg: it verifies it, expands it without
# root and adds its tools to the FSL SWANe uses, leaving FSL's eddy and
# bedpostx the default:
#   bin/eddy_metal, bin/xfibres_gpu, bin/probtrackx2_gpu (as shipped),
#   bin/bedpostx_metal (its bedpostx script, whose Metal path runs
#   $FSLDIR/bin/xfibres_gpu; its bedpostx_gpu is not added: on Apple Silicon
#   it only execs $FSLDIR/bin/bedpostx, which here is FSL's classic one),
# a command wrapper for each in share/fsl/bin (unless FSL already has one,
# which runs the same $FSLDIR/bin/NAME), and the manifest etc/swane-fsl-metal
# (fsl_metal_stage), the only list rerun, rollback and removal act on.
# FSL has its own bin/xfibres_gpu (and may have bin/probtrackx2_gpu): the
# Metal script runs that name, so FSL's file is renamed (mv, never copied
# over: conda hard-links it to its package cache) to NAME_orig, and put back
# on removal. A conda update that rewrites NAME is seen by its SHA-256 and
# the tools are installed again on the next run.

# The command that prints the macOS version (overridable for tests).
SWANE_SW_VERS="${SWANE_SW_VERS-sw_vers}"
# The executables added to $FSLDIR/bin, and the payload file each comes from
# ("installed-name:payload-name", space-separated).
FSL_METAL_FILES="eddy_metal:eddy_metal xfibres_gpu:xfibres_gpu probtrackx2_gpu:probtrackx2_gpu bedpostx_metal:bedpostx"
# Those FSL may have too (FSL's own xfibres_gpu and probtrackx2_gpu): when
# present, FSL's file is renamed to NAME_orig (space-separated).
FSL_METAL_REPLACEABLE="xfibres_gpu probtrackx2_gpu"
# The manifest, relative to FSLDIR.
FSL_METAL_MANIFEST="etc/swane-fsl-metal"

# macos_version_ge MIN: return 0 if the macOS version ($SWANE_SW_VERS
# -productVersion) is MIN or later; 1 if older or unreadable.
macos_version_ge() {
    local version
    version="$("$SWANE_SW_VERS" -productVersion 2>/dev/null)" || return 1
    case "$version" in
        [0-9]*) ;;
        *) return 1 ;;
    esac
    ! version_lt "$version" "$1"
}

# fsl_metal_platform_ok: return 0 on macOS arm64 at FSL_METAL_MIN_MACOS or
# later, the only platform fsl-metal supports.
fsl_metal_platform_ok() {
    [ "$(uname -s)" = "Darwin" ] || return 1
    case "$(uname -m)" in
        arm64 | aarch64) ;;
        *) return 1 ;;
    esac
    macos_version_ge "$FSL_METAL_MIN_MACOS"
}

# fsl_metal_manifest FSLDIR: print the manifest path of the FSL in FSLDIR.
fsl_metal_manifest() {
    printf '%s/%s\n' "$1" "$FSL_METAL_MANIFEST"
}

# fsl_metal_manifest_version FSLDIR: print the version recorded in the
# manifest; return 1 if there is no manifest (or no version in it).
fsl_metal_manifest_version() {
    local manifest version
    manifest="$(fsl_metal_manifest "$1")"
    [ -f "$manifest" ] || return 1
    version="$(sed -n 's/^version=//p' "$manifest" | head -n 1)"
    [ -n "$version" ] || return 1
    printf '%s\n' "$version"
}

# fsl_metal_manifest_files FSLDIR: print the file= paths of the manifest,
# one per line, keeping only bin/NAME and share/fsl/bin/NAME for the NAMEs
# of FSL_METAL_FILES: removal must never reach a file this installer does
# not write (outside FSLDIR, or FSL's own), whatever the manifest holds.
# Prints nothing without a manifest.
fsl_metal_manifest_files() {
    local manifest line path entry name
    manifest="$(fsl_metal_manifest "$1")"
    [ -f "$manifest" ] || return 0
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            file=*) path="${line#file=}" ;;
            *) continue ;;
        esac
        for entry in $FSL_METAL_FILES; do
            name="${entry%%:*}"
            if [ "$path" = "bin/$name" ] || [ "$path" = "share/fsl/bin/$name" ]; then
                printf '%s\n' "$path"
                break
            fi
        done
    done <"$manifest"
}

# fsl_metal_in_manifest FSLDIR PATH: return 0 if PATH (relative to FSLDIR)
# is listed in the manifest.
fsl_metal_in_manifest() {
    local files
    # Not "| grep -q": grep stops reading at the first match, and under
    # pipefail the writer's SIGPIPE would turn a match into a failure.
    files="$(fsl_metal_manifest_files "$1")"
    printf '%s\n' "$files" | grep -xF -- "$2" >/dev/null
}

# fsl_metal_manifest_replaced FSLDIR: print the replaced= paths of the
# manifest (FSL files renamed to PATH_orig), one per line, keeping only
# bin/NAME for the NAMEs of FSL_METAL_REPLACEABLE.
fsl_metal_manifest_replaced() {
    local manifest line path name
    manifest="$(fsl_metal_manifest "$1")"
    [ -f "$manifest" ] || return 0
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            replaced=*) path="${line#replaced=}" ;;
            *) continue ;;
        esac
        for name in $FSL_METAL_REPLACEABLE; do
            if [ "$path" = "bin/$name" ]; then
                printf '%s\n' "$path"
                break
            fi
        done
    done <"$manifest"
}

# fsl_metal_is_replaced FSLDIR PATH: return 0 if the manifest records PATH
# as an FSL file renamed to PATH_orig.
fsl_metal_is_replaced() {
    local paths
    paths="$(fsl_metal_manifest_replaced "$1")"
    printf '%s\n' "$paths" | grep -xF -- "$2" >/dev/null
}

# fsl_metal_manifest_sha FSLDIR PATH: print the SHA-256 the manifest records
# for PATH (empty if none).
fsl_metal_manifest_sha() {
    local manifest line
    manifest="$(fsl_metal_manifest "$1")"
    [ -f "$manifest" ] || return 0
    while IFS= read -r line || [ -n "$line" ]; do
        case "$line" in
            "sha256=$2 "*)
                printf '%s\n' "${line#"sha256=$2 "}"
                return 0
                ;;
        esac
    done <"$manifest"
}

# fsl_metal_is_ours FSLDIR PATH: return 0 if $FSLDIR/PATH is the file this
# installer wrote there: its SHA-256 is the one the manifest records.
fsl_metal_is_ours() {
    local expected actual
    expected="$(fsl_metal_manifest_sha "$1" "$2")"
    [ -n "$expected" ] && [ -f "$1/$2" ] || return 1
    actual="$(sha256_of "$1/$2")" || return 1
    [ "$expected" = "$actual" ]
}

# fsl_metal_upstream_present FSLDIR: return 0 if fsl-metal's own package was
# installed into FSLDIR: its bin/eddy_metal without our manifest listing it,
# or FSL's bedpostx replaced by its Metal version (files FSL never has: FSL
# has its own xfibres_gpu, and may have probtrackx2_gpu). Prints the file
# that gave it away.
fsl_metal_upstream_present() {
    if [ -e "$1/bin/eddy_metal" ] && ! fsl_metal_in_manifest "$1" "bin/eddy_metal"; then
        printf '%s\n' "$1/bin/eddy_metal"
        return 0
    fi
    if [ -f "$1/bin/bedpostx" ] && grep -F 'Metal GPU Fast Path' "$1/bin/bedpostx" >/dev/null; then
        printf '%s\n' "$1/bin/bedpostx"
        return 0
    fi
    return 1
}

# fsl_metal_needs_privileges FSLDIR: return 0 if writing the tools into
# FSLDIR needs root: we are not root and one of bin, share/fsl/bin and etc
# is not writable by us.
fsl_metal_needs_privileges() {
    local dir
    is_root && return 1
    for dir in bin share/fsl/bin etc; do
        if [ ! -w "$1/$dir" ]; then
            return 0
        fi
    done
    return 1
}

# fsl_metal_fetch WORKDIR: download the pinned fsl-metal package into
# WORKDIR, check its SHA-256 (FSL_METAL_SHA256) and its Developer ID
# Installer signature (team FSL_METAL_TEAM_ID, through pkgutil, which also
# checks the chain up to Apple), expand it without root and print the
# directory holding its payload. On failure write the reason to
# WORKDIR/error and return 1. Meant for $(...): it never prompts or dies,
# and a warning logged inside $(...) would be lost from the summary, so the
# caller logs WORKDIR/error.
fsl_metal_fetch() {
    local work="$1" url pkg expected actual signature payload="" dir entry name
    url="$FSL_METAL_RELEASES_URL/download/$FSL_METAL_RELEASE_TAG/fsl_metal_$FSL_METAL_VERSION.pkg"
    pkg="$work/fsl_metal.pkg"
    log_info "Downloading $url"
    if ! download "$url" "$pkg" >&2; then
        printf 'could not download %s\n' "$url" >"$work/error"
        return 1
    fi
    expected="$FSL_METAL_SHA256"
    actual="$(sha256_of "$pkg" | tr 'A-F' 'a-f')" || actual=""
    if [ "$expected" != "$actual" ]; then
        printf "checksum mismatch for %s (expected '%s', got '%s')\n" "$url" "$expected" "$actual" >"$work/error"
        return 1
    fi
    if ! signature="$(pkgutil --check-signature "$pkg" 2>&1)" ||
        ! printf '%s\n' "$signature" | grep -F 'signed by a developer certificate issued by Apple' >/dev/null ||
        ! printf '%s\n' "$signature" | grep -E "Developer ID Installer: .*\\($FSL_METAL_TEAM_ID\\)" >/dev/null; then
        printf 'the package signature is not the Developer ID Installer of team %s\n' "$FSL_METAL_TEAM_ID" >"$work/error"
        return 1
    fi
    if ! pkgutil --expand-full "$pkg" "$work/expanded" >&2; then
        printf 'could not expand %s\n' "$pkg" >"$work/error"
        return 1
    fi
    for dir in "$work"/expanded/*.pkg/Payload; do
        if [ -d "$dir" ]; then
            if [ -n "$payload" ]; then
                printf 'the package holds more than one payload\n' >"$work/error"
                return 1
            fi
            payload="$dir"
        fi
    done
    if [ -z "$payload" ]; then
        printf 'the package holds no payload\n' >"$work/error"
        return 1
    fi
    for entry in $FSL_METAL_FILES; do
        name="${entry#*:}"
        if [ ! -f "$payload/$name" ]; then
            printf 'the package payload has no %s\n' "$name" >"$work/error"
            return 1
        fi
    done
    printf '%s\n' "$payload"
}

# fsl_metal_stage PAYLOAD STAGE FSLDIR: lay out in STAGE (a new directory)
# exactly the files to write into FSLDIR, at their paths relative to FSLDIR:
# the executables of FSL_METAL_FILES from PAYLOAD (an expanded package) in
# bin, a command wrapper for each in share/fsl/bin (it execs
# $FSLDIR/bin/NAME, like the wrappers FSL makes for its binaries) unless
# FSLDIR has one this installer did not write, and the manifest:
#   version=VERSION
#   file=PATH          each file written (bin, then share/fsl/bin)
#   sha256=PATH HEX    the SHA-256 of each bin file written
#   replaced=bin/NAME  an FSL file there (FSL_METAL_REPLACEABLE), renamed
#                      to bin/NAME_orig
fsl_metal_stage() {
    local payload="$1" stage="$2" fsldir="$3" entry name source manifest sha
    mkdir -p "$stage/bin" "$stage/share/fsl/bin" "$stage/etc" || return 1
    manifest="$stage/$FSL_METAL_MANIFEST"
    printf 'version=%s\n' "$FSL_METAL_VERSION" >"$manifest" || return 1
    for entry in $FSL_METAL_FILES; do
        name="${entry%%:*}"
        source="${entry#*:}"
        cp "$payload/$source" "$stage/bin/$name" || return 1
        chmod 0755 "$stage/bin/$name" || return 1
        printf 'file=bin/%s\n' "$name" >>"$manifest" || return 1
    done
    for entry in $FSL_METAL_FILES; do
        name="${entry%%:*}"
        if { [ -e "$fsldir/share/fsl/bin/$name" ] || [ -L "$fsldir/share/fsl/bin/$name" ]; } &&
            ! fsl_metal_in_manifest "$fsldir" "share/fsl/bin/$name"; then
            continue
        fi
        printf '#!/usr/bin/env bash\nexec %s "$@"\n' "$(shell_quote "$fsldir/bin/$name")" \
            >"$stage/share/fsl/bin/$name" || return 1
        chmod 0755 "$stage/share/fsl/bin/$name" || return 1
        printf 'file=share/fsl/bin/%s\n' "$name" >>"$manifest" || return 1
    done
    for entry in $FSL_METAL_FILES; do
        name="${entry%%:*}"
        sha="$(sha256_of "$stage/bin/$name")" || return 1
        printf 'sha256=bin/%s %s\n' "$name" "$sha" >>"$manifest" || return 1
    done
    for name in $FSL_METAL_REPLACEABLE; do
        if fsl_metal_is_replaced "$fsldir" "bin/$name" ||
            { { [ -e "$fsldir/bin/$name" ] || [ -L "$fsldir/bin/$name" ]; } &&
                ! fsl_metal_in_manifest "$fsldir" "bin/$name"; }; then
            printf 'replaced=bin/%s\n' "$name" >>"$manifest" || return 1
        fi
    done
    chmod 0644 "$manifest"
}

# fsl_metal_as PRIVILEGED CMD ARGS...: run CMD through run_privileged when
# PRIVILEGED is 1, directly otherwise.
fsl_metal_as() {
    local privileged="$1"
    shift
    if [ "$privileged" = "1" ]; then
        run_privileged "$@"
    else
        "$@"
    fi
}

# fsl_metal_privileged FSLDIR: print 1 if writing into FSLDIR needs
# administrator rights, else 0; return 1 (printing the reason) when they
# are needed but cannot be had (no sudo).
fsl_metal_privileged() {
    if ! fsl_metal_needs_privileges "$1"; then
        printf '0\n'
        return 0
    fi
    if ! can_run_privileged; then
        printf 'administrator rights are needed to write into %s, but sudo is not available\n' "$1"
        return 1
    fi
    log_info "Administrator rights (sudo) are needed to write into $1"
    # Asked once, before any write: a refused password stops here instead
    # of failing (and asking again) on every command.
    if ! run_privileged true </dev/null >&2; then
        printf 'administrator rights to write into %s were not granted\n' "$1"
        return 1
    fi
    printf '1\n'
}

# fsl_metal_unwrite PRIVILEGED FSLDIR PATHS [MOVED]: best-effort undo of a
# failed copy: remove PATHS, then put each FSL file of MOVED (renamed to
# PATH_orig) back. Both newline-separated, relative to FSLDIR.
fsl_metal_unwrite() {
    local privileged="$1" fsldir="$2" path
    while IFS= read -r path; do
        if [ -n "$path" ]; then
            fsl_metal_as "$privileged" rm -f "$fsldir/$path" >/dev/null 2>&1 || true
        fi
    done <<UNWRITE
$3
UNWRITE
    while IFS= read -r path; do
        if [ -n "$path" ]; then
            fsl_metal_as "$privileged" rm -f "$fsldir/$path" >/dev/null 2>&1 || true
            fsl_metal_as "$privileged" mv "$fsldir/${path}_orig" "$fsldir/$path" >/dev/null 2>&1 || true
        fi
    done <<MOVED
${4:-}
MOVED
}

# fsl_metal_copy STAGE FSLDIR: copy the files fsl_metal_stage laid out in
# STAGE into FSLDIR, the manifest first, through sudo when FSLDIR is not
# writable by the user (the new files then get the owner of $FSLDIR/bin).
# An FSL file the stage manifest marks replaced= is renamed to PATH_orig
# first (mv: the file conda hard-links to its package cache is never
# written to); any other file the manifest of FSLDIR does not list is never
# overwritten. On failure print the reason, undo what it did and return 1.
fsl_metal_copy() {
    local stage="$1" fsldir="$2" privileged owner="" path paths written="" moved="" mode
    local replaced to_move=""
    # The manifest first: if the copy is interrupted, the files already
    # written are listed, so a rerun repairs or removes them.
    paths="$FSL_METAL_MANIFEST
$(fsl_metal_manifest_files "$stage")"
    replaced="$(fsl_metal_manifest_replaced "$stage")"
    while IFS= read -r path; do
        [ -n "$path" ] || continue
        [ "$path" != "$FSL_METAL_MANIFEST" ] || continue
        if fsl_metal_in_manifest "$fsldir" "$path"; then
            continue
        fi
        if printf '%s\n' "$replaced" | grep -xF -- "$path" >/dev/null; then
            if [ -e "$fsldir/${path}_orig" ] || [ -L "$fsldir/${path}_orig" ]; then
                printf '%s_orig already exists in %s and was not made by this installer\n' "$path" "$fsldir"
                return 1
            fi
            if [ -e "$fsldir/$path" ] || [ -L "$fsldir/$path" ]; then
                to_move="$to_move
$path"
            fi
            continue
        fi
        if [ -e "$fsldir/$path" ] || [ -L "$fsldir/$path" ]; then
            printf '%s already exists in %s and was not added by this installer\n' "$path" "$fsldir"
            return 1
        fi
    done <<PATHS
$paths
PATHS
    if ! privileged="$(fsl_metal_privileged "$fsldir")"; then
        printf '%s\n' "$privileged"
        return 1
    fi
    if [ "$privileged" = "1" ]; then
        owner="$(stat -f '%u:%g' "$fsldir/bin")" || owner=""
    fi
    while IFS= read -r path; do
        [ -n "$path" ] || continue
        mode=0755
        if [ "$path" = "$FSL_METAL_MANIFEST" ]; then
            mode=0644
        fi
        # Decided before the manifest was written (it lists PATH now).
        if printf '%s\n' "$to_move" | grep -xF -- "$path" >/dev/null; then
            if ! fsl_metal_as "$privileged" mv "$fsldir/$path" "$fsldir/${path}_orig"; then
                printf 'could not rename %s/%s to %s_orig\n' "$fsldir" "$path" "$path"
                fsl_metal_unwrite "$privileged" "$fsldir" "$written" "$moved"
                return 1
            fi
            moved="$moved
$path"
        fi
        if fsl_metal_as "$privileged" mkdir -p "$(dirname "$fsldir/$path")" &&
            fsl_metal_as "$privileged" cp "$stage/$path" "$fsldir/$path" &&
            fsl_metal_as "$privileged" chmod "$mode" "$fsldir/$path" &&
            { [ -z "$owner" ] || fsl_metal_as "$privileged" chown "$owner" "$fsldir/$path"; }; then
            written="$written
$path"
            if have_command xattr; then
                fsl_metal_as "$privileged" xattr -d com.apple.quarantine "$fsldir/$path" >/dev/null 2>&1 || true
            fi
        else
            printf 'could not write %s/%s\n' "$fsldir" "$path"
            if [ -e "$fsldir/$path" ]; then
                written="$written
$path"
            fi
            fsl_metal_unwrite "$privileged" "$fsldir" "$written" "$moved"
            return 1
        fi
    done <<PATHS
$paths
PATHS
}

# fsl_metal_remove FSLDIR: delete the files the manifest of FSLDIR lists
# (fsl_metal_manifest_files: never a path outside FSLDIR) and put back each
# FSL file it renamed to PATH_orig, then delete the manifest, through sudo
# when FSLDIR is not writable by the user. A replaced PATH that is no longer
# ours (an FSL update rewrote it) is FSL's newer file: it stays and the
# older PATH_orig goes. Nothing to do without a manifest. On failure print
# the reason and return 1.
fsl_metal_remove() {
    local fsldir="$1" manifest privileged path failed=0
    manifest="$(fsl_metal_manifest "$fsldir")"
    [ -f "$manifest" ] || return 0
    if ! privileged="$(fsl_metal_privileged "$fsldir")"; then
        printf '%s\n' "$privileged"
        return 1
    fi
    while IFS= read -r path; do
        [ -n "$path" ] || continue
        if fsl_metal_is_replaced "$fsldir" "$path"; then
            if [ -e "$fsldir/$path" ] && ! fsl_metal_is_ours "$fsldir" "$path"; then
                if [ -e "$fsldir/${path}_orig" ] || [ -L "$fsldir/${path}_orig" ]; then
                    fsl_metal_as "$privileged" rm -f "$fsldir/${path}_orig" || failed=1
                fi
                continue
            fi
            if [ -e "$fsldir/$path" ] || [ -L "$fsldir/$path" ]; then
                fsl_metal_as "$privileged" rm -f "$fsldir/$path" || failed=1
            fi
            if [ -e "$fsldir/${path}_orig" ] || [ -L "$fsldir/${path}_orig" ]; then
                fsl_metal_as "$privileged" mv "$fsldir/${path}_orig" "$fsldir/$path" || failed=1
            fi
            continue
        fi
        if [ -e "$fsldir/$path" ] || [ -L "$fsldir/$path" ]; then
            fsl_metal_as "$privileged" rm -f "$fsldir/$path" || failed=1
        fi
    done <<FILES
$(fsl_metal_manifest_files "$fsldir")
FILES
    if [ "$failed" = "1" ]; then
        printf 'could not remove every FSL Metal file listed in %s\n' "$manifest"
        return 1
    fi
    if ! fsl_metal_as "$privileged" rm -f "$manifest"; then
        printf 'could not remove %s\n' "$manifest"
        return 1
    fi
}

# run_with_timeout SECONDS CMD ARGS...: run CMD (stdin from /dev/null, its
# stderr merged into stdout) and kill it after SECONDS; return its exit
# status, or 124 when it was killed for taking too long. macOS has no
# "timeout" command. Interrupted (Ctrl-C, or a TERM to its process group),
# it kills CMD and its watcher, removes its temporary file and exits 130
# (143 for TERM): a background CMD would otherwise ignore Ctrl-C and outlive
# the installer.
run_with_timeout() {
    local seconds="$1" pid="" watcher="" status=0 out traps
    shift
    # Output through a file, not the caller's pipe: a child CMD started and
    # that outlives the kill must not keep the caller's $(...) waiting.
    out="$(mktemp "${TMPDIR:-/tmp}/swane-run.XXXXXX")" || return 1
    traps="$(trap -p INT TERM)"
    trap 'run_with_timeout_stop "$pid" "$watcher" "$out"; exit 130' INT
    trap 'run_with_timeout_stop "$pid" "$watcher" "$out"; exit 143' TERM
    "$@" </dev/null >"$out" 2>&1 &
    pid=$!
    # The watcher's own output goes nowhere: a leftover "sleep" holding the
    # caller's $(...) pipe open would make it wait for the whole delay.
    (sleep "$seconds" && kill -9 "$pid") >/dev/null 2>&1 &
    watcher=$!
    wait "$pid" || status=$?
    trap - INT TERM
    eval "$traps"
    cat "$out"
    rm -f "$out"
    if kill -0 "$watcher" 2>/dev/null; then
        kill "$watcher" 2>/dev/null || true
        wait "$watcher" 2>/dev/null || true
        return "$status"
    fi
    wait "$watcher" 2>/dev/null || true
    return 124
}

# run_with_timeout_stop PID WATCHER FILE: kill PID and WATCHER (either may
# be empty or gone) and remove FILE.
run_with_timeout_stop() {
    if [ -n "$1" ]; then
        kill -9 "$1" 2>/dev/null || true
    fi
    if [ -n "$2" ]; then
        kill "$2" 2>/dev/null || true
    fi
    rm -f "$3"
}

# fsl_metal_check FSLDIR: return 0 if the FSL Metal tools in FSLDIR can run
# with that FSL: every file of FSL_METAL_FILES and its wrapper is there and
# executable, each bin file whose SHA-256 the manifest records still has it
# (an FSL update may rewrite a replaced one), each Metal binary, run with no arguments and FSLDIR set,
# exits on its own (within FSL_METAL_CHECK_TIMEOUT seconds, default 30)
# without a dynamic loader error or a signal (a usage message and any other
# exit status are fine: no GPU work is started); and every $FSLDIR/bin tool
# bedpostx_metal names exists. Otherwise print one line saying what failed
# and return 1.
fsl_metal_check() {
    local fsldir="$1" timeout="${FSL_METAL_CHECK_TIMEOUT:-30}" name output status entry tool path
    for entry in $FSL_METAL_FILES; do
        name="${entry%%:*}"
        for path in "bin/$name" "share/fsl/bin/$name"; do
            if [ ! -f "$fsldir/$path" ] || [ ! -x "$fsldir/$path" ]; then
                printf '%s: missing from %s\n' "$path" "$fsldir"
                return 1
            fi
        done
        if [ -n "$(fsl_metal_manifest_sha "$fsldir" "bin/$name")" ] &&
            ! fsl_metal_is_ours "$fsldir" "bin/$name"; then
            printf 'bin/%s: no longer the FSL Metal file in %s (rewritten by an FSL update?)\n' "$name" "$fsldir"
            return 1
        fi
    done
    for name in eddy_metal xfibres_gpu probtrackx2_gpu; do
        status=0
        output="$(FSLDIR="$fsldir" run_with_timeout "$timeout" "$fsldir/bin/$name")" || status=$?
        case "$output" in
            *"Library not loaded"* | *"image not found"* | *"Symbol not found"*)
                printf '%s: %s\n' "$name" "$(printf '%s\n' "$output" |
                    grep -E 'Library not loaded|image not found|Symbol not found' | head -n 1)"
                return 1
                ;;
        esac
        if [ "$status" = "124" ]; then
            printf '%s: timed out after %s seconds\n' "$name" "$timeout"
            return 1
        fi
        # 128 + a signal number (1-31): it crashed. Other statuses, 255
        # (exit(-1)) included, are a program's own choice.
        if [ "$status" -gt 128 ] && [ "$status" -lt 160 ]; then
            printf '%s: killed by signal %s\n' "$name" "$((status - 128))"
            return 1
        fi
    done
    # ${FSLDIR}/bin/NAME and $FSLDIR/bin/NAME.
    while IFS= read -r entry; do
        [ -n "$entry" ] || continue
        tool="${entry##*/}"
        if [ ! -x "$fsldir/bin/$tool" ]; then
            # shellcheck disable=SC2016 # a literal $FSLDIR in the message
            printf 'bedpostx_metal: it runs $FSLDIR/bin/%s, which is not in %s/bin\n' "$tool" "$fsldir"
            return 1
        fi
    done <<TOOLS
$(grep -oE '\$\{?FSLDIR\}?/bin/[A-Za-z0-9_.+-]+' "$fsldir/bin/bedpostx_metal" | sort -u)
TOOLS
}

# Set by fsl_metal_step for the summary: FSL_METAL_RESULT_STATE is
# installed, existing, existing-upstream, removed, skipped or failed (empty:
# not a platform fsl-metal supports, no summary line); FSL_METAL_RESULT_VERSION
# the fsl-metal version, "-" when none applies.
# shellcheck disable=SC2034 # read by print_summary and by the test suite
FSL_METAL_RESULT_STATE=""
# shellcheck disable=SC2034 # read by print_summary and by the test suite
FSL_METAL_RESULT_VERSION=""

fsl_metal_set_result() {
    FSL_METAL_RESULT_STATE="$1"
    FSL_METAL_RESULT_VERSION="$2"
}

# fsl_metal_install FSLDIR: download, verify and add the FSL Metal tools to
# FSLDIR, then check them. Tools of this installer already in FSLDIR (another
# version, or broken) are removed only once the new ones are downloaded and
# verified: a failed download leaves them as they were. On any later failure
# nothing of them is left in FSLDIR. FSL_METAL_FAILURE says why and the
# status is 1 (2 when the check failed: the tools do not run with that FSL;
# 3 when, after that, they could not all be removed). Call it directly, not
# inside $(...).
FSL_METAL_FAILURE=""
fsl_metal_install() {
    local fsldir="$1" work payload reason
    FSL_METAL_FAILURE=""
    if ! work="$(mktemp -d "${TMPDIR:-/tmp}/swane-fsl-metal.XXXXXX")"; then
        FSL_METAL_FAILURE="could not create a temporary directory"
        return 1
    fi
    if ! payload="$(fsl_metal_fetch "$work")"; then
        FSL_METAL_FAILURE="$(cat "$work/error" 2>/dev/null || printf 'the download failed')"
        rm -rf "$work"
        return 1
    fi
    if ! fsl_metal_stage "$payload" "$work/stage" "$fsldir"; then
        FSL_METAL_FAILURE="could not prepare the files to install"
        rm -rf "$work"
        return 1
    fi
    if fsl_metal_manifest_version "$fsldir" >/dev/null; then
        if ! reason="$(fsl_metal_remove "$fsldir")"; then
            FSL_METAL_FAILURE="the old FSL Metal tools could not be removed: $reason"
            rm -rf "$work"
            return 1
        fi
    fi
    log_info "Adding the FSL Metal tools $FSL_METAL_VERSION to $fsldir"
    if ! reason="$(fsl_metal_copy "$work/stage" "$fsldir")"; then
        FSL_METAL_FAILURE="$reason"
        rm -rf "$work"
        return 1
    fi
    rm -rf "$work"
    if ! reason="$(fsl_metal_check "$fsldir")"; then
        FSL_METAL_FAILURE="$reason"
        if ! reason="$(fsl_metal_remove "$fsldir")"; then
            FSL_METAL_FAILURE="$FSL_METAL_FAILURE; $reason"
            return 3
        fi
        return 2
    fi
}

# fsl_metal_offer FSLDIR: return 0 if the user wants the FSL Metal tools in
# FSLDIR: --fsl-metal says yes; --yes alone says no (they are experimental
# third-party tools: never installed without being asked for); otherwise
# the question, with no default (read_yes_no). Call it directly.
fsl_metal_offer() {
    local fsldir="$1"
    if [ "$FSL_METAL" = "1" ]; then
        log_info "Installing the FSL Metal tools (--fsl-metal)"
        return 0
    fi
    if [ "$ASSUME_YES" = "1" ]; then
        log_info "--yes does not install the FSL Metal tools: rerun with --fsl-metal to add them"
        return 1
    fi
    log_info "This Mac can use the FSL Metal GPU tools of fsl-metal (https://github.com/neurolabusc/fsl-metal):"
    log_info "experimental third-party ports of FSL's eddy, xfibres and probtrackx2 to Apple's Metal, under the FSL licence (non-commercial use only)."
    log_info "They are added next to the FSL in $fsldir as eddy_metal, xfibres_gpu, probtrackx2_gpu and bedpostx_metal; FSL's classic tools stay the default and SWANe keeps using them."
    log_info "FSL's own xfibres_gpu (and probtrackx2_gpu, if any) is kept as xfibres_gpu_orig and put back by --remove-fsl-metal."
    if fsl_metal_needs_privileges "$fsldir"; then
        log_info "$fsldir is not writable by you: administrator rights (sudo) will be asked."
    fi
    read_yes_no "Install the FSL Metal GPU tools alongside the FSL in $fsldir? [yes/no] " \
        "No terminal available to answer the FSL Metal question: rerun with --fsl-metal or --no-fsl-metal" \
        "No answer to the FSL Metal question (end of input): rerun the installer and type yes or no, or rerun with --fsl-metal or --no-fsl-metal"
}

# fsl_metal_step: the FSL Metal step, after fsl_step, on macOS arm64 at
# FSL_METAL_MIN_MACOS or later only, for the FSL SWANe uses
# (FSL_RESULT_DIR: swane-fsl or the user's own):
#   --remove-fsl-metal: remove what the manifest lists;
#   --no-fsl-metal: nothing (an installed copy stays);
#   installed at the pinned version and working: nothing asked;
#   installed but stale or broken (e.g. after an FSL update): reinstalled
#   without asking (a warning instead when FSLDIR needs sudo and there is
#   none);
#   fsl-metal's own package installed in that FSL: left as it is;
#   FSLDIR not writable by us and no sudo: not offered (--fsl-metal: a
#   warning);
#   otherwise offered (fsl_metal_offer) and installed.
# Sets FSL_METAL_RESULT_*; call it directly, not inside $(...).
fsl_metal_step() {
    local fsldir="$FSL_RESULT_DIR" reason status found option=""
    fsl_metal_set_result "" ""
    if ! fsl_metal_platform_ok; then
        if [ "$(uname -s)" = "Darwin" ]; then
            case "$(uname -m)" in
                arm64 | aarch64)
                    log_info "The FSL Metal tools need macOS $FSL_METAL_MIN_MACOS or later: not offered"
                    ;;
            esac
        fi
        # An option given here does nothing: say so, without failing (the
        # same command line may be used on every machine).
        if [ "$FSL_METAL" = "1" ]; then
            option="--fsl-metal"
        elif [ "$NO_FSL_METAL" = "1" ]; then
            option="--no-fsl-metal"
        elif [ "$REMOVE_FSL_METAL" = "1" ]; then
            option="--remove-fsl-metal"
        fi
        if [ -n "$option" ]; then
            log_info "$option ignored: the FSL Metal tools need macOS $FSL_METAL_MIN_MACOS or later on Apple Silicon"
        fi
        return 0
    fi
    if [ "$NO_FSL" = "1" ]; then
        log_info "FSL not configured (--no-fsl): the FSL Metal tools are not offered"
        fsl_metal_set_result skipped -
        return 0
    fi
    if [ -z "$fsldir" ]; then
        log_info "No FSL for SWANe: the FSL Metal tools are not offered"
        fsl_metal_set_result skipped -
        return 0
    fi
    if [ "$REMOVE_FSL_METAL" = "1" ]; then
        if ! fsl_metal_manifest_version "$fsldir" >/dev/null; then
            log_info "No FSL Metal tools of this installer in $fsldir: nothing to remove"
            fsl_metal_set_result skipped -
        elif reason="$(fsl_metal_remove "$fsldir")"; then
            log_info "Removed the FSL Metal tools from $fsldir"
            fsl_metal_set_result removed "$FSL_METAL_VERSION"
        else
            log_warn "The FSL Metal tools could not be removed from $fsldir: $reason"
            fsl_metal_set_result failed "$FSL_METAL_VERSION"
        fi
        return 0
    fi
    if [ "$NO_FSL_METAL" = "1" ]; then
        fsl_metal_set_result skipped -
        return 0
    fi
    if fsl_metal_manifest_version "$fsldir" >/dev/null; then
        if [ "$(fsl_metal_manifest_version "$fsldir")" = "$FSL_METAL_VERSION" ] &&
            fsl_metal_check "$fsldir" >/dev/null; then
            log_info "FSL Metal tools $FSL_METAL_VERSION already installed in $fsldir"
            fsl_metal_set_result existing "$FSL_METAL_VERSION"
            return 0
        fi
        if fsl_metal_needs_privileges "$fsldir" && ! can_run_privileged; then
            log_warn "The FSL Metal tools in $fsldir need reinstalling (another version, or they no longer run with this FSL), but $fsldir is not writable by you and sudo is not available: rerun as its owner"
            fsl_metal_set_result failed "$FSL_METAL_VERSION"
            return 0
        fi
        log_info "Reinstalling the FSL Metal tools in $fsldir (another version, or they no longer run with this FSL)"
    elif found="$(fsl_metal_upstream_present "$fsldir")"; then
        log_info "fsl-metal's own package is already installed in $fsldir (found $found): left as it is"
        fsl_metal_set_result existing-upstream -
        return 0
    elif fsl_metal_needs_privileges "$fsldir" && ! can_run_privileged; then
        # No question that promises sudo, and nothing downloaded, when the
        # tools could not be written anyway.
        if [ "$FSL_METAL" = "1" ]; then
            log_warn "The FSL Metal tools were not installed: $fsldir is not writable by you and sudo is not available"
            fsl_metal_set_result failed "$FSL_METAL_VERSION"
        else
            log_info "The FSL Metal tools are not offered: $fsldir is not writable by you and sudo is not available"
            fsl_metal_set_result skipped -
        fi
        return 0
    elif ! fsl_metal_offer "$fsldir"; then
        fsl_metal_set_result skipped -
        return 0
    fi
    status=0
    fsl_metal_install "$fsldir" || status=$?
    case "$status" in
        0)
            fsl_metal_set_result installed "$FSL_METAL_VERSION"
            ;;
        2)
            log_warn "The FSL Metal tools $FSL_METAL_VERSION could not be used with FSL ${FSL_RESULT_VERSION:-(unknown version)} in $fsldir ($FSL_METAL_FAILURE): they were removed; SWANe is not affected"
            fsl_metal_set_result failed "$FSL_METAL_VERSION"
            ;;
        3)
            log_warn "The FSL Metal tools $FSL_METAL_VERSION could not be used with FSL ${FSL_RESULT_VERSION:-(unknown version)} in $fsldir, and not all of them could be removed ($FSL_METAL_FAILURE): rerun with --remove-fsl-metal; SWANe is not affected"
            fsl_metal_set_result failed "$FSL_METAL_VERSION"
            ;;
        *)
            log_warn "The FSL Metal tools were not installed: $FSL_METAL_FAILURE"
            fsl_metal_set_result failed "$FSL_METAL_VERSION"
            ;;
    esac
}

# ---------------------------------------------------------------------------
# Launcher and PATH
# ---------------------------------------------------------------------------

# First line of the comment every launcher starts with: a ~/.local/bin/swane
# without a line starting with it was not written by this installer.
SWANE_LAUNCHER_MARKER="# Written by the SWANe installer"

# backup_foreign_launcher DEST: when DEST exists (a dangling symlink too) and
# is not a regular file holding a line that starts with SWANE_LAUNCHER_MARKER,
# move it (a symlink itself, not its target) to the first free name among
# DEST.bk, DEST.bk.1, DEST.bk.2... and warn naming it (the warning is
# repeated in the summary). Return 1 if it cannot be moved. Call it directly,
# not inside $(...).
backup_foreign_launcher() {
    local dest="$1" backup n=0
    if [ ! -e "$dest" ] && [ ! -L "$dest" ]; then
        return 0
    fi
    if [ ! -L "$dest" ] && [ -f "$dest" ] &&
        grep -q "^$SWANE_LAUNCHER_MARKER" "$dest" 2>/dev/null; then
        return 0
    fi
    backup="$dest.bk"
    while [ -e "$backup" ] || [ -L "$backup" ]; do
        n=$((n + 1))
        backup="$dest.bk.$n"
    done
    mv -- "$dest" "$backup" || return 1
    log_warn "$dest was not written by the SWANe installer: it was moved to $backup and replaced by the SWANe launcher"
}

# write_launcher ROOT ENV_PREFIX: write ~/.local/bin/swane (mode 755), a
# standalone script that activates ENV_PREFIX (by absolute prefix, never by
# name) with ROOT's conda and execs SWANe. When swane-env is gone it removes
# the Linux menu entry and itself instead. The pinned assignments are one
# single-quoted line each, so CI can read them back. On Linux it also sets
# QT_QPA_PLATFORM=xcb (Qt through X11, or XWayland in a Wayland session) and,
# on WSL2 with /dev/dxg, GALLIUM_DRIVER=d3d12 (Mesa Direct3D 12 acceleration,
# avoiding llvmpipe software rendering in WSLg), each unless already set by
# the user: a value of the user's always wins, and no shell startup file is
# touched for either.
# An existing ~/.local/bin/swane the installer did not write (no
# SWANE_LAUNCHER_MARKER line, e.g. left by "pip install --user swane", or a
# symlink) is first moved aside by backup_foreign_launcher, with a warning.
write_launcher() {
    local root="$1" env_prefix="$2" bin_dir dest tmp qt_platform=0 wsl_d3d12=0
    if is_linux; then
        qt_platform=1
        if is_wsl_gpu; then
            wsl_d3d12=1
        fi
    fi
    case "$root$env_prefix" in
        *"
"*) die "The conda root or environment path contains a newline" ;;
    esac
    bin_dir="$HOME/.local/bin"
    dest="$bin_dir/swane"
    mkdir -p "$bin_dir" || die "Could not create $bin_dir"
    tmp="$(mktemp "$bin_dir/.swane.XXXXXX")" ||
        die "Could not create a temporary file in $bin_dir"
    {
        printf '#!/usr/bin/env bash\n'
        printf '%s (rerun it rather than editing this file).\n' "$SWANE_LAUNCHER_MARKER"
        printf 'SWANE_CONDA_ROOT=%s\n' "$(shell_quote "$root")"
        printf 'SWANE_ENV_PREFIX=%s\n' "$(shell_quote "$env_prefix")"
        printf 'SWANE_LAUNCHER=%s\n' "$(shell_quote "$dest")"
        cat <<'LAUNCHER'
if [ ! -x "$SWANE_ENV_PREFIX/bin/swane" ]; then
    # swane-env was removed: drop the menu entry and this launcher too.
    SWANE_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
    rm -f "$SWANE_DATA_HOME/applications/swane.desktop" \
        "$SWANE_DATA_HOME/swane/swane-launcher.sh" "$SWANE_LAUNCHER"
    echo "SWANe is no longer installed: rerun install_swane.sh" >&2
    exit 1
fi
# conda.sh is not safe under "set -u": do not enable it before sourcing.
# shellcheck disable=SC1091
. "$SWANE_CONDA_ROOT/etc/profile.d/conda.sh" || exit 1
conda activate "$SWANE_ENV_PREFIX" || exit 1
export SWANE_LAUNCHER
# Never let ~/.local packages shadow the ones of swane-env.
export PYTHONNOUSERSITE=1
LAUNCHER
        if [ "$qt_platform" = 1 ]; then
            cat <<'LAUNCHER'
# Linux: Qt's xcb platform (X11, or XWayland under Wayland) unless the user
# chose a platform.
if [ -z "${QT_QPA_PLATFORM:-}" ]; then
    export QT_QPA_PLATFORM=xcb
fi
LAUNCHER
        fi
        if [ "$wsl_d3d12" = 1 ]; then
            cat <<'LAUNCHER'
# WSL2: Mesa's Direct3D 12 driver unless the user chose a driver (avoids
# falling back to llvmpipe software rendering in WSLg).
if [ -z "${GALLIUM_DRIVER:-}" ]; then
    export GALLIUM_DRIVER=d3d12
fi
LAUNCHER
        fi
        # shellcheck disable=SC2016 # expanded by the launcher
        printf '%s\n' 'exec "$SWANE_ENV_PREFIX/bin/swane" "$@"'
    } >"$tmp" || {
        rm -f "$tmp"
        die "Could not write $dest"
    }
    if ! backup_foreign_launcher "$dest"; then
        rm -f "$tmp"
        die "Could not move the existing $dest aside"
    fi
    if ! chmod 755 "$tmp" || ! mv -f "$tmp" "$dest"; then
        rm -f "$tmp"
        die "Could not install $dest"
    fi
    log_info "Launcher written: $dest"
}

# path_startup_file: print the one startup file of the user's shell ($SHELL)
# that gets the PATH block: the file the shells of a new terminal read.
#   - zsh: ~/.zshrc (every interactive zsh, login or not, reads it);
#   - bash on Linux: ~/.bashrc (terminals start interactive non-login shells);
#   - bash on macOS: ~/.bash_profile (Terminal starts login shells, and a
#     bash login shell never reads ~/.bashrc). When it does not exist but
#     ~/.bash_login or ~/.profile does, that file instead: bash reads only the
#     first of the three, so creating ~/.bash_profile would hide it;
#   - sh, dash: ~/.profile.
# Return 1 for any other shell.
path_startup_file() {
    local shell_name file
    shell_name="$(basename -- "${SHELL:-}" | tr '[:upper:]' '[:lower:]')"
    case "$shell_name" in
        zsh) printf '%s\n' "$HOME/.zshrc" ;;
        bash)
            if is_linux; then
                printf '%s\n' "$HOME/.bashrc"
                return 0
            fi
            for file in "$HOME/.bash_profile" "$HOME/.bash_login" "$HOME/.profile"; do
                if [ -f "$file" ]; then
                    printf '%s\n' "$file"
                    return 0
                fi
            done
            printf '%s\n' "$HOME/.bash_profile"
            ;;
        sh | dash) printf '%s\n' "$HOME/.profile" ;;
        *) return 1 ;;
    esac
}

PATH_BLOCK_BEGIN="# >>> SWANe installer >>>"
PATH_BLOCK_END="# <<< SWANe installer <<<"

# add_path_block FILE: append to FILE (created if missing) the block that
# puts ~/.local/bin on PATH, unless FILE already holds it. The block adds the
# entry only when PATH lacks it, so a shell that reads it twice (a profile
# sourcing the rc file) never duplicates it. Return 1 if FILE cannot be
# written.
add_path_block() {
    local file="$1" lead=""
    if [ -f "$file" ] && grep -qF "$PATH_BLOCK_BEGIN" "$file"; then
        log_info "$file already adds ~/.local/bin to PATH"
        return 0
    fi
    # The command substitution drops a final newline: empty = ends with one.
    if [ -s "$file" ] && [ -n "$(tail -c 1 "$file")" ]; then
        lead="
"
    fi
    # shellcheck disable=SC2016 # the shell reading FILE expands $HOME and $PATH
    {
        printf '%s%s\n' "$lead" "$PATH_BLOCK_BEGIN"
        printf '%s\n' 'case ":$PATH:" in' \
            '    *":$HOME/.local/bin:"*) ;;' \
            '    *) export PATH="$HOME/.local/bin:$PATH" ;;' \
            'esac' \
            "$PATH_BLOCK_END"
    } >>"$file" || return 1
    log_info "Added ~/.local/bin to PATH in $file"
}

# ensure_local_bin_on_path: add ~/.local/bin to PATH through the one
# startup file path_startup_file picks (no other file is written), unless the
# starting PATH already has it; a file already holding the block is left
# alone. Call it directly (not inside $(...)): a warning must reach
# SUMMARY_WARNINGS.
ensure_local_bin_on_path() {
    local file
    case ":$ORIGINAL_PATH:" in
        *":$HOME/.local/bin:"* | *":$HOME/.local/bin/:"*)
            log_info "$HOME/.local/bin is already on PATH"
            return 0
            ;;
    esac
    if ! file="$(path_startup_file)"; then
        log_warn "Unknown shell: add this line to your shell startup file to run swane: export PATH=\"\$HOME/.local/bin:\$PATH\""
        return 0
    fi
    add_path_block "$file" ||
        log_warn "Could not update $file: add ~/.local/bin to PATH to run swane"
    return 0
}

# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

usage() {
    cat <<EOF
Usage: install_swane.sh [options]
   or: curl -fsSL $INSTALLER_URL | bash -s -- [options]

Install SWANe into a conda environment named swane-env (Linux and macOS).
The installer first asks which conda to use (one already installed, or a new
Miniforge) and in which directory to put the SWANe environments; a rerun
proposes the choices of the previous run. SWANe is then started with the
"swane" command from a new terminal.

Options:
  --yes                    Answer yes to every prompt except the FSL licence:
                           the proposed conda (the first one found, else a new
                           Miniforge) and environments directory are used.
  --accept-fsl-license     Accept the FSL licence without prompting.
  --no-fsl                 Do not install or configure FSL.
  --fsl-metal              macOS Apple Silicon: install the FSL Metal GPU tools
                           of fsl-metal (eddy_metal, xfibres_gpu,
                           probtrackx2_gpu, bedpostx_metal) next to the FSL
                           SWANe uses, without asking (--yes alone never
                           installs them). They are added under their own
                           names: FSL's classic tools stay the default.
  --no-fsl-metal           Do not offer the FSL Metal tools (an installed copy
                           is kept).
  --remove-fsl-metal       Remove the FSL Metal tools this installer added to
                           the FSL SWANe uses.
  --swane-spec SPEC        What to install as SWANe, passed verbatim to
                           "pip install -U" (default: swane, the latest
                           release on PyPI). SWANe $SWANE_MIN_VERSION or newer is
                           required. Accepted forms, for example:
                             a PyPI version   swane==0.2.5
                             a local checkout /path/to/swane
                             a git URL        git+https://github.com/LICE-dev/swane.git@<branch>
                           A VCS URL (git+...) is then reinstalled with
                           "--force-reinstall --no-deps", so a rerun installs
                           the branch's latest commit even when the SWANe
                           version is unchanged.
                             a wheel file     /path/to/swane-0.2.5-py3-none-any.whl
  --conda-root DIR         Use the conda installed in DIR without asking.
  --miniforge-prefix DIR   Install Miniforge into DIR (reused if it is already
                           there) and use it, without asking. Not together
                           with --conda-root. When choosing a new Miniforge at
                           the prompt, DIR is the proposed place (default:
                           ~/miniforge3).
  --install-dir DIR        Directory for the conda environments this installer
                           creates, without asking: DIR/swane-env and, when
                           FSL is installed, DIR/swane-fsl. Without it the
                           installer proposes the directory of the previous
                           run, else the environments directory of the chosen
                           conda. Only the chosen directory is searched:
                           environments elsewhere (e.g. in another conda) are
                           left alone.
  -h, --help               Show this help and exit.
EOF
}

usage_error() {
    printf 'ERROR: %s\n\n' "$*" >&2
    usage >&2
    exit 2
}

# absolute_path PATH: print PATH made absolute against the current directory
# (leading "./" dropped), without resolving symlinks or requiring it to exist:
# a relative --miniforge-prefix or --install-dir would otherwise be pinned in the
# launcher as is.
absolute_path() {
    local path="$1"
    case "$path" in
        /*)
            printf '%s\n' "$path"
            return 0
            ;;
    esac
    while [ "${path#./}" != "$path" ]; do
        path="${path#./}"
        while [ "${path#/}" != "$path" ]; do
            path="${path#/}"
        done
    done
    case "$path" in
        "" | .) printf '%s\n' "$PWD" ;;
        *) printf '%s\n' "${PWD%/}/$path" ;;
    esac
}

# normalize_dir PATH: print the directory PATH made absolute (absolute_path),
# without trailing slashes, a leading "~" or "~/" standing for $HOME (an
# answer typed at a prompt is not expanded by the shell).
normalize_dir() {
    local dir="$1"
    # shellcheck disable=SC2088 # a literal "~" is matched on purpose
    case "$dir" in
        "~") dir="$HOME" ;;
        "~/"*) dir="$HOME/${dir#"~/"}" ;;
    esac
    dir="$(absolute_path "$dir")"
    while [ "${dir%/}" != "$dir" ] && [ "$dir" != "/" ]; do
        dir="${dir%/}"
    done
    printf '%s\n' "$dir"
}

# parse_args ARGS...: set the option globals; exit 2 on a bad command line.
parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --yes) ASSUME_YES=1 ;;
            --accept-fsl-license) ACCEPT_FSL_LICENSE=1 ;;
            --no-fsl) NO_FSL=1 ;;
            --fsl-metal) FSL_METAL=1 ;;
            --no-fsl-metal) NO_FSL_METAL=1 ;;
            --remove-fsl-metal) REMOVE_FSL_METAL=1 ;;
            --swane-spec)
                if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                    usage_error "--swane-spec needs a value"
                fi
                SWANE_SPEC="$2"
                shift
                ;;
            --miniforge-prefix)
                if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                    usage_error "--miniforge-prefix needs a value"
                fi
                MINIFORGE_PREFIX="$(absolute_path "$2")"
                MINIFORGE_PREFIX_SET=1
                shift
                ;;
            --conda-root)
                if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                    usage_error "--conda-root needs a value"
                fi
                CONDA_ROOT_OPTION="$(normalize_dir "$2")"
                shift
                ;;
            --install-dir)
                if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                    usage_error "--install-dir needs a value"
                fi
                # No trailing slash: the environments are INSTALL_DIR/NAME.
                SWANE_INSTALL_DIR="$(normalize_dir "$2")"
                shift
                ;;
            -h | --help)
                usage
                exit 0
                ;;
            *) usage_error "Unknown option: $1" ;;
        esac
        shift
    done
    if [ -n "$CONDA_ROOT_OPTION" ] && [ "$MINIFORGE_PREFIX_SET" = "1" ]; then
        usage_error "--conda-root and --miniforge-prefix cannot be used together"
    fi
    if [ "$((FSL_METAL + NO_FSL_METAL + REMOVE_FSL_METAL))" -gt 1 ]; then
        usage_error "--fsl-metal, --no-fsl-metal and --remove-fsl-metal cannot be used together"
    fi
}

# ---------------------------------------------------------------------------
# Main flow and summary
# ---------------------------------------------------------------------------

# print_summary ROOT: print on stdout what the run did, from SWANE_ENV_PREFIX,
# FSL_RESULT_* and SUMMARY_WARNINGS. CI reads these lines: keep their
# prefixes.
print_summary() {
    local root="$1" warning
    printf 'SWANe installer: conda %s\n' "$root"
    printf 'SWANe installer: env %s\n' "$SWANE_ENV_PREFIX"
    if [ "$FSL_RESULT_STATE" = "skipped" ] || [ -z "$FSL_RESULT_DIR" ]; then
        printf 'SWANe installer: FSL skipped\n'
    else
        printf 'SWANe installer: FSL %s (%s) %s\n' "$FSL_RESULT_DIR" \
            "${FSL_RESULT_VERSION:-unknown version}" "$FSL_RESULT_STATE"
    fi
    if [ -n "$FSL_METAL_RESULT_STATE" ]; then
        printf 'SWANe installer: FSL-Metal %s %s\n' "${FSL_METAL_RESULT_VERSION:--}" "$FSL_METAL_RESULT_STATE"
    fi
    if [ -n "$SUMMARY_WARNINGS" ]; then
        while IFS= read -r warning; do
            printf 'WARNING: %s\n' "$warning"
        done <<EOF
$SUMMARY_WARNINGS
EOF
    fi
    printf 'Open a new terminal and run: swane\n'
    printf 'Or run now: %s\n' "$HOME/.local/bin/swane"
}

# install_flow: every step of the installer, in order, then the summary.
# Functions that warn or prompt are called directly (their results are
# globals); the producers that only print or die are captured with $(...).
install_flow() {
    local platform="" root=""
    platform="$(detect_platform)" || exit 1
    log_info "Platform: $platform"
    case "$platform" in
        macos-*) refuse_rosetta ;;
    esac
    # Both choices come before any change to the system.
    choose_conda
    choose_install_dir "${CHOSEN_CONDA_ROOT:-$MINIFORGE_PREFIX}"
    if [ -n "$CHOSEN_CONDA_ROOT" ]; then
        root="$CHOSEN_CONDA_ROOT"
        log_info "Using the conda in $root"
    else
        log_info "Installing Miniforge into $MINIFORGE_PREFIX"
        root="$(install_miniforge "$MINIFORGE_PREFIX")" || exit 1
    fi
    warn_old_conda "$root"
    linux_system_step
    ensure_swane_env "$root" "$SWANE_SPEC"
    fsl_step "$root" "$SWANE_ENV_PREFIX"
    fsl_metal_step
    write_launcher "$root" "$SWANE_ENV_PREFIX"
    ensure_local_bin_on_path
    printf '\n' >&2
    print_summary "$root"
}

main() {
    ASSUME_YES=0
    ACCEPT_FSL_LICENSE=0
    NO_FSL=0
    FSL_METAL=0
    NO_FSL_METAL=0
    REMOVE_FSL_METAL=0
    SWANE_SPEC="swane"
    MINIFORGE_PREFIX="$HOME/miniforge3"
    MINIFORGE_PREFIX_SET=0
    CONDA_ROOT_OPTION=""
    SWANE_INSTALL_DIR=""
    # ${1+"$@"}: an empty "$@" is an unbound-variable error under "set -u"
    # in old bash releases (macOS /bin/bash 3.2).
    parse_args ${1+"$@"}
    # Before any prompt or change to the system.
    refuse_swane_conda_env
    install_flow
}

# Run main only when executed (directly or as "curl ... | bash"), never when
# sourced. "return" succeeds only in a sourced file.
if ! (return 0 2>/dev/null); then
    main ${1+"$@"}
fi
