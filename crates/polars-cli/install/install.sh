#!/bin/sh
# Installs the `polars` CLI on Linux and macOS.
#
#   curl -LsSf https://install.polars.io/cli/install.sh | sh
#   curl -LsSf https://install.polars.io/cli/0.10.0/install.sh | sh
#
# Environment:
#   POLARS_CLI_VERSION       version to install; default: the version this script was released with
#   POLARS_CLI_INSTALL_DIR   folder for `polars`; default: ~/.local/bin
#   POLARS_CLI_BUILD         Linux build, `gnu` or `musl`; default: `gnu` with glibc 2.17 or newer
#   POLARS_CLI_DOWNLOAD_URL  release folder to download from: an https URL or a local folder
#   POLARS_CLI_MODIFY_PATH   1: add the folder to PATH in the shell's startup file
#   POLARS_CLI_FORCE         1: replace a `polars` this installer did not install
#   POLARS_CLI_QUIET         1: print errors only
# Options --modify-path, --force and --quiet do the same: `curl ... | sh -s -- --quiet`.
#
# Exit codes: 0 installed; 1 failed; 2 usage error; 3 this machine is not supported.

# Set by the release workflow.
RELEASE_VERSION="@POLARS_CLI_VERSION@"
REPO_URL="https://github.com/pola-rs/polars-cli"

say() {
  [ "$quiet" = 1 ] || printf '%s\n' "$*"
}

die() {
  printf 'polars install: %s\n' "$1" >&2
  exit "${2:-1}"
}

# A path as a single-quoted shell word.
quote() {
  rest=$1
  quoted=""
  q="'"
  while [ "$rest" != "${rest#*"$q"}" ]; do
    quoted=$quoted${rest%%"$q"*}"'\\''"
    rest=${rest#*"$q"}
  done
  printf "'%s'" "$quoted$rest"
}

sha256() {
  case "$sha_tool" in
    sha256sum) sha256sum "$1" ;;
    shasum) shasum -a 256 "$1" ;;
    openssl) openssl dgst -sha256 -r "$1" ;;
  esac | cut -d ' ' -f 1
}

fetch() {
  case "$download_url" in
    https://*)
      if command -v curl > /dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -fsSL --retry 3 --connect-timeout 30 -o "$tmp/$1" "$download_url/$1"
      else
        # shellcheck disable=SC2086 # empty or one word
        wget -q $wget_https_only -O "$tmp/$1" "$download_url/$1"
      fi
      ;;
    *) cp "$download_url/$1" "$tmp/$1" ;;
  esac || die "could not download $download_url/$1${2:+; is polars $version released for $2?}"
}

# Downloads, verifies and unpacks the archive for $target, and stages `polars` in the install folder.
# Returns 1 if the staged binary does not run here.
stage() {
  archive=polars-cli-$target.tar.gz
  say "Downloading polars $version for $target"
  fetch "$archive" "$target"
  actual=$(sha256 "$tmp/$archive")
  expected=$(awk -v f="$archive" '$2 == f || $2 == "*" f { print $1 }' "$tmp/SHA256SUMS")
  [ -n "$expected" ] || die "SHA256SUMS lists no $archive"
  [ "$actual" = "$expected" ] || die "checksum mismatch for $archive: expected $expected, got $actual"
  rm -rf "$tmp/polars-cli-$target"
  tar -xzf "$tmp/$archive" -C "$tmp" || die "could not unpack $archive"
  [ -f "$tmp/polars-cli-$target/polars" ] || die "$archive holds no polars-cli-$target/polars"

  # Staged next to its destination, so the move is atomic and a noexec /tmp does not matter.
  cp "$tmp/polars-cli-$target/polars" "$staged" || die "could not write to $install_dir"
  chmod 755 "$staged"
  code=0
  reported=$("$staged" --version 2> "$tmp/err") || code=$?
  if [ "$code" -eq 132 ]; then
    die "this CPU lacks an instruction polars needs (AVX2, FMA or BMI2 on x86-64)" 3
  fi
  [ "$code" -eq 0 ] || return 1
  case "$reported" in
    "polars $version "* | "polars $version") ;;
    *) die "the download reports '$reported', not polars $version" ;;
  esac
}

# Stops if `polars` at $dest is not ours to replace.
check_owner() {
  # Never replaced, also not by force: `mv` would put the file inside it.
  [ ! -d "$dest" ] || die "$dest is a folder; set POLARS_CLI_INSTALL_DIR to install elsewhere"
  if [ -e "$dest" ] || [ -L "$dest" ]; then
    if [ -L "$dest" ]; then
      owner="links to $(readlink "$dest" || true)"
    elif [ -f "$receipt" ] && grep -qxF "$(sha256 "$dest") $dest" "$receipt"; then
      owner=""
    else
      owner="was not installed by this installer"
    fi
    if [ -n "$owner" ] && [ "$force" != 1 ]; then
      case "$owner" in
        *uv/tools*) how="update it with 'uv tool upgrade polars-cli', or remove it with 'uv tool uninstall polars-cli'" ;;
        *pipx*) how="update it with 'pipx upgrade polars-cli', or remove it with 'pipx uninstall polars-cli'" ;;
        *) how="remove it" ;;
      esac
      die "$dest $owner: $how, set POLARS_CLI_INSTALL_DIR to install elsewhere, or set POLARS_CLI_FORCE=1 to replace it"
    fi
  fi
}

# Records $digest as the `polars` at $dest. Of older lines for $dest, keeps the one with sha256 $1.
# Written next to the receipt and moved over it, so an interruption never loses it.
record() {
  [ -n "$receipt" ] && [ ! -d "$receipt" ] &&
    mkdir -p "${receipt%/*}" &&
    new_receipt=$(mktemp "$receipt.XXXXXX") &&
    { [ ! -f "$receipt" ] || POLARS_DEST=$dest POLARS_OLD="$1 $dest" POLARS_NEW="$digest $dest" awk '
        $0 != ENVIRON["POLARS_NEW"] && ($0 == ENVIRON["POLARS_OLD"] || substr($0, index($0, " ") + 1) != ENVIRON["POLARS_DEST"])
      ' "$receipt" > "$new_receipt"; } &&
    printf '%s %s\n' "$digest" "$dest" >> "$new_receipt" &&
    mv -f "$new_receipt" "$receipt"
}

main() {
  set -eu
  version=${POLARS_CLI_VERSION:-}
  install_dir=${POLARS_CLI_INSTALL_DIR:-}
  build=${POLARS_CLI_BUILD:-}
  download_url=${POLARS_CLI_DOWNLOAD_URL:-}
  modify_path=${POLARS_CLI_MODIFY_PATH:-0}
  force=${POLARS_CLI_FORCE:-0}
  quiet=${POLARS_CLI_QUIET:-0}
  target=""

  for arg in "$@"; do
    case "$arg" in
      --modify-path) modify_path=1 ;;
      --force) force=1 ;;
      -q | --quiet) quiet=1 ;;
      *) die "unknown option '$arg'; options: --modify-path, --force, --quiet" 2 ;;
    esac
  done

  if [ -z "$version" ]; then
    case "$RELEASE_VERSION" in
      @*) die "set POLARS_CLI_VERSION: this copy of the installer is not from a release" 2 ;;
      *) version=$RELEASE_VERSION ;;
    esac
  fi
  case "$version" in
    *[!0-9.]* | .* | *. | *..* | *.*.*.*) valid=0 ;;
    *.*.*) valid=1 ;;
    *) valid=0 ;;
  esac
  [ "$valid" = 1 ] || die "POLARS_CLI_VERSION must be a version such as 0.10.0, not '$version'" 2
  case "$build" in
    "" | gnu | musl) ;;
    *) die "POLARS_CLI_BUILD must be 'gnu' or 'musl', not '$build'" 2 ;;
  esac
  case "$download_url" in
    "") download_url=$REPO_URL/releases/download/$version ;;
    https://*) ;;
    *://*) die "POLARS_CLI_DOWNLOAD_URL must use https, or name a local folder" 2 ;;
  esac
  download_url=${download_url%/}

  for tool in awk cut grep mktemp sed tar tr uname; do
    command -v "$tool" > /dev/null 2>&1 || die "needs $tool"
  done

  # Platform.
  os=$(uname -s)
  arch=$(uname -m)
  case "$arch" in
    x86_64 | amd64) arch=x86_64 ;;
    aarch64 | arm64) arch=aarch64 ;;
    *) die "no polars build for $arch processors" 3 ;;
  esac
  case "$os" in
    Linux)
      if [ -n "$build" ]; then
        builds=$build
      else
        # `getconf` answers on glibc only; `ldd --version` names glibc or musl.
        libc=$(getconf GNU_LIBC_VERSION 2> /dev/null || ldd --version 2>&1 | head -n 1 || true)
        glibc=$(printf '%s' "$libc" | grep -Ei 'glibc|gnu libc' | grep -Eo '[0-9]+\.[0-9]+' | tail -n 1 || true)
        builds=musl
        if [ -n "$glibc" ] && { [ "${glibc%%.*}" -gt 2 ] || { [ "${glibc%%.*}" -eq 2 ] && [ "${glibc#*.}" -ge 17 ]; }; }; then
          # The musl build is the fallback when the gnu build cannot run, as without libgcc_s.
          builds="gnu musl"
        fi
      fi
      ;;
    Darwin)
      # A shell under Rosetta reports x86_64 on Apple silicon.
      if [ "$arch" = x86_64 ] && [ "$(sysctl -n sysctl.proc_translated 2> /dev/null || true)" = 1 ]; then
        arch=aarch64
      fi
      builds=darwin
      ;;
    MINGW* | MSYS* | CYGWIN*)
      die "on Windows, run in PowerShell: irm https://install.polars.io/cli/install.ps1 | iex" 3
      ;;
    *) die "no polars build for $os" 3 ;;
  esac

  # The x86-64 builds need AVX2, FMA and BMI2 (Haswell, 2013, or newer).
  if [ "$arch" = x86_64 ]; then
    if [ "$os" = Linux ] && [ -r /proc/cpuinfo ]; then
      flags=" $(grep -m 1 '^flags' /proc/cpuinfo | cut -d : -f 2) "
    else
      flags=" $(sysctl -n machdep.cpu.features machdep.cpu.leaf7_features 2> /dev/null | tr '[:upper:]' '[:lower:]' | tr '\n' ' ') "
    fi
    for feature in avx2 fma bmi2; do
      case "$flags" in
        "  ") break ;; # unknown: running the binary checks it
        *" $feature "*) ;;
        *)
          die "this CPU lacks $(printf '%s' "$feature" | tr '[:lower:]' '[:upper:]'), which polars needs on x86-64 (Intel since 2013, AMD since 2015). In a virtual machine, give it the host's CPU type." 3
          ;;
      esac
    done
  fi

  # Tools. Downloads must check TLS certificates: SHA256SUMS comes over the same connection. BusyBox
  # wget checks them only with Alpine's `ssl_client`.
  wget_https_only=""
  case "$download_url" in
    https://*)
      if command -v curl > /dev/null 2>&1; then
        :
      elif wget --help 2>&1 | grep -q -- --https-only; then
        wget_https_only=--https-only
      elif ! command -v wget > /dev/null 2>&1; then
        die "needs curl or wget"
      elif ! { [ -f /etc/alpine-release ] && command -v ssl_client > /dev/null 2>&1; }; then
        die "this wget does not check TLS certificates; install curl"
      fi
      ;;
  esac
  if command -v sha256sum > /dev/null 2>&1; then
    sha_tool=sha256sum
  elif command -v shasum > /dev/null 2>&1; then
    sha_tool=shasum
  elif command -v openssl > /dev/null 2>&1; then
    sha_tool=openssl
  else
    die "needs sha256sum, shasum or openssl to verify the download"
  fi

  # Where to install, and whether the `polars` there is ours to replace: the receipt holds the
  # sha256 of each `polars` this installer wrote.
  if [ -z "${HOME:-}" ] && { [ -z "$install_dir" ] || [ "$modify_path" = 1 ]; }; then
    die "HOME is not set; set it, or set POLARS_CLI_INSTALL_DIR and leave PATH alone" 2
  fi
  install_dir=${install_dir:-$HOME/.local/bin}
  case "$install_dir" in
    /*) ;;
    *) install_dir=$(pwd)/$install_dir ;;
  esac
  case "$install_dir" in
    *:* | *"
"*) die "POLARS_CLI_INSTALL_DIR cannot be on PATH: it holds a ':' or a line break" 2 ;;
  esac
  mkdir -p "$install_dir" || die "could not create $install_dir"
  install_dir=$(cd "$install_dir" && pwd)
  dest=$install_dir/polars
  receipt=""
  if [ -n "${XDG_STATE_HOME:-}${HOME:-}" ]; then
    receipt=${XDG_STATE_HOME:-$HOME/.local/state}/polars-cli/install-receipt
  fi
  check_owner

  tmp=$(mktemp -d) || die "could not create a temporary folder"
  staged=""
  new_receipt=""
  trap 'rm -f -- "$tmp/err" ${staged:+"$staged"} ${new_receipt:+"$new_receipt"} || :; rm -rf -- "$tmp" || :' EXIT
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'exit 141' PIPE
  trap 'exit 143' TERM
  staged=$(mktemp "$install_dir/.polars.XXXXXX") || die "could not write to $install_dir"

  fetch SHA256SUMS
  # zsh does not split words, so the candidates are listed here.
  for build in gnu musl darwin; do
    case " $builds " in
      *" $build "*) ;;
      *) continue ;;
    esac
    case "$build" in
      darwin) target=$arch-apple-darwin ;;
      *) target=$arch-unknown-linux-$build ;;
    esac
    if stage; then
      break
    fi
    if [ "$builds" = "gnu musl" ] && [ "$build" = gnu ]; then
      say "The gnu build does not run here ($(head -n 1 "$tmp/err")); trying the musl build"
      continue
    fi
    die "polars $version does not run here: $(head -n 3 "$tmp/err")"
  done

  digest=$(sha256 "$staged")
  [ -n "$digest" ] || die "could not compute the sha256 of $staged"
  # Again: another tool may have installed `polars` during the download.
  check_owner
  # The receipt names the old and the new `polars` during the move: whichever an interruption leaves
  # is ours. Then only the new one.
  installed=""
  [ ! -f "$dest" ] || installed=$(sha256 "$dest")
  recorded=1
  record "$installed" || recorded=0
  mv -f "$staged" "$dest" || die "could not replace $dest"
  [ "$recorded" = 0 ] || record "" || :
  [ "$recorded" = 1 ] ||
    say "warning: could not write the install receipt; the next install will ask for POLARS_CLI_FORCE=1"

  say "polars $version installed to $dest ($target, sha256 verified)"

  # PATH.
  case ":${PATH:-}:" in
    *":$install_dir:"*)
      first=$(command -v polars 2> /dev/null || true)
      if [ -n "$first" ] && [ "$first" != "$dest" ]; then
        say "warning: 'polars' runs $first, which comes first on PATH"
      fi
      ;;
    *)
      line="export PATH=$(quote "$install_dir"):\"\$PATH\""
      if [ "$modify_path" = 1 ]; then
        case "${SHELL:-}" in
          */fish)
            rc=${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/polars.fish
            # fish single quotes escape only \ and '.
            line="fish_add_path '$(printf '%s' "$install_dir" | sed "s/[\\\\']/\\\\&/g")'"
            ;;
          */zsh) rc=${ZDOTDIR:-$HOME}/.zshrc ;;
          */bash)
            rc=$HOME/.bashrc
            # macOS terminals start login shells, which read the first of these that exists.
            if [ "$os" = Darwin ]; then
              rc=$HOME/.profile
              for f in .bash_profile .bash_login; do
                if [ -f "$HOME/$f" ]; then
                  rc=$HOME/$f
                  break
                fi
              done
            fi
            ;;
          *) rc=$HOME/.profile ;;
        esac
        if [ -f "$rc" ] && grep -qxF "$line" "$rc"; then
          say "$rc already adds $install_dir to PATH; open a new shell to use it"
        elif mkdir -p "${rc%/*}" && { printf '\n# Added by the polars installer\n%s\n' "$line" >> "$rc"; } 2> /dev/null; then
          say "Added $install_dir to PATH in $rc; open a new shell to use it"
        else
          say "warning: could not write $rc; to add $install_dir to PATH, run: $line"
        fi
      else
        say "To use it now: $line"
        say "To keep it, add that line to your shell's startup file, or install again with --modify-path."
      fi
      ;;
  esac
  say "Then try: polars -c \"SELECT 42 AS answer\""
}

main "$@"
