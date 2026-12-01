.DEFAULT_GOAL := help

PYTHONPATH=
SHELL=bash
ifeq ($(VENV),)
VENV := .venv
endif
PYTHON ?= python3

RUNTIME_CARGO_TOML=py-polars/runtime/polars-runtime-32/Cargo.toml

ifeq ($(OS),Windows_NT)
	VENV_BIN=$(VENV)/Scripts
else
	VENV_BIN=$(VENV)/bin
endif
# `uv pip` and `maturin develop` pick the venv from VIRTUAL_ENV, not from the binary's location.
export VIRTUAL_ENV := $(abspath $(VENV))

# Detect CPU architecture.
ifeq ($(OS),Windows_NT)
    ifeq ($(PROCESSOR_ARCHITECTURE),AMD64)
		ARCH := amd64
	else ifeq ($(PROCESSOR_ARCHITECTURE),x86)
		ARCH := x86
	else ifeq ($(PROCESSOR_ARCHITECTURE),ARM64)
		ARCH := arm64
	else
		_DUMMY := $(warning Unknown architecture '$(PROCESSOR_ARCHITECTURE)', defaulting to 'unknown')
		ARCH := unknown
    endif
else
    UNAME_M := $(shell uname -m)
    ifeq ($(UNAME_M),x86_64)
		ARCH := amd64
    else ifeq ($(UNAME_M),x64)
		ARCH := amd64
    else ifeq ($(UNAME_M),arm64)
		ARCH := arm64
    else ifeq ($(UNAME_M),aarch64)
		ARCH := arm64
	else ifneq ($(filter %86,$(UNAME_M)),)
		ARCH := x86
	else
		_DUMMY := $(warning Unknown architecture '$(UNAME_M)', defaulting to 'unknown')
		ARCH := unknown
    endif
endif

# Ensure boolean arguments are normalized to 1/0 to prevent surprises.
ifdef LTS_CPU
	ifeq ($(LTS_CPU),0)
	else ifeq ($(LTS_CPU),1)
	else
$(error LTS_CPU must be 0 or 1 (or undefined, default to 0))
	endif
endif

# Define RUSTFLAGS and CFLAGS appropriate for the architecture.
# Keep synchronized with .github/workflows/release-python.yml.
ifeq ($(ARCH),amd64)
	ifeq ($(LTS_CPU),1)
		FEAT_RUSTFLAGS=-C target-feature=+sse3,+ssse3,+sse4.1,+sse4.2,+popcnt,+cmpxchg16b
		FEAT_CFLAGS=-msse3 -mssse3 -msse4.1 -msse4.2 -mpopcnt -mcx16
	else
		FEAT_RUSTFLAGS=-C target-feature=+sse3,+ssse3,+sse4.1,+sse4.2,+popcnt,+cmpxchg16b,+avx,+avx2,+fma,+bmi1,+bmi2,+lzcnt,+pclmulqdq,+movbe -Z tune-cpu=skylake
		FEAT_CFLAGS=-msse3 -mssse3 -msse4.1 -msse4.2 -mpopcnt -mcx16 -mavx -mavx2 -mfma -mbmi -mbmi2 -mlzcnt -mpclmul -mmovbe -mtune=skylake
	endif
endif

override RUSTFLAGS+=$(FEAT_RUSTFLAGS)
override CFLAGS+=$(FEAT_CFLAGS)

# Define command to filter pip warnings when running maturin
FILTER_PIP_WARNINGS=| grep -v "don't match your environment"; test $${PIPESTATUS[0]} -eq 0

# Note: the sentinel is the presence of the interpreter, not the presence of the $(VENV)
# directory; checking bin/python allows Make to better-detect/rebuild a broken venv
$(VENV_BIN)/python:
	@unset CONDA_PREFIX \
	&& $(PYTHON) -m venv $(VENV) \
	&& $(MAKE) requirements

.PHONY: .venv
.venv: $(VENV_BIN)/python  ## Set up Python virtual environment and install requirements

# Note: Installed separately as pyiceberg does not have wheels for 3.13, causing
# --no-build to fail.
.PHONY: requirements
requirements:  ## Install/refresh Python project requirements
	@unset CONDA_PREFIX \
	&& $(PYTHON) -m venv $(VENV) --clear \
	&& $(VENV_BIN)/python -m pip install --upgrade uv \
	$(if $(EXTRA_REQUIREMENTS),&& $(VENV_BIN)/uv pip install --upgrade --compile-bytecode -r $(EXTRA_REQUIREMENTS)) \
	&& $(VENV_BIN)/uv pip install --upgrade --compile-bytecode --no-build \
	   -r py-polars/requirements-dev.txt \
	   -r py-polars/requirements-lint.txt \
	   -r py-polars/docs/requirements-docs.txt \
	   -r docs/source/requirements.txt \
	&& $(VENV_BIN)/uv pip install --upgrade --compile-bytecode "pyiceberg>=0.12.0" pyiceberg-core!=0.9.0 \
	&& $(VENV_BIN)/uv pip install --no-deps -e py-polars \
	&& $(VENV_BIN)/uv pip uninstall polars-runtime-compat polars-runtime-64  ## Uninstall runtimes which might take precedence over polars-runtime-32

.PHONY: requirements-all
requirements-all:  ## Install/refresh all Python requirements (including those needed for CI tests)
	$(MAKE) requirements EXTRA_REQUIREMENTS=py-polars/requirements-ci.txt
	
# We set environment variables which will cause unnecessary re-builds if other cargo commands
# (not run through maturin/Makefile) are ran. By updating .cargo/config.generated.toml (which is
# gitignored and included from .cargo/config.toml) those environment variables are sticky.
.PHONY: check-delta-source
check-delta-source:
	@test -f crates/polars-delta/Cargo.toml && test -f crates/polars-delta/src/codec.rs || { \
		echo "Missing or outdated polars-delta source. Clone the pinned polars-delta revision into crates/polars-delta (see .github/actions/clone-polars-delta/action.yml)." >&2; \
		exit 1; \
	}

.PHONY: update-cargo-env
update-cargo-env: check-delta-source $(VENV_BIN)/python
	@RUSTFLAGS="$(RUSTFLAGS)" CFLAGS="$(CFLAGS)" $(VENV_BIN)/python tools/update-cargo-env.py

.PHONY: build
build: build-mindebug  ## Compile and install Python Polars for development (alias for build-mindebug)

.PHONY: build-debug
build-debug: update-cargo-env  ## Compile and install Python Polars for development with full debug symbols
	@unset CONDA_PREFIX \
	&& $(VENV_BIN)/maturin develop -m $(RUNTIME_CARGO_TOML) --features backtrace_filter --profile debug-dev $(ARGS) --uv \
	$(FILTER_PIP_WARNINGS)

.PHONY: build-mindebug
build-mindebug: update-cargo-env  ## Compile and install Python Polars for development with reduced debug symbols
	@unset CONDA_PREFIX \
	&& $(VENV_BIN)/maturin develop -m $(RUNTIME_CARGO_TOML) --features backtrace_filter $(ARGS) --uv \
	$(FILTER_PIP_WARNINGS)

.PHONY: build-release
build-release: update-cargo-env  ## Compile and install Python Polars binary with optimizations, with minimal debug symbols
	@unset CONDA_PREFIX \
	&& $(VENV_BIN)/maturin develop -m $(RUNTIME_CARGO_TOML) --features backtrace_filter --release $(ARGS) --uv \
	$(FILTER_PIP_WARNINGS)

.PHONY: build-nodebug-release
build-nodebug-release: update-cargo-env  ## Same as build-release, but without any debug symbols at all (a bit faster to build)
	@unset CONDA_PREFIX \
	&& $(VENV_BIN)/maturin develop -m $(RUNTIME_CARGO_TOML) --features backtrace_filter --profile nodebug-release $(ARGS) --uv \
	$(FILTER_PIP_WARNINGS)

.PHONY: build-fast-release
build-fast-release: update-cargo-env  ## Same as build-release, but without LTO (much faster to build, a bit slower to run)
	@unset CONDA_PREFIX \
	&& $(VENV_BIN)/maturin develop -m $(RUNTIME_CARGO_TOML) --features backtrace_filter --profile fast-release $(ARGS) --uv \
	$(FILTER_PIP_WARNINGS)

.PHONY: build-debug-release
build-debug-release: update-cargo-env  ## Same as build-release, but with full debug symbols turned on (a bit slower to build)
	@unset CONDA_PREFIX \
	&& $(VENV_BIN)/maturin develop -m $(RUNTIME_CARGO_TOML) --features backtrace_filter --profile debug-release $(ARGS) --uv \
	$(FILTER_PIP_WARNINGS)

.PHONY: build-dist-release
build-dist-release: update-cargo-env  ## Compile and install Python Polars binary with super slow extra optimization turned on, for distribution
	@unset CONDA_PREFIX \
	&& $(VENV_BIN)/maturin develop -m $(RUNTIME_CARGO_TOML) --features backtrace_filter --profile dist-release $(ARGS) --uv \
	$(FILTER_PIP_WARNINGS)

.PHONY: build-polars-delta
build-polars-delta: .venv  ## Compile and install the `polars_delta` I/O plugin (crates/polars-delta)
	@$(MAKE) -s -C crates $@ VENV=$(abspath $(VENV))

.PHONY: build-polars-iceberg
build-polars-iceberg: .venv  ## Compile and install the `polars_iceberg` I/O plugin (py-polars/polars-iceberg)
	@$(MAKE) -s -C crates $@ VENV=$(abspath $(VENV))

.PHONY: build-polars-database
build-polars-database: .venv  ## Compile and install the `polars_database` I/O plugin (py-polars/polars-database)
	@$(MAKE) -s -C crates $@ VENV=$(abspath $(VENV))

.PHONY: check
check: update-cargo-env ## Run cargo check with all features
	cargo check --workspace --all-targets --all-features

.PHONY: clippy
clippy: update-cargo-env ## Run clippy with all features
	$(PYTHON) tools/cargo-fail-warning.py clippy --workspace --all-targets --all-features --locked -- -W clippy::dbg_macro

.PHONY: clippy-default
clippy-default: update-cargo-env ## Run clippy with default features
	$(PYTHON) tools/cargo-fail-warning.py clippy --all-targets --locked -- -W clippy::dbg_macro

.PHONY: fmt
fmt: update-cargo-env ## Run autoformatting and linting
	$(VENV_BIN)/ruff check
	$(VENV_BIN)/ruff format
	cargo fmt --all
	dprint fmt
	$(VENV_BIN)/typos

.PHONY: deny
deny:
	cargo deny check

.PHONY: fix
fix: update-cargo-env
	cargo clippy --workspace --all-targets --all-features --fix
	@# Good chance the fixing introduced formatting issues, best to just do a quick format.
	cargo fmt --all

.PHONY: py-lint
py-lint: $(VENV_BIN)/python  ## Run python lint checks (only)
	@$(MAKE) -s -C py-polars lint $(ARGS)

.PHONY: check-fixme
check-fixme:
	@cmd_exit=0; \
	rg -q -i --hidden --glob '!/.git' --glob '!/Makefile' --glob '!/.github/workflows/lint-global.yml' 'FIXME' || cmd_exit=$$?; \
	if [ $$cmd_exit -eq 0 ]; then \
		rg -i --hidden --glob '!/.git' --glob '!/Makefile' --glob '!/.github/workflows/lint-global.yml' -C 2 'FIXME'; \
		printf "\n[ERROR] Found FIXME, use TODO for things that are ok to merge.\n"; \
		exit 1; \
	fi

.PHONY: update-dsl-schema-hashes
update-dsl-schema-hashes: update-cargo-env ## Update the DSL schema hashes file
	cargo run --all-features --bin dsl-schema update-hashes

.PHONY: pre-commit
pre-commit: fmt py-lint clippy clippy-default  ## Run all code quality checks

.PHONY: fresh
fresh: clean requirements-all build  ## Clean everything, install all requirements, and rebuild Python Polars for development

.PHONY: clean
clean:  ## Clean up caches, build artifacts, and the venv
	@$(MAKE) -s -C py-polars/ $@
	@rm -rf .ruff_cache/
	@rm -rf .hypothesis/
	@rm -rf .venv/
	@cargo clean

.PHONY: help
help:  ## Display this help screen
	@echo -e "\033[1mAvailable commands:\033[0m"
	@grep -E '^[a-z.A-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}' | sort
	@echo
	@echo The build commands support LTS_CPU=1 for building for older CPUs, and ARGS which is passed through to maturin.
	@echo 'For example to build without default features use: make build ARGS="--no-default-features".'
