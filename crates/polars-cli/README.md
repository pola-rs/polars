# polars

`polars` runs SQL on files with the Polars engine, without Python. It is unstable: its options and
output can still change. It replaces the earlier `polars-cli` (up to 0.9.0): there is no interactive
shell, and `-o` is now `--format`.

```shell
polars -c "SELECT city, avg(temp) FROM 'weather/*.parquet' GROUP BY city"
polars -f report.sql --format csv > report.csv
```

`polars --help` explains scripts, the options of each reader and the exit codes.

## Install

Linux and macOS:

```shell
curl -LsSf https://install.polars.io/cli/install.sh | sh
```

Windows, in PowerShell:

```powershell
irm https://install.polars.io/cli/install.ps1 | iex
```

Any platform, with [uv](https://docs.astral.sh/uv/) (or `pipx install polars-cli`):

```shell
uv tool install polars-cli
```

In a container image, with the static build, which runs even `FROM scratch`:

```dockerfile
FROM debian:bookworm-slim AS polars
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
 && curl -LsSf https://install.polars.io/cli/0.10.0/install.sh \
  | POLARS_CLI_BUILD=musl POLARS_CLI_INSTALL_DIR=/out sh

FROM scratch
COPY --from=polars /out/polars /polars
COPY --from=polars /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/
ENTRYPOINT ["/polars"]
```

The installer verifies the download and, if `polars` is not on your `PATH` yet, prints how to add
it. Run it again to update.

### Platform notes

- **Linux:** installs to `~/.local/bin`. Runs on any distribution, Alpine included: the installer
  picks the `gnu` build with glibc 2.17 or newer, and the static `musl` build otherwise.
- **macOS:** installs to `~/.local/bin`. Needs macOS 10.14 on Intel, 11 on Apple silicon.
- **Windows:** installs to `%LOCALAPPDATA%\Programs\polars`. Needs Windows 10.
- **Containers:** HTTPS and cloud reads use the system's root certificates, so the image needs them,
  as copied above or from its `ca-certificates` package.

On x86-64, the processor needs AVX2; see [CPU](#cpu).

### Pin a version or change settings

Put the version in the URL:

```shell
curl -LsSf https://install.polars.io/cli/0.10.0/install.sh | sh
```

Environment variables change the rest, such as the folder with `POLARS_CLI_INSTALL_DIR`. The top of
each install script lists them.

### Download by hand

Take the archive for your platform from the
[releases page](https://github.com/pola-rs/polars-cli/releases), check it against `SHA256SUMS`, and
put `polars` on your `PATH`. On macOS, a binary downloaded with a browser is quarantined; release it
with `xattr -d com.apple.quarantine polars`.

### Proxies

Set `HTTPS_PROXY`. If the proxy inspects TLS, add its certificate to the system's store; on Linux,
`SSL_CERT_FILE` can name it instead. `uv` uses the system's store only with `UV_NATIVE_TLS=1`.

## What it reads

- **Formats:** Parquet, CSV, NDJSON and Arrow IPC, named by path (`FROM 'data.parquet'`) or read
  with options through `read_parquet`, `read_csv`, `read_ndjson` and `read_ipc`.
- **Iceberg tables:** the current snapshot, with `read_iceberg` (or `iceberg_scan`) and the path or
  URL of the table's metadata file:
  `FROM read_iceberg('s3://bucket/tbl/metadata/00002-<uuid>.metadata.json')`. `WHERE` skips data
  files by their statistics; all manifests are read.
- **Locations:** local files and globs, S3 and S3-compatible stores, Azure, Google Cloud Storage,
  HTTP(S) and public Hugging Face repositories (`hf://`, except for Iceberg tables).
- **Credentials:** keys in the environment, AWS profiles from `~/.aws` as the AWS CLI reads them
  (static keys, SSO, roles and `credential_process`), Google application-default credentials from
  `gcloud auth application-default login` or a service-account key, and the identity of the machine
  or container it runs on. SQL takes no `storage_options`.

## Coming later

These need Python Polars for now. They are planned for `polars` in later releases.

- Delta Lake tables, catalogs, and older snapshots of Iceberg tables. Reading the Parquet files of a
  Delta Lake or Iceberg table directly can return removed data.
- More credential sources, such as Azure CLI logins and AWS roles that need an MFA code, which
  Python Polars gets from `boto3`, `azure-identity` and `google-auth`.
- Excel and databases.

## CPU

The x86-64 release builds need AVX2, FMA and BMI2: Intel Core and Xeon since Haswell (2013), AMD
since Excavator (2015). Many Pentium, Celeron and Atom chips lack AVX2. Without it, `polars` stops
with `Illegal instruction`. In a virtual machine, give it the host's CPU type; defaults such as
Proxmox's `kvm64` and `x86-64-v2-AES` hide AVX2.
