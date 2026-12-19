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

```shell
uv tool install polars-cli    # or: pipx install polars-cli
```

Or take the archive for your platform from a `polars-cli` release on
[GitHub](https://github.com/pola-rs/polars/releases?q=polars-cli) and put `polars` on your `PATH`.
On Linux, the `-gnu` build needs glibc 2.17 or newer; the `-musl` build runs on any Linux, Alpine
included. On macOS, remove the quarantine of a downloaded `polars` with
`xattr -d com.apple.quarantine polars`. macOS needs version 10.14 on Intel and 11 on Apple silicon,
Windows version 10.

HTTPS and cloud reads use the system's root certificates; a minimal container image may need the
`ca-certificates` package.

## What it reads

- **Formats:** Parquet, CSV, NDJSON and Arrow IPC, named by path (`FROM 'data.parquet'`) or read
  with options through `read_parquet`, `read_csv`, `read_ndjson` and `read_ipc`.
- **Iceberg tables:** the current snapshot, with `read_iceberg` (or `iceberg_scan`) and the path or
  URL of the table's metadata file:
  `FROM read_iceberg('s3://bucket/tbl/metadata/00002-<uuid>.metadata.json')`. `WHERE` skips data
  files by their statistics; all manifests are read.
- **Iceberg REST catalogs:** without a login or with a token, read only.
  `ATTACH 'warehouse' AS lake (TYPE iceberg, CATALOG 'default')` takes the address from
  `POLARS_ICEBERG_REST_URI` and the token, if any, from `POLARS_ICEBERG_REST_TOKEN`.
  `ATTACH 'warehouse' AS lake (TYPE iceberg, URI 'http://localhost:8181/catalog')` names the address
  in SQL and uses no login. For development, `TOKEN '<token>'` next to `URI` gives one.
- **Locations:** local files and globs, S3 and S3-compatible stores, Azure, Google Cloud Storage,
  HTTP(S) and public Hugging Face repositories (`hf://`, except for Iceberg tables).
- **Credentials:** keys in the environment, AWS profiles from `~/.aws` as the AWS CLI reads them
  (static keys, SSO, roles and `credential_process`), Google application-default credentials from
  `gcloud auth application-default login` or a service-account key, and the identity of the machine
  or container it runs on. SQL takes no `storage_options`.

## Coming later

These need Python Polars for now. They are planned for `polars` in later releases.

- Delta Lake tables, Iceberg catalogs with another login than a token or that give access to their
  storage only with credentials of their own, and older snapshots of Iceberg tables outside a
  catalog. Reading the Parquet files of a Delta Lake or Iceberg table directly can return removed
  data.
- More credential sources, such as Azure CLI logins and AWS roles that need an MFA code, which
  Python Polars gets from `boto3`, `azure-identity` and `google-auth`.
- Excel and databases.

## CPU

The x86-64 release builds need AVX2, FMA and BMI2: Intel Core and Xeon since Haswell (2013), AMD
since Excavator (2015). Many Pentium, Celeron and Atom chips lack AVX2. Without it, `polars` stops
with `Illegal instruction`. In a virtual machine, give it the host's CPU type; defaults such as
Proxmox's `kvm64` and `x86-64-v2-AES` hide AVX2.
