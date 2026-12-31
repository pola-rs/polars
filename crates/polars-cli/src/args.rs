use std::path::PathBuf;

use clap::Parser;
use clap::builder::FalseyValueParser;
use polars::sql::keywords;

use crate::printer::Format;

/// The help after the options, up to the list of each reader's options.
const HELP_BEFORE_READERS: &str = "\
A file is a table: name it by its path in single quotes. Its format comes from
the extension: .parquet, .csv, .ndjson, .jsonl, .ipc, .arrow or .feather. A
path can be a glob or a cloud URL.
  polars -c \"SELECT * FROM 'sales.parquet' LIMIT 5\"
  polars -c \"DESCRIBE 'events.ndjson'\"

A script can hold several statements, separated by ';'. They run in order, in
one session, and the run stops at the first statement that fails. Batch related
work into one run: inspect, compute, write and check in one script. Every query
prints its result.
  polars -c \"DESCRIBE 'sales.csv'; SELECT count(*) FROM 'sales.csv'\"
Put a longer script in a file and run it with -f. Without -c or -f, the script
is read from standard input.

An s3:// path finds AWS credentials as the AWS CLI does: keys in
AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, web identity, the profile in
AWS_PROFILE (else default) from ~/.aws/config and ~/.aws/credentials, then the
container or instance role. A profile can hold keys, SSO (after aws sso login),
a role or credential_process, and sets the region unless AWS_REGION or
AWS_DEFAULT_REGION does.
  AWS_PROFILE=prod polars -c \"SELECT count(*) FROM 's3://bucket/data.parquet'\"

To set options, read the file with read_csv, read_parquet, read_ndjson or
read_ipc.
  polars -c \"SELECT * FROM read_csv('sales.csv', separator => ';')\"
The options of each reader:
";

/// The readers whose options the help lists, in this order.
const READERS: [&str; 4] = ["read_csv", "read_parquet", "read_ndjson", "read_ipc"];

/// The help on `read_iceberg`.
const HELP_ICEBERG: &str = "
An Iceberg table is read with read_iceberg, given the path or URL of its
metadata file. It reads the current snapshot of that file, or one of:
  snapshot_id => <id>, ref => '<branch or tag>', as_of => TIMESTAMP '<time>'
The name iceberg_scan is accepted too.
  polars -c \"SELECT * FROM read_iceberg('tbl/metadata/v3.metadata.json')\"
  polars -c \"SELECT * FROM read_iceberg('tbl/metadata/v3.metadata.json', ref => 'audit')\"

ATTACH makes the tables of an Iceberg REST catalog readable as c.<schema>.<table>,
with the storage credentials that the catalog sends, or else those of the
environment. USE sets the current schema, and DETACH removes the catalog.
CATALOG '<entry>' in place of URI takes the address and the login of an entry of
catalogs.toml, in the configuration directory of the user (~/.config/polars on
Linux) or at POLARS_CATALOGS_FILE. CATALOG 'default' takes them from
POLARS_ICEBERG_REST_URI and the other POLARS_ICEBERG_REST_* variables, if set.
  polars -c \"ATTACH 'demo' AS c (TYPE iceberg, URI 'http://localhost:8181/catalog');
    SELECT * FROM c.sales.orders\"
  polars -c \"ATTACH 'analytics' AS prod (TYPE iceberg, CATALOG 'prod');
    SELECT * FROM prod.sales.orders\"
";

/// The help after the list of each reader's options.
const HELP_AFTER_READERS: &str = "
SHOW FUNCTIONS lists the SQL functions, and with LIKE those whose name matches.
  polars -c \"SHOW FUNCTIONS LIKE '%date%'\"

COPY writes a result to a file, in the format of the file's extension.
  polars -c \"COPY (SELECT * FROM 'sales.parquet') TO 'sales.csv'\"

A struct literal builds a struct: {'name': value, ...}. A dot reads a field, as
in \"user\".country. Quote a name that is a SQL keyword, such as \"user\".
  polars -c \"SELECT {'id': 1, 'name': 'x'} AS s\"

The --format option sets how results are written:
- preview (the default): the first 10 rows and 8 columns, and the row count.
  It counts at most 10,000 rows of the last query, so it can miss an error in
  a later row; it says when it stopped early.
- table: every row and column, held in memory; values over 10,000 characters
  are cut.
- csv, ndjson: every row, as text; csv has no nested columns.
- parquet, arrow-stream: one binary file, so only the last statement may
  return rows.
Both preview and table print DESCRIBE and EXPLAIN in full.

COPY ... TO STDOUT (FORMAT <name>) writes its rows to standard output in the
format it names, not in that of --format. With a binary format, such as
parquet, it must be the last statement and the only one that returns rows.

Only query results go to standard output; a preview also notes what it left
out. Statements such as CREATE TABLE or COPY ... TO a file print nothing when
they succeed.

Exit codes:
  0    every statement succeeded
  1    a statement failed
  2    the command line could not be used
  101  internal error (a bug)
  130  stopped by Ctrl-C (SIGINT). On Unix the process ends by the signal, as it
       does by SIGTERM (143) and SIGHUP (129). A third signal ends it at once.
  141  the reader closed the output (SIGPIPE), as head does; the run stopped

This command is unstable: its options and output can change in any release.";

/// The width that the help is wrapped to.
const HELP_WIDTH: usize = 80;

/// The help after the options; the readers' options come from polars-sql.
fn after_help() -> String {
    let mut help = String::from(HELP_BEFORE_READERS);
    for reader in READERS {
        let Some(options) = keywords::table_function_options(reader) else {
            continue;
        };
        // `- read_csv: a, b,` and continued lines indented by two.
        let mut line = format!("- {reader}:");
        for word in options.join(", ").split(' ') {
            if line.len() + 1 + word.len() > HELP_WIDTH {
                help.push_str(&line);
                help.push('\n');
                line = " ".to_string();
            }
            line.push(' ');
            line.push_str(word);
        }
        help.push_str(&line);
        help.push('\n');
    }
    if cfg!(feature = "iceberg") {
        help.push_str(HELP_ICEBERG);
    }
    help.push_str(HELP_AFTER_READERS);
    help
}

/// The command line of `polars`.
#[derive(Debug, Parser)]
#[command(
    name = "polars",
    bin_name = "polars",
    version,
    about = "Run SQL with Polars",
    after_help = after_help()
)]
pub struct Args {
    /// Run the SQL given on the command line
    #[arg(short = 'c', long, value_name = "SQL", conflicts_with = "file")]
    command: Option<String>,

    /// Run the SQL script in FILE
    #[arg(short = 'f', long, value_name = "FILE")]
    file: Option<PathBuf>,

    /// How results are written
    #[arg(
        long,
        value_enum,
        value_name = "FMT",
        default_value_t,
        hide_possible_values = true,
        long_help = "How results are written: preview, table, csv, ndjson, parquet or\narrow-stream (see below)"
    )]
    format: Format,

    /// Refuse statements that write files, such as COPY to a file
    #[arg(long, env = "POLARS_READ_ONLY", value_parser = FalseyValueParser::new())]
    read_only: bool,

    /// Show the plan and the context of an error
    #[arg(long)]
    verbose: bool,

    // `-o`, the output option of the old `polars-cli` (up to 0.9.0), is refused with a pointer to
    // `--format`.
    #[arg(short = 'o', hide = true, value_parser = old_output)]
    #[allow(dead_code)]
    output: Option<String>,
}

fn old_output(mode: &str) -> Result<String, String> {
    let format = match mode {
        "json" => "ndjson",
        "arrow" => "arrow-stream",
        "markdown" | "md" => "table",
        mode => mode,
    };
    Err(format!("-o is now --format; use --format {format}"))
}

/// Where the SQL script comes from.
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    /// The value of `-c`.
    Command(String),
    /// The file named with `-f`.
    File(PathBuf),
    Stdin,
}

impl Input {
    pub fn name(&self) -> String {
        match self {
            Input::Command(_) => "<command>".to_string(),
            Input::File(path) => path.display().to_string(),
            Input::Stdin => "<stdin>".to_string(),
        }
    }
}

impl Args {
    pub fn format(&self) -> Format {
        self.format
    }

    pub fn read_only(&self) -> bool {
        self.read_only
    }

    pub fn read_only_origin(&self) -> Option<&'static str> {
        let flag = || {
            std::env::args_os().skip(1).any(|arg| {
                arg == "--read-only" || arg.to_string_lossy().starts_with("--read-only=")
            })
        };
        match (self.read_only, flag()) {
            (false, _) => None,
            (true, true) => Some("--read-only"),
            (true, false) => Some("POLARS_READ_ONLY"),
        }
    }

    pub fn verbose(&self) -> bool {
        self.verbose
    }

    pub fn input(self) -> Input {
        match (self.command, self.file) {
            (Some(sql), _) => Input::Command(sql),
            (None, Some(path)) => Input::File(path),
            (None, None) => Input::Stdin,
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::error::ErrorKind;

    use super::*;

    fn parse(args: &[&str]) -> Result<Args, clap::Error> {
        Args::try_parse_from(std::iter::once(&"polars").chain(args))
    }

    fn input(args: &[&str]) -> Input {
        parse(args).unwrap().input()
    }

    #[test]
    fn inputs() {
        let command = Input::Command("SELECT 1".to_string());
        assert_eq!(input(&["-c", "SELECT 1"]), command);
        assert_eq!(input(&["--command", "SELECT 1"]), command);

        let file = Input::File(PathBuf::from("query.sql"));
        assert_eq!(input(&["-f", "query.sql"]), file);
        assert_eq!(input(&["--file", "query.sql"]), file);

        assert_eq!(input(&[]), Input::Stdin);
    }

    #[test]
    fn formats() {
        assert_eq!(parse(&[]).unwrap().format(), Format::Preview);
        for (name, format) in [
            ("preview", Format::Preview),
            ("table", Format::Table),
            ("csv", Format::Csv),
            ("ndjson", Format::Ndjson),
            ("parquet", Format::Parquet),
            ("arrow-stream", Format::ArrowStream),
        ] {
            assert_eq!(parse(&["--format", name]).unwrap().format(), format);
            assert_eq!(format.to_string(), name);
        }
    }

    #[test]
    fn read_only() {
        assert!(parse(&["--read-only"]).unwrap().read_only());
    }

    #[test]
    fn help_and_version() {
        for (flag, kind) in [
            ("-h", ErrorKind::DisplayHelp),
            ("--help", ErrorKind::DisplayHelp),
            ("-V", ErrorKind::DisplayVersion),
            ("--version", ErrorKind::DisplayVersion),
        ] {
            let request = parse(&[flag]).unwrap_err();
            assert_eq!(request.kind(), kind);
            assert_eq!(request.exit_code(), 0);
        }
    }

    #[test]
    fn usage_errors() {
        for args in [
            &["-c"][..],
            &["-c", "SELECT 1", "-f", "query.sql"],
            &["-c", "SELECT 1", "-c", "SELECT 2"],
            &["--unknown"],
            &["--format", "xml"],
            // Nothing on the command line turns it off again.
            &["--read-only=false"],
            &["query.sql"],
            &["-o", "csv"],
        ] {
            assert_eq!(parse(args).unwrap_err().exit_code(), 2, "{args:?}");
        }
    }
}
