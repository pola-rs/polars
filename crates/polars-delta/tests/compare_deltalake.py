"""Compares the plugin's file tables (Arrow IPC, from the `dump_file_tables` test) with deltalake's.

python compare_deltalake.py <dump dir>
"""

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
from deltalake import DeltaTable

DATA = Path(__file__).parent / "data"
dump = Path(sys.argv[1])
checked = 0
total_diffs = 0
for arrow_file in sorted(dump.glob("*.arrow")):
    name = arrow_file.stem
    ours = ipc.open_file(arrow_file).read_all()
    dt = DeltaTable(str(DATA / name))
    checked += 1
    uris = dt.file_uris()
    actions = dt.get_add_actions(flatten=True)
    actions = pa.table(actions)
    print(
        f"=== {name}: ours {ours.num_rows} files, deltalake {len(uris)} files ({ours.schema.names})"
    )
    our_paths = ours["path"].to_pylist()
    # Ours are plain filesystem paths, like file_uris().
    decoded = list(our_paths)
    # The ordered lists: an order or a duplicate that differs counts.
    paths_equal = decoded == list(uris)
    print("  paths equal as ordered lists (ours URL-decoded):", paths_equal)
    print(
        "  e.g. ours",
        our_paths[-1].rsplit("/", 3)[-3:],
        "deltalake",
        uris[-1].rsplit("/", 3)[-3:],
    )

    # Align rows by file name (the last path segment, unique).
    def key(p):
        return p.rsplit("/", 1)[-1]

    theirs = {key(p): i for i, p in enumerate(actions["path"].to_pylist())}
    diffs = 0 if paths_equal else 1

    def cmp(label, a, b):
        global diffs
        if a != b:
            diffs += 1
            print(f"   DIFF {label}: ours={a!r} deltalake={b!r}")

    names = set(actions.schema.names)
    for i, p in enumerate(our_paths):
        j = theirs[key(p)]
        cmp(
            f"{key(p)[:20]} size",
            ours["size"][i].as_py(),
            actions["size_bytes"][j].as_py(),
        )
        cmp(
            f"{key(p)[:20]} num_records",
            ours["num_records"][i].as_py(),
            actions["num_records"][j].as_py() if "num_records" in names else None,
        )
        for struct_col, prefix in [
            ("partition", "partition."),
            ("min", "min."),
            ("max", "max."),
            ("null_count", "null_count."),
        ]:
            if struct_col not in ours.schema.names:
                continue
            for f in ours.schema.field(struct_col).type:
                a = ours[struct_col][i].as_py()
                a = None if a is None else a[f.name]
                col = prefix + f.name
                b = actions[col][j].as_py() if col in names else "<absent>"
                if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
                    continue
                if a != b:
                    diffs += 1
                    print(
                        f"   DIFF {key(p)[:20]} {col} [{f.type}]: ours={a!r} deltalake={b!r} ({actions.schema.field(col).type if col in names else 'n/a'})"
                    )
    print("  value differences:", diffs)
    total_diffs += diffs

if checked == 0:
    sys.exit(f"no .arrow files in {dump}: nothing was compared")
if total_diffs:
    sys.exit(f"{total_diffs} difference(s) from deltalake")
