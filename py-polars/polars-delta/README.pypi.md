# polars-delta

This package is a companion of [Polars](https://pypi.org/project/polars/) and is not meant to be
used directly. It decodes Delta Lake deletion vectors, so that `polars.scan_delta` can apply them
lazily instead of loading all of them first.

To use it, install it next to Polars:

```bash
pip install polars-delta
```

See the [Polars documentation](https://docs.pola.rs/) and the
[Polars repository](https://github.com/pola-rs/polars) for usage and issues.
