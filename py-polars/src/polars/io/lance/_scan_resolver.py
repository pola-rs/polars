from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import reduce
from time import perf_counter
from typing import TYPE_CHECKING, Any

from polars._utils.logging import eprint
from polars.io.lance._reader import LanceReaderBuilder
from polars.lazyframe.resolver._resolver import (
    LazyFrameResolver,
    ResolvedLazyFrameProps,
)
from polars.schema import Schema

if TYPE_CHECKING:
    import lance
    import pyarrow.compute as pc

    import polars as pl
    from polars._typing import StorageOptionsDict
    from polars.io.cloud._utils import NoPickleOption
    from polars.io.cloud.credential_provider._builder import CredentialProviderBuilder
    from polars.lazyframe.resolver._resolver import (
        FilterExpr,
    )


@dataclass(kw_only=True)
class LanceScanResolver(LazyFrameResolver):
    dataset_: NoPickleOption[lance.LanceDataset]
    dataset_uri_: str | None

    version: int | str | None
    storage_options: StorageOptionsDict | None
    credential_provider_builder: CredentialProviderBuilder | None

    def schema(self) -> Schema:
        """Fetch the schema of the dataset."""
        return Schema(self.dataset().schema)

    def arrow_fields(self) -> tuple[list[str], list[str], bool]:
        """Field names for filter conversion, see `LazyFrameResolver.arrow_fields`."""
        import pyarrow as pa

        # One fetch of the dataset for both lists.
        native_temporal = []
        extension = []
        for field in self.dataset().schema:
            if isinstance(field.type, pa.BaseExtensionType):
                # Extension types are not native temporal, even when backed by one.
                extension.append(field.name)
            elif (
                pa.types.is_timestamp(field.type) and field.type.unit != "s"
            ) or pa.types.is_date32(field.type):
                native_temporal.append(field.name)
        # Lance has its own filter semantics.
        return native_temporal, extension, True

    def cse_eq(self, other: object) -> bool:
        return (
            isinstance(other, LanceScanResolver)
            and self.dataset_uri() == other.dataset_uri()
            and self.version == other.version
            and self.storage_options == other.storage_options
            and (
                (
                    self.credential_provider_builder is None
                    and other.credential_provider_builder is None
                )
                or (
                    self.credential_provider_builder is not None
                    and other.credential_provider_builder is not None
                    and self.credential_provider_builder.stable_cache_key()
                    == other.credential_provider_builder.stable_cache_key()
                )
            )
        )

    def resolve_lazyframe(
        self,
        *,
        projection: list[str] | None,
        limit: int | None,
        filters: list[FilterExpr],
        filter_columns: list[str],  # noqa: ARG002
        filter_drop_columns_idx: int | None,
        existing_resolved_version_key: str | None,
    ) -> pl.LazyFrame | tuple[pl.LazyFrame | None, ResolvedLazyFrameProps]:
        """Construct a LazyFrame scan."""
        import polars as pl
        import polars._utils.logging

        verbose = polars._utils.logging.verbose()

        if verbose:
            eprint(
                "LanceScanResolver: resolve_lazyframe(): "
                f"version: {self.version}, "
                f"limit: {limit}, "
                f"projection: {projection}, "
                f"filter_drop_columns_idx: {filter_drop_columns_idx}"
            )

        dataset = self.dataset()
        schema = self.schema()
        projected_schema = (
            {x: schema[x] for x in projection} if projection is not None else schema
        )
        version = self.version if self.version is not None else dataset.version
        version_key = str(version)

        if (
            existing_resolved_version_key is not None
            and existing_resolved_version_key == version_key
        ):
            if verbose:
                eprint(
                    f"LanceScanResolver: resolve_lazyframe(): early return ({version_key = })"
                )

            return None, ResolvedLazyFrameProps(version_key=version_key)

        if verbose:
            eprint("LanceScanResolver: resolve_lazyframe(): dataset.get_fragments()")

        start_time = perf_counter()
        fragments = dataset.get_fragments()
        elapsed = perf_counter() - start_time

        if verbose:
            eprint(
                "LanceScanResolver: resolve_lazyframe(): dataset.get_fragments(): "
                f"{elapsed:.3f}s, "
                f"num_fragments: {len(fragments)}"
            )

        if verbose:
            eprint("LanceScanResolver: serialize fragments")

        start_time = perf_counter()
        fragment_ids = [f"{fragment.fragment_id}" for fragment in fragments]
        elapsed = perf_counter() - start_time

        if verbose:
            eprint(
                f"LanceScanResolver: resolve_lazyframe(): serialize fragments: {elapsed:.3f}s"
            )

        pushed_filters: list[pc.Expression] = []
        remaining_filters: list[pl.Expr] = []

        for filter_expr in filters:
            try:
                pa_expr = filter_expr.pyarrow_expr
            except Exception:
                pa_expr = None

            # `limit` must be applied before filters, but lance applies filters
            # before the limit, so filters cannot be pushed in the presence of a limit.
            if (
                limit is None
                and pa_expr is not None
                and is_filter_supported_by_lance(dataset, pa_expr)
            ):
                pushed_filters.append(pa_expr)
            else:
                remaining_filters.append(filter_expr.expr)

        if verbose and filters:
            eprint(
                "LanceScanResolver: resolve_lazyframe(): "
                f"filters pushed to lance: {len(pushed_filters)} / {len(filters)}"
            )

        lf = pl.scan_external_reader(
            LanceReaderBuilder(
                dataset=dataset,
                projected_schema=projected_schema,
                filter=(
                    reduce(operator.and_, pushed_filters) if pushed_filters else None
                ),
            ),
            sources=fragment_ids,
            schema=schema,
        )

        if limit is not None:
            lf = lf.head(limit)

        if projection is not None:
            lf = lf.select(projection) if projection else lf.drop("*")

        if remaining_filters:
            lf = lf.filter(reduce(pl.Expr.__and__, remaining_filters))

        # Filters not pushed to lance are applied by the returned LazyFrame.
        applied_filters = set(range(len(filters)))

        return lf, ResolvedLazyFrameProps(
            version_key=version_key,
            applied_filters=applied_filters,
        )

    #
    # Accessors
    #

    def dataset_uri(self) -> str:
        """Fetch the dataset URI."""
        if self.dataset_uri_ is None:
            assert self.dataset_.get() is not None
            self.dataset_uri_ = self.dataset().uri

        return self.dataset_uri_

    def dataset(self) -> lance.LanceDataset:
        """Fetch the LanceDataset object."""
        if self.dataset_.get() is None:
            import lance

            from polars.io.cloud.credential_provider._providers import (
                _get_credentials_from_provider_expiry_aware,
            )

            assert self.dataset_uri_ is not None

            credential_provider_creds = {}

            if self.credential_provider_builder and (
                provider := self.credential_provider_builder.build_credential_provider()
            ):
                credential_provider_creds = (
                    _get_credentials_from_provider_expiry_aware(provider) or {}
                )

            dataset = lance.dataset(
                uri=self.dataset_uri_,
                version=self.version,
                storage_options=(
                    {**(self.storage_options or {}), **credential_provider_creds}
                    if self.storage_options is not None
                    or self.credential_provider_builder is not None
                    else None
                ),
            )

            self.dataset_.set(dataset)

        dataset: lance.LanceDataset = self.dataset_.get()  # type: ignore[no-redef]

        if self.version is None:
            # Note: Not using `checkout_latest()`, as it mutates the dataset in-place,
            # which can race with readers from a previous query that are still
            # using the dataset ("RuntimeError: Already borrowed").
            if (latest_version := dataset.latest_version) != dataset.version:
                dataset = dataset.checkout_version(latest_version)
                self.dataset_.set(dataset)
        else:
            dataset = dataset.checkout_version(self.version)

        return dataset

    def __getstate__(self) -> dict[str, Any]:
        self.dataset_uri()
        return self.__dict__

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__ = state


def is_filter_supported_by_lance(
    dataset: lance.LanceDataset, filter: pc.Expression
) -> bool:
    """Check whether lance can evaluate the given filter."""
    try:
        # Planning errors on unsupported filters (e.g. functions without a
        # substrait conversion).
        dataset.scanner(filter=filter).explain_plan()
    except Exception:
        return False

    return True
