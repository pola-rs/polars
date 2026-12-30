FROM gcr.io/distroless/cc-debian13
ARG TARGETARCH
COPY $TARGETARCH/polars /usr/local/bin/polars
# BuildKit's SBOM scanner cannot see the crates in the binary. It reads them from this file, which
# it finds by its `.cdx.json` extension.
COPY $TARGETARCH/polars-cli.cyclonedx.json /usr/share/sbom/polars-cli.cdx.json
WORKDIR /workspace
ENTRYPOINT ["polars"]
