FROM gcr.io/distroless/cc-debian13
LABEL org.opencontainers.image.licenses=MIT
ARG TARGETARCH
COPY $TARGETARCH/polars /usr/local/bin/polars
COPY $TARGETARCH/LICENSE /usr/share/licenses/polars-cli/LICENSE
# BuildKit's SBOM scanner cannot see the crates in the binary. It reads them from this file, which
# it finds by its `.cdx.json` extension.
COPY $TARGETARCH/polars-cli.cyclonedx.json /usr/share/sbom/polars-cli.cdx.json
WORKDIR /workspace
ENTRYPOINT ["polars"]
