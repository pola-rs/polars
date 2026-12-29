FROM gcr.io/distroless/cc-debian13
ARG TARGETARCH
COPY polars-$TARGETARCH /usr/local/bin/polars
WORKDIR /workspace
ENTRYPOINT ["polars"]
