#!/bin/sh
# Run at a clean checkout's root with Go, Git and sha256sum.
set -eu
if [ "$#" -ne 1 ] || [ ! -f cmd/openai/main.go ]; then
    echo "usage: scripts/dist.sh NEW_DIRECTORY_OUTSIDE_CHECKOUT (from the repository root)" >&2
    exit 2
fi
out=$1
revision=$(git rev-parse HEAD)
if [ -n "$(git status --porcelain)" ]; then
    echo 'Build from a clean checkout.' >&2
    exit 1
fi
command -v sha256sum >/dev/null
mkdir -- "$out"
export CGO_ENABLED=0 GOWORK=off
for os in linux darwin windows; do
    for arch in amd64 arm64; do
        file=picatz-openai-$os-$arch
        if [ "$os" = windows ]; then file=$file.exe; fi
        echo "Building $file" >&2
        GOOS=$os GOARCH=$arch go build -mod=readonly -buildvcs=true -trimpath -ldflags='-s -w' -o "$out/$file" ./cmd/openai
    done
done
if [ "$(git rev-parse HEAD)" != "$revision" ] || [ -n "$(git status --porcelain)" ]; then
    echo 'Checkout changed during build. Discard the output.' >&2
    exit 1
fi
cp LICENSE "$out/"
printf '%s\n' "$revision" > "$out/REVISION"
(cd "$out" && sha256sum LICENSE REVISION picatz-openai-* > SHA256SUMS && sha256sum -c SHA256SUMS)
