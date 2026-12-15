#!/bin/sh
# Mirror required third-party images from an upstream registry (or Artifactory remote proxy)
# into our Artifactory namespace so CI and Kubernetes pull exclusively from Artifactory.
#
# Usage:
#   ARTIFACTORY_REGISTRY=artifactory.example.com \
#   ARTIFACTORY_NAMESPACE=docker-local/sfrag \
#     sh scripts/mirror-images.sh [pgvector|python|k8s|docker|docker-dind ...]
set -eu

: "${ARTIFACTORY_REGISTRY:?ARTIFACTORY_REGISTRY is required (e.g. artifactory.example.com)}"
: "${ARTIFACTORY_NAMESPACE:?ARTIFACTORY_NAMESPACE is required (e.g. docker-local/sfrag)}"

UPSTREAM_REGISTRY="${UPSTREAM_REGISTRY:-docker.io}"
PGVECTOR_TAG="${PGVECTOR_TAG:-0.8.7-pg16}"
PYTHON_TAG="${PYTHON_TAG:-3.12-slim}"
KUBECTL_TAG="${KUBECTL_TAG:-1.36.7}"
DOCKER_TAG="${DOCKER_TAG:-27}"
TARGET_PLATFORM="${TARGET_PLATFORM:-linux/amd64}"
FORCE_MIRROR="${FORCE_MIRROR:-false}"

DEST_PREFIX="${ARTIFACTORY_REGISTRY%/}/${ARTIFACTORY_NAMESPACE#/}"
DEST_PREFIX="${DEST_PREFIX%/}"
UPSTREAM_PREFIX="${UPSTREAM_REGISTRY%/}"

if [ -n "${ARTIFACTORY_USER:-}" ] && [ -n "${ARTIFACTORY_PASSWORD:-}" ]; then
    printf '%s\n' "$ARTIFACTORY_PASSWORD" | docker login -u "$ARTIFACTORY_USER" --password-stdin "$ARTIFACTORY_REGISTRY"
fi

UPSTREAM_HOST="${UPSTREAM_PREFIX%%/*}"
if [ -n "${UPSTREAM_USER:-}" ] && [ -n "${UPSTREAM_PASSWORD:-}" ] && [ "$UPSTREAM_HOST" != "$ARTIFACTORY_REGISTRY" ]; then
    printf '%s\n' "$UPSTREAM_PASSWORD" | docker login -u "$UPSTREAM_USER" --password-stdin "$UPSTREAM_HOST"
fi

if [ "$#" -gt 0 ]; then
    TARGETS="$*"
else
    TARGETS="pgvector python k8s docker docker-dind"
fi

resolve_pair() {
    case "$1" in
        pgvector)
            SRC_REF="pgvector/pgvector:${PGVECTOR_TAG}"
            DST_REF="pgvector:${PGVECTOR_TAG}"
            ;;
        python)
            SRC_REF="library/python:${PYTHON_TAG}"
            DST_REF="python:${PYTHON_TAG}"
            ;;
        k8s)
            SRC_REF="alpine/k8s:${KUBECTL_TAG}"
            DST_REF="k8s:${KUBECTL_TAG}"
            ;;
        docker)
            SRC_REF="library/docker:${DOCKER_TAG}"
            DST_REF="docker:${DOCKER_TAG}"
            ;;
        docker-dind)
            SRC_REF="library/docker:${DOCKER_TAG}-dind"
            DST_REF="docker:${DOCKER_TAG}-dind"
            ;;
        *)
            echo "unknown image key: $1 (expected: pgvector, python, k8s, docker, docker-dind)" >&2
            return 1
            ;;
    esac
}

for target in $TARGETS; do
    resolve_pair "$target"
    dst="${DEST_PREFIX}/${DST_REF}"
    if [ "$FORCE_MIRROR" != "true" ] && docker manifest inspect "$dst" >/dev/null 2>&1; then
        echo "exists, skipping: $dst"
        continue
    fi
    if [ -z "$UPSTREAM_PREFIX" ]; then
        echo "UPSTREAM_REGISTRY must be non-empty to mirror $dst" >&2
        exit 1
    fi
    src="${UPSTREAM_PREFIX}/${SRC_REF}"
    echo "mirroring $src -> $dst ($TARGET_PLATFORM)"
    docker pull --platform "$TARGET_PLATFORM" "$src"
    docker tag "$src" "$dst"
    docker push "$dst"
done
