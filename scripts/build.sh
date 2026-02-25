#!/usr/bin/env bash
# Build all Docker images for the ML platform.
# Run from repository root.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

REGISTRY="${REGISTRY:-}"
TAG="${TAG:-latest}"

build_image() {
  local name=$1
  local dockerfile=$2
  local img="${REGISTRY}${name}:${TAG}"
  echo "Building $img ..."
  docker build -t "$img" -f "$dockerfile" .
}

build_image ml-orchestrator orchestrator/Dockerfile
build_image ml-classification inference/classification/Dockerfile
build_image ml-detection inference/detection/Dockerfile
build_image ml-segmentation inference/segmentation/Dockerfile

echo "Done. Images:"
docker images | grep -E "ml-(orchestrator|classification|detection|segmentation)"
