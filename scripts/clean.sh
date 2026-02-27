#!/usr/bin/env bash
# Clean Docker resources for the ML platform.
# Run from repository root.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LEVEL="hard"
REMOVE_ALL_VOLUMES=false

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Clean Docker resources for the ML platform.

Options:
  --soft    Stop and remove containers and networks only
  --hard    (default) Also remove locally built images and build cache
  --full    Also remove all images and volumes (preserves model caches)
  --all     Used with --full to also remove model cache volumes
  -h, --help  Show this help message

Cleanup levels:
  --soft  : containers, networks
  --hard  : + local images, build cache
  --full  : + all images, grafana_data volume
  --full --all : + model cache volumes (torch-cache, yolo-weights, hf-cache)

Examples:
  $(basename "$0")              # Default --hard cleanup
  $(basename "$0") --soft       # Quick cleanup, keep images
  $(basename "$0") --full       # Full cleanup, preserve model caches
  $(basename "$0") --full --all # Nuclear cleanup, remove everything
EOF
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --soft)
      LEVEL="soft"
      shift
      ;;
    --hard)
      LEVEL="hard"
      shift
      ;;
    --full)
      LEVEL="full"
      shift
      ;;
    --all)
      REMOVE_ALL_VOLUMES=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      usage
      exit 1
      ;;
  esac
done

echo "Cleanup level: $LEVEL"

if [[ "$LEVEL" == "soft" ]]; then
  echo "Stopping and removing containers and networks..."
  docker compose -f docker-compose.yml down
  echo "Soft cleanup complete."
  exit 0
fi

if [[ "$LEVEL" == "hard" ]]; then
  echo "Stopping containers and removing local images..."
  docker compose -f docker-compose.yml down --rmi local
  echo "Pruning build cache..."
  docker builder prune -f
  echo "Hard cleanup complete."
  exit 0
fi

if [[ "$LEVEL" == "full" ]]; then
  if [[ "$REMOVE_ALL_VOLUMES" == true ]]; then
    echo "Stopping containers and removing all images and volumes..."
    docker compose -f docker-compose.yml down --rmi all -v
  else
    echo "Stopping containers and removing all images..."
    docker compose -f docker-compose.yml down --rmi all
    echo "Removing grafana_data volume (preserving model caches)..."
    docker volume rm vision_api_grafana_data 2>/dev/null || true
  fi
  echo "Pruning build cache..."
  docker builder prune -f
  echo "Full cleanup complete."
  exit 0
fi
