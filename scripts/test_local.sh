#!/usr/bin/env bash
# Run all services locally with Docker Compose.
# Run from repository root.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "Building and starting stack ..."
docker compose -f docker-compose.yml up --build -d

echo "Waiting for services to be ready ..."
sleep 5
for port in 8000 8001 8002 8003 9090 3000; do
  echo -n "Checking port $port ... "
  if [ "$port" = "9090" ]; then
    if curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$port/-/healthy" | grep -q 200; then
      echo "OK"
    else
      echo "waiting"
      sleep 3
    fi
  elif [ "$port" = "3000" ]; then
    if curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$port/api/health" | grep -q 200; then
      echo "OK"
    else
      echo "waiting"
      sleep 3
    fi
  else
    if curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$port/health" | grep -q 200; then
      echo "OK"
    else
      echo "waiting"
      sleep 3
    fi
  fi
done

echo "Orchestrator: http://127.0.0.1:8000"
echo "Classification: http://127.0.0.1:8001"
echo "Detection: http://127.0.0.1:8002"
echo "Segmentation: http://127.0.0.1:8003"
echo "Prometheus: http://127.0.0.1:9090"
echo "Grafana: http://127.0.0.1:3000 (admin/admin)"
