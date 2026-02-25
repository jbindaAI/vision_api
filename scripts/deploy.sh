#!/usr/bin/env bash
# Deploy all Kubernetes manifests.
# Run from repository root. Requires kubectl and cluster access.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
K8S_DIR="${K8S_DIR:-$REPO_ROOT/k8s}"

echo "Applying manifests from $K8S_DIR ..."

# Order: monitoring config first, then services, then deployments that depend on them
kubectl apply -f "$K8S_DIR/monitoring/prometheus/config.yaml"
kubectl apply -f "$K8S_DIR/monitoring/prometheus/deployment.yaml"
kubectl apply -f "$K8S_DIR/monitoring/prometheus/service.yaml"
kubectl apply -f "$K8S_DIR/monitoring/grafana/deployment.yaml"

kubectl apply -f "$K8S_DIR/classification/"
kubectl apply -f "$K8S_DIR/detection/"
kubectl apply -f "$K8S_DIR/segmentation/"
kubectl apply -f "$K8S_DIR/orchestrator/"

echo "Deploy complete. Check: kubectl get pods, kubectl get svc"
