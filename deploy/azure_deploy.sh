#!/usr/bin/env bash
# Deploy the app to Azure Container Apps, building the image from ./Dockerfile in the cloud.
#
# Prerequisites: Azure CLI, `az login`, an active subscription.
#
#   RESOURCE_GROUP=healthrag-rg ./deploy/azure_deploy.sh
#
# Optional environment:
#   LOCATION (eastus)  APP_NAME (healthrag)  ENVIRONMENT_NAME (healthrag-env)
#   MIN_REPLICAS (1)   MAX_REPLICAS (5)      CONCURRENCY_PER_REPLICA (50)
#   MAX_IN_FLIGHT (100)                      SRE load-shedding limit per replica
#   REDIS_URL                                shared cache; stored as a Container Apps secret
#   AZURE_STORAGE_CONNECTION_STRING          artifact storage; stored as a secret
#   DRY_RUN=1                                print the az commands without running them
set -euo pipefail

: "${RESOURCE_GROUP:?set RESOURCE_GROUP (the Azure resource group to create or reuse)}"
LOCATION="${LOCATION:-eastus}"
APP_NAME="${APP_NAME:-healthrag}"
ENVIRONMENT_NAME="${ENVIRONMENT_NAME:-healthrag-env}"
MIN_REPLICAS="${MIN_REPLICAS:-1}"
MAX_REPLICAS="${MAX_REPLICAS:-5}"
CONCURRENCY_PER_REPLICA="${CONCURRENCY_PER_REPLICA:-50}"
MAX_IN_FLIGHT="${MAX_IN_FLIGHT:-100}"
DRY_RUN="${DRY_RUN:-0}"

cd "$(dirname "$0")/.."

# Print a command with secret values masked (dry run only; real runs execute it as-is).
mask() {
  local text="$1"
  [ -n "${REDIS_URL:-}" ] && text="${text//"$REDIS_URL"/***}"
  [ -n "${AZURE_STORAGE_CONNECTION_STRING:-}" ] && text="${text//"$AZURE_STORAGE_CONNECTION_STRING"/***}"
  printf '%s\n' "$text"
}

run() {
  if [ "$DRY_RUN" = "1" ]; then
    mask "+$(printf ' %q' "$@")"
  else
    "$@"
  fi
}

if [ "$DRY_RUN" != "1" ]; then
  command -v az >/dev/null || { echo "Azure CLI (az) not found" >&2; exit 1; }
  az account show >/dev/null 2>&1 || { echo "Not logged in: run 'az login'" >&2; exit 1; }
fi

echo "== 1. Resource group"
run az group create --name "$RESOURCE_GROUP" --location "$LOCATION" --output none

echo "== 2. Build the image in Azure and create the container app"
# `az containerapp up` creates the registry, environment and app, and builds from the Dockerfile.
run az containerapp up \
  --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" --location "$LOCATION" \
  --environment "$ENVIRONMENT_NAME" --source . \
  --ingress external --target-port 8000 \
  --env-vars "HEALTHRAG_MAX_IN_FLIGHT=$MAX_IN_FLIGHT"

echo "== 3. Secrets (only those provided)"
SECRETS=(); ENV_REFS=()
if [ -n "${REDIS_URL:-}" ]; then
  SECRETS+=("redis-url=$REDIS_URL"); ENV_REFS+=("REDIS_URL=secretref:redis-url")
fi
if [ -n "${AZURE_STORAGE_CONNECTION_STRING:-}" ]; then
  SECRETS+=("storage-conn=$AZURE_STORAGE_CONNECTION_STRING")
  ENV_REFS+=("AZURE_STORAGE_CONNECTION_STRING=secretref:storage-conn")
fi
if [ "${#SECRETS[@]}" -gt 0 ]; then
  run az containerapp secret set --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" --secrets "${SECRETS[@]}"
fi

echo "== 4. Autoscaling and environment"
UPDATE=(az containerapp update --name "$APP_NAME" --resource-group "$RESOURCE_GROUP"
  --min-replicas "$MIN_REPLICAS" --max-replicas "$MAX_REPLICAS"
  --scale-rule-name http-concurrency --scale-rule-type http
  --scale-rule-http-concurrency "$CONCURRENCY_PER_REPLICA")
if [ "${#ENV_REFS[@]}" -gt 0 ]; then
  UPDATE+=(--set-env-vars "${ENV_REFS[@]}")
fi
run "${UPDATE[@]}"

echo "== 5. Endpoint"
if [ "$DRY_RUN" = "1" ]; then
  run az containerapp show --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" \
    --query properties.configuration.ingress.fqdn --output tsv
  echo "(dry run: nothing was deployed)"
  exit 0
fi
FQDN="$(az containerapp show --name "$APP_NAME" --resource-group "$RESOURCE_GROUP" \
  --query properties.configuration.ingress.fqdn --output tsv)"
echo "URL: https://$FQDN"
curl --fail --silent --show-error --retry 5 --retry-delay 5 "https://$FQDN/health" && echo
