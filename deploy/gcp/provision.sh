#!/usr/bin/env bash
# Creates the Google Cloud side of the deployment (billable; run once).
# Usage: PROJECT=<id> BILLING=<billing-account-id> ./provision.sh
# Prerequisites: gcloud installed, `gcloud auth login` done, project exists.
set -euo pipefail
: "${PROJECT:?}" "${BILLING:?}"
region=us-west1 zone=us-west1-b vm=ticker-change
here=$(cd "$(dirname "$0")" && pwd)
g() { gcloud --project="$PROJECT" --quiet "$@"; }

g services enable compute.googleapis.com iap.googleapis.com billingbudgets.googleapis.com

# Alerts only: a budget does not stop spending.
g billing budgets create --billing-account="$BILLING" --display-name="$vm" \
  --budget-amount=40USD --filter-projects="projects/$PROJECT" \
  --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0

# Own network, so the default network's world-open SSH rule never applies.
g compute networks create $vm --subnet-mode=custom
g compute networks subnets create $vm --network=$vm --region=$region --range=10.10.0.0/24
g compute firewall-rules create $vm-web --network=$vm --allow=tcp:80,tcp:443 --target-tags=web
g compute firewall-rules create $vm-iap-ssh --network=$vm --allow=tcp:22 \
  --source-ranges=35.235.240.0/20

# Standard network tier: first 200 GiB/month of egress is free.
g compute addresses create $vm --region=$region --network-tier=STANDARD
ip=$(g compute addresses describe $vm --region=$region --format='value(address)')

# No service account: the app calls no Google Cloud API.
g compute instances create $vm --zone=$zone --machine-type=e2-medium \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=30GB --boot-disk-type=pd-balanced \
  --subnet=$vm --address="$ip" --network-tier=STANDARD --tags=web \
  --no-service-account --no-scopes \
  --shielded-secure-boot --shielded-vtpm --shielded-integrity-monitoring \
  --metadata-from-file=startup-script="$here/startup.sh"

g compute resource-policies create snapshot-schedule $vm-daily --region=$region \
  --daily-schedule --start-time=09:00 --max-retention-days=7
g compute disks add-resource-policies $vm --zone=$zone --resource-policies=$vm-daily
echo "VM address: $ip"
