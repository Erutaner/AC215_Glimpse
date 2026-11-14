# Shared settings for the deploy scripts. Override any of them in the environment,
# e.g. `TAG=ms3b bash src/search-service/deploy/build.sh`.
PROJECT="${PROJECT:-glimpse-512102}"
REGION="${REGION:-us-central1}"
REGISTRY="${REGISTRY:-$REGION-docker.pkg.dev/$PROJECT/glimpse}"
TAG="${TAG:-ms3}"
BUCKET="${BUCKET:-gs://glimpse-512102-data}"
# Service account with access to the bucket and the registry (the VM's account from MS2).
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-glimpse-dev@$PROJECT.iam.gserviceaccount.com}"
SERVICE="${SERVICE:-glimpse-search}"
# The selected fine-tuned model (Ji, MS3) and the index built from it.
RUN="${RUN:-ms3-siglip-b16-r64}"
MODEL="${MODEL:-siglip-vit-b16}"
INDEX_NAME="${INDEX_NAME:-$RUN-30k}"
INDEX_URI="${INDEX_URI:-$BUCKET/indexes/$INDEX_NAME}"
