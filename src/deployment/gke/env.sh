# Settings shared by the GKE scripts. Source it:  . src/deployment/gke/env.sh
# Every value can be overridden from the environment.
PROJECT="${PROJECT:-glimpse-512102}"
REGION="${REGION:-us-central1}"
ZONE="${ZONE:-us-central1-a}"
CLUSTER="${CLUSTER:-glimpse}"
NAMESPACE="${NAMESPACE:-glimpse}"
REGISTRY="${REGISTRY:-$REGION-docker.pkg.dev/$PROJECT/glimpse}"
# Reserved regional address behind the public URL; the frontend Service names its value.
ADDRESS_NAME="${ADDRESS_NAME:-glimpse-web}"
# Node pool: what "start" resizes to. One e2-standard-4 runs the whole app.
NODES="${NODES:-1}"
MACHINE_TYPE="${MACHINE_TYPE:-e2-standard-4}"
# Identity of the nodes (pulls images, writes logs) and of Cloud Build.
NODE_SA="${NODE_SA:-glimpse-dev@$PROJECT.iam.gserviceaccount.com}"
BUILD_SA="${BUILD_SA:-projects/$PROJECT/serviceAccounts/glimpse-dev@$PROJECT.iam.gserviceaccount.com}"
# Images built for the cluster: name=source folder.
IMAGES="frontend=src/frontend-app search-service=src/search-service api-service=src/api-service embed-service=src/model-deploy data-processor=src/data-processor data-collector=src/data-collector"
