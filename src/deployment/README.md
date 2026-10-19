# deployment — the GCE VM

Milestone 2 runs the whole stack on one Compute Engine VM with Docker; later milestones
move the API to Cloud Run (MS3) and the embedding service to GKE (MS5).

| | |
|---|---|
| Project | `glimpse-512102` |
| VM | `glimpse-dev`, `e2-standard-4` (4 vCPU, 16 GB), Ubuntu 22.04, 60 GB, `us-central1-a` |
| Service account | `glimpse-dev@glimpse-512102.iam.gserviceaccount.com` attached to the VM (`cloud-platform` scope), so containers reach GCS and Vertex AI through the metadata server — **no key file on the VM** |
| Bucket | `gs://glimpse-512102-data` (raw library under `library/raw/`, DVC cache under `dvc/`) |
| Firewall | tag `glimpse-web`: tcp 3000 (app), 8000 (API), 8080 (MCP) |

![VM](../../docs/screenshots/gcp-vm-instance.png)

## Scripts

| Script | What |
|---|---|
| `create_vm.sh` | creates the VM with the startup script below (idempotent) |
| `vm-startup.sh` | first-boot bootstrap: Docker Engine + Compose plugin + git |
| `deploy.sh` | syncs the repository to the VM (`gcloud compute scp`), writes a `.env` without secrets, pulls the raw library from GCS, runs `docker compose up -d --build` |
| `firewall.sh` | opens the app ports for the `glimpse-web` tag |

```bash
bash src/deployment/create_vm.sh
bash src/deployment/firewall.sh
bash src/deployment/deploy.sh          # prints the public URLs at the end
```

Credentials: `gcloud` must be authenticated (user or service account with Compute
Admin); nothing secret is copied to the VM. The scripts log in as `glimpse@` because a
Windows numeric username is not a valid Linux login (`VM_USER` overrides it).

## Local vs VM

| | Laptop | VM |
|---|---|---|
| GPU | RTX 4050 (`docker-compose.gpu.yml`) | none; CLIP runs on CPU (~1k photos in 10 min) |
| GCP credentials | key file mounted at `/secrets` | attached service account |
| URL | http://localhost:3000 | http://<external IP>:3000 |
