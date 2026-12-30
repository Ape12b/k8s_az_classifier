# TitanOps: End-to-End MLOps Deployment with Kubernetes, Azure Arc, and GitOps

## Project Overview

This historical portfolio project demonstrates deployment of a Titanic Survival Prediction API using a GitOps workflow managed by Azure Arc and FluxCD. The application is containerized with Docker, served through FastAPI, and deployed to Kubernetes as a microservice exposed through both a local Kubernetes LoadBalancer and a public Cloudflare Tunnel.

The project also includes a browser-based interactive interface built with Gradio, allowing users to interact with the machine learning model through a web UI.

## Demo

[![Watch the Demo](https://github.com/Ape12b/k8s_az_classifier/blob/main/demo-preview.gif)](https://github.com/Ape12b/k8s_az_classifier/blob/main/demo.mp4)

---

# Architecture

```text
GitHub Repository
        ↓
FluxCD GitOps Sync
        ↓
Azure Arc Connected Kubernetes Cluster
        ↓
FastAPI Application
        ├── REST API (/predict)
        └── Gradio GUI (/gui)
        ↓
Kubernetes LoadBalancer Service
        ↓
Cloudflare Tunnel
        ↓
Public HTTPS Endpoint
```

---

# Technical Specifications

| Component | Specification |
|---|---|
| Python Version | Python 3.11 Slim |
| API Framework | FastAPI |
| GUI Framework | Gradio |
| ML Frameworks | Scikit-Learn 1.8.0, XGBoost 3.2.0 |
| Container Runtime | Docker |
| Orchestration | Kubernetes |
| GitOps Tooling | Azure Arc, FluxCD |
| Deployment Strategy | Recreate / Rolling Update |
| Service Type | LoadBalancer |
| Public Exposure | Cloudflare Tunnel |
| Domain | apratim-projects.com |

---

# Public URLs

| Service | URL |
|---|---|
| Root API | `https://api.apratim-projects.com` |
| Prediction Endpoint | `https://api.apratim-projects.com/predict` |
| Gradio GUI | `https://api.apratim-projects.com/gui` |

---

# Cloudflare Tunnel Setup

## Authenticate with Cloudflare

```bash
cloudflared login
```

## Create Named Tunnel

```bash
cloudflared tunnel create titanic-api
```

## Configure Tunnel

```yaml
tunnel: <TUNNEL-UUID>
credentials-file: /home/user/.cloudflared/<UUID>.json

ingress:
  - hostname: api.apratim-projects.com
    service: http://192.168.1.213:80

  - service: http_status:404
```

## Create DNS Route (optional; only for an authorized domain and cluster)

```bash
cloudflared tunnel route dns titanic-api api.apratim-projects.com
```

## Run Tunnel

```bash
cloudflared tunnel run titanic-api
```

---

# API Example

```bash
curl -X POST "https://api.apratim-projects.com/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "Pclass": 3,
       "Name": "Braund, Mr. Owen Harris",
       "Sex": "male",
       "Age": 22,
       "SibSp": 1,
       "Parch": 0,
       "Ticket": "A/5 21171",
       "Fare": 7.25,
       "Cabin": null,
       "Embarked": "S"
     }'
```

---

# Gradio GUI

The project includes a mounted Gradio interface accessible at:

```text
https://api.apratim-projects.com/gui
```

The interface provides:

- Passenger name input
- Sex selector
- Age slider
- Passenger class dropdown
- Fare input
- Family size inputs
- Embarkation selection
- Cabin entry
- Real-time prediction results

---

# Security Recommendations

| Security Layer | Purpose |
|---|---|
| Cloudflare Zero Trust | Authentication and access control |
| API Keys | Restrict anonymous API usage |
| HTTPS Enforcement | Encrypt traffic |
| Rate Limiting | Prevent abuse |
| WAF Rules | Block malicious requests |

---

# Build and Deployment Commands

| Action | Command |
|---|---|
| Build Docker Image | `docker build -t titanic-predictor:local .` |
| Push Docker Image | `docker push <authorized-registry>/titanic-predictor:<tag>` |
| Force Flux Sync | `sudo kubectl annotate kustomization titanic-app-config-titanic -n flux-system reconcile.fluxcd.io/requestedAt=$(date +%s) --overwrite` |

---

# Debugging Commands

| Action | Command |
|---|---|
| Check Pods | `sudo kubectl get pods` |
| View Logs | `sudo kubectl logs -l app=titanic` |
| Describe Pod | `sudo kubectl describe pod <pod-name>` |
| Get Service IP | `sudo kubectl get svc titanic-service` |

---

# Project Summary

This project demonstrates:

- Kubernetes orchestration
- GitOps deployment with FluxCD
- Azure Arc hybrid-cloud management
- FastAPI REST APIs
- Gradio interactive ML interfaces
- Cloudflare secure tunneling
- Public HTTPS deployment
- Containerized machine learning serving

The result demonstrates hybrid-cloud MLOps patterns in the recorded demo. The live endpoints and current cluster state were not checked as part of this source review. The Titanic dataset is a learning example, not a real-world safety or risk decision tool.


## Offline input checks and local smoke test

This branch validates the request shape before preprocessing. Run `python -m unittest discover -s tests -q` to test the schema without loading model artifacts. For a separate local smoke test, build the image and bind it to loopback only:

```bash
docker build -t titanic-predictor:local .
docker run --rm -p 127.0.0.1:8080:80 titanic-predictor:local
curl http://127.0.0.1:8080/
```

Use the sample request with `http://127.0.0.1:8080/predict`. The trained preprocessor expects historical age/fare bins and sex-specific models; unsupported inputs are rejected rather than silently selecting a model. Only load trusted pickle artifacts. Before a public deployment, configure authentication, rate limits and health/readiness probes; do not trigger Flux or Azure reconciliation from this review branch.
