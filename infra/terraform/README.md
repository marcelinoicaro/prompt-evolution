# Infrastructure (Terraform)

Minimal, security-first Google Cloud setup for running `prompt-evolution` on Vertex AI without API keys or static service account keys.

## What this creates

1. **Vertex AI API** (`aiplatform.googleapis.com`) enabled on your existing project (`disable_on_destroy = false` so destroying this stack never breaks other workloads in the project).
2. **Least-privilege runner service account** (`prompt-evolution-runner`) with only `roles/aiplatform.user` and **no JSON keys**. Optional `runner_impersonators` grants `roles/iam.serviceAccountTokenCreator` for keyless impersonation.
3. **Optional Billing Budget alert** (`$40 USD` default, scoped to Vertex AI) when `billing_account_id` is provided in your local `terraform.tfvars`.

> [!IMPORTANT]
> GCP Billing Budgets send **alerts** (with a billing delay) and do **not** automatically stop API calls. Always pair them with the hard local budget cap (`TOTAL_BUDGET_USD` / `RUN_BUDGET_USD`) enforced by the Python runner.

## Security rules

- **No API keys.** Authentication uses Application Default Credentials (ADC) with Vertex AI.
- **No static service account keys.** Use local user ADC or keyless service account impersonation.
- **No secrets or personal project IDs in Git.** `terraform.tfvars`, `*.tfstate*`, and `.env` are gitignored. Never commit them.

## Usage

1. Authenticate with ADC and set the quota project:

```bash
gcloud auth application-default login
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
```

2. Create your local `terraform.tfvars` (gitignored):

```bash
cp terraform.tfvars.example terraform.tfvars
```

3. Apply:

```bash
terraform init
terraform plan
terraform apply
```

4. *(Optional, strictest local auth)* Impersonate the least-privilege runner SA instead of using your broader user permissions:

```bash
gcloud auth application-default login \
  --impersonate-service-account="$(terraform output -raw runner_service_account_email)"
```
