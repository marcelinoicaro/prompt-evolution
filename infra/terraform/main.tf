provider "google" {
  project               = var.project_id
  region                = var.region
  user_project_override = true
  billing_project       = var.project_id
}

data "google_project" "current" {
  project_id = var.project_id
}

# Minimum required API for calling Gemini on Vertex AI via ADC.
# disable_on_destroy = false avoids disrupting other workloads in shared projects.
resource "google_project_service" "aiplatform" {
  project                    = var.project_id
  service                    = "aiplatform.googleapis.com"
  disable_on_destroy         = false
  disable_dependent_services = false
}

# Enabled only when configuring keyless service account impersonation.
resource "google_project_service" "iamcredentials" {
  count                      = var.create_runner_sa && length(var.runner_impersonators) > 0 ? 1 : 0
  project                    = var.project_id
  service                    = "iamcredentials.googleapis.com"
  disable_on_destroy         = false
  disable_dependent_services = false
}

# Least-privilege runner service account (NEVER create static JSON keys).
resource "google_service_account" "runner" {
  count        = var.create_runner_sa ? 1 : 0
  project      = var.project_id
  account_id   = "prompt-evolution-runner"
  display_name = "Prompt Evolution Runner"
  description  = "Least-privilege service account for running Vertex AI Gemini prompt evolution experiments."
}

resource "google_project_iam_member" "runner_vertex_user" {
  count   = var.create_runner_sa ? 1 : 0
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.runner[0].email}"

  depends_on = [google_project_service.aiplatform]
}

resource "google_service_account_iam_member" "runner_impersonators" {
  for_each           = var.create_runner_sa ? toset(var.runner_impersonators) : toset([])
  service_account_id = google_service_account.runner[0].name
  role               = "roles/iam.serviceAccountTokenCreator"
  member             = each.value

  depends_on = [google_project_service.iamcredentials]
}

# Optional Cloud Billing Budget alert (does not hard-stop calls; combine with local hard cap).
resource "google_project_service" "billingbudgets" {
  count                      = var.billing_account_id != "" ? 1 : 0
  project                    = var.project_id
  service                    = "billingbudgets.googleapis.com"
  disable_on_destroy         = false
  disable_dependent_services = false
}

resource "google_billing_budget" "vertex_ai" {
  count           = var.billing_account_id != "" ? 1 : 0
  billing_account = var.billing_account_id
  display_name    = "prompt-evolution-vertex-ai-budget"

  budget_filter {
    projects               = ["projects/${data.google_project.current.number}"]
    services               = var.budget_scope_vertex_only ? ["services/24E6-581D-38E5"] : null
    credit_types_treatment = "INCLUDE_ALL_CREDITS"
  }

  amount {
    specified_amount {
      currency_code = var.budget_currency_code
      units         = tostring(floor(var.monthly_budget_amount))
    }
  }

  threshold_rules {
    threshold_percent = 0.5
    spend_basis       = "CURRENT_SPEND"
  }

  threshold_rules {
    threshold_percent = 0.8
    spend_basis       = "CURRENT_SPEND"
  }

  threshold_rules {
    threshold_percent = 1.0
    spend_basis       = "CURRENT_SPEND"
  }

  threshold_rules {
    threshold_percent = 1.0
    spend_basis       = "FORECASTED_SPEND"
  }

  depends_on = [google_project_service.billingbudgets]
}
