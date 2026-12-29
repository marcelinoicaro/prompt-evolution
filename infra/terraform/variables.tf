variable "project_id" {
  description = "Existing Google Cloud project ID where Vertex AI will run."
  type        = string
}

variable "region" {
  description = "Default Google Cloud region for provider operations."
  type        = string
  default     = "us-central1"
}

variable "create_runner_sa" {
  description = "Create a least-privilege service account (no static keys) for running experiments via impersonation or workload identity."
  type        = bool
  default     = true
}

variable "runner_impersonators" {
  description = "Optional IAM members (e.g. [\"user:you@example.com\"]) allowed to impersonate the runner service account without creating keys."
  type        = list(string)
  default     = []
}

variable "billing_account_id" {
  description = "Optional Cloud Billing Account ID (XXXXXX-XXXXXX-XXXXXX). When set, creates a monthly budget alert."
  type        = string
  default     = ""
  sensitive   = true
}

variable "monthly_budget_amount" {
  description = "Monthly budget alert amount in the billing account currency."
  type        = number
  default     = 40

  validation {
    condition     = var.monthly_budget_amount > 0
    error_message = "monthly_budget_amount must be greater than 0."
  }
}

variable "budget_currency_code" {
  description = "ISO-4217 currency code matching your Cloud Billing Account currency (e.g. USD, BRL, EUR)."
  type        = string
  default     = "USD"
}

variable "budget_scope_vertex_only" {
  description = "When true, scope the billing budget to Vertex AI (aiplatform.googleapis.com) only."
  type        = bool
  default     = true
}
