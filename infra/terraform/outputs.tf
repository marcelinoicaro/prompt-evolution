output "project_id" {
  description = "Configured GCP project ID."
  value       = var.project_id
}

output "runner_service_account_email" {
  description = "Least-privilege runner service account email (for keyless impersonation)."
  value       = var.create_runner_sa ? google_service_account.runner[0].email : null
}

output "billing_budget_name" {
  description = "Resource name of the Vertex AI billing budget, if created."
  value       = var.billing_account_id != "" ? google_billing_budget.vertex_ai[0].name : null
  sensitive   = true
}
