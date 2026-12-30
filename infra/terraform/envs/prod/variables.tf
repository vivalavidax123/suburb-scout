variable "aws_region" {
  description = "AWS deployment region."
  type        = string
  default     = "ap-southeast-2"
}

variable "project_name" {
  description = "Project prefix for naming and tags."
  type        = string
  default     = "suburb-scout"
}

variable "environment" {
  description = "Deployment environment name."
  type        = string
  default     = "prod"
}

variable "postgres_engine_version" {
  description = "RDS PostgreSQL engine version."
  type        = string
  default     = "16.6"
}

variable "db_instance_class" {
  description = "RDS instance class."
  type        = string
  default     = "db.t4g.micro"
}

variable "db_allocated_storage_gb" {
  description = "RDS gp3 storage in GB."
  type        = number
  default     = 20
}

variable "allowed_db_cidrs" {
  description = "CIDR blocks allowed to reach RDS port 5432 (fail-closed empty list by default)."
  type        = list(string)
  default     = []
}

variable "rds_nightly_stop_cron" {
  description = "Nightly RDS shutdown cron expression."
  type        = string
  default     = "cron(0 23 * * ? *)"
}

variable "schedule_timezone" {
  description = "IANA timezone for nightly RDS shutdown."
  type        = string
  default     = "Australia/Melbourne"
}

variable "lambda_image_tag" {
  description = "Initial ECR image tag for the Lambda function."
  type        = string
  default     = "latest"
}

variable "lambda_memory_mb" {
  description = "Lambda memory allocation in MB."
  type        = number
  default     = 1024
}

variable "lambda_timeout_secs" {
  description = "Lambda timeout in seconds."
  type        = number
  default     = 29
}

variable "bedrock_model_id" {
  description = "Amazon Bedrock Converse model ID."
  type        = string
  default     = "amazon.nova-micro-v1:0"
}

variable "bedrock_embedding_model_id" {
  description = "Amazon Bedrock embedding model ID."
  type        = string
  default     = "amazon.titan-embed-text-v2:0"
}

variable "embedding_provider" {
  description = "Embedding provider ('local' or 'bedrock')."
  type        = string
  default     = "local"
}

variable "metrics_namespace" {
  description = "CloudWatch EMF metrics namespace."
  type        = string
  default     = "SuburbScout"
}

variable "create_github_oidc_provider" {
  description = "Set false if token.actions.githubusercontent.com OIDC provider already exists."
  type        = bool
  default     = true
}

variable "github_oidc_subject" {
  description = "Exact GitHub Actions OIDC sub claim permitted to assume the deploy role."
  type        = string
  default     = "repo:vivalavidax123/suburb-scout:ref:refs/heads/main"
}

variable "create_monthly_budget" {
  description = "Create an AWS Budgets monthly alert (keep false if one already exists in the console)."
  type        = bool
  default     = false
}

variable "monthly_budget_usd" {
  description = "Monthly AWS budget threshold in USD (used only when create_monthly_budget = true)."
  type        = number
  default     = 50
}

variable "budget_alert_emails" {
  description = "Email recipients for budget alerts (used only when create_monthly_budget = true)."
  type        = list(string)
  default     = []
}
