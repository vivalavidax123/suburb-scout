variable "project_name" {
  description = "Project prefix for IAM role naming."
  type        = string
}

variable "environment" {
  description = "Deployment environment (e.g. prod)."
  type        = string
}

variable "create_oidc_provider" {
  description = "Create the GitHub Actions OIDC provider (set false if one already exists in the account)."
  type        = bool
  default     = true
}

variable "github_oidc_subject" {
  description = "Exact OIDC subject claim allowed to assume the deploy role."
  type        = string
  default     = "repo:vivalavidax123/suburb-scout:ref:refs/heads/main"
}

variable "ecr_repository_arn" {
  description = "Target ECR repository ARN."
  type        = string
}

variable "lambda_function_arn" {
  description = "Target Lambda function ARN."
  type        = string
}
