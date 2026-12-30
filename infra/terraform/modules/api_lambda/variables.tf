variable "project_name" {
  description = "Project prefix for resource naming."
  type        = string
}

variable "environment" {
  description = "Deployment environment (e.g. prod)."
  type        = string
}

variable "ssm_parameter_prefix" {
  description = "SSM Parameter Store prefix for cold-start secret loading."
  type        = string
}

variable "lambda_image_tag" {
  description = "Initial ECR image tag for the Lambda function (pushed before first full apply)."
  type        = string
  default     = "latest"
}

variable "lambda_memory_mb" {
  description = "Lambda memory allocation in MB."
  type        = number
  default     = 1024
}

variable "lambda_timeout_secs" {
  description = "Lambda timeout in seconds (must stay below API Gateway HTTP API 30s max)."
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

variable "log_retention_days" {
  description = "CloudWatch Logs retention period in days."
  type        = number
  default     = 14
}

variable "api_throttling_rate_limit" {
  description = "API Gateway steady-state requests per second limit."
  type        = number
  default     = 20
}

variable "api_throttling_burst_limit" {
  description = "API Gateway burst limit."
  type        = number
  default     = 40
}

variable "dashboard_json_path" {
  description = "Filesystem path to the CloudWatch Dashboard JSON template."
  type        = string
}
