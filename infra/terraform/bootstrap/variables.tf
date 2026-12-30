variable "aws_region" {
  description = "AWS region for the Terraform remote state bucket."
  type        = string
  default     = "ap-southeast-2"
}

variable "project_name" {
  description = "Project tag identifier."
  type        = string
  default     = "suburb-scout"
}

variable "state_bucket_name" {
  description = "Globally unique S3 bucket name for Terraform remote state."
  type        = string
}
