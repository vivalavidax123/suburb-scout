terraform {
  required_version = ">= 1.10.0, < 2.0.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }

  backend "s3" {
    use_lockfile = true
  }
}

provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = var.project_name
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

module "network_db" {
  source = "../../modules/network_db"

  project_name            = var.project_name
  environment             = var.environment
  postgres_engine_version = var.postgres_engine_version
  db_instance_class       = var.db_instance_class
  db_allocated_storage_gb = var.db_allocated_storage_gb
  allowed_db_cidrs        = var.allowed_db_cidrs
  rds_nightly_stop_cron   = var.rds_nightly_stop_cron
  schedule_timezone       = var.schedule_timezone
}

module "api_lambda" {
  source = "../../modules/api_lambda"

  project_name               = var.project_name
  environment                = var.environment
  ssm_parameter_prefix       = module.network_db.ssm_parameter_prefix
  lambda_image_tag           = var.lambda_image_tag
  lambda_memory_mb           = var.lambda_memory_mb
  lambda_timeout_secs        = var.lambda_timeout_secs
  bedrock_model_id           = var.bedrock_model_id
  bedrock_embedding_model_id = var.bedrock_embedding_model_id
  embedding_provider         = var.embedding_provider
  metrics_namespace          = var.metrics_namespace
  dashboard_json_path        = "${path.module}/../../../cloudwatch/dashboard.json"
}

module "github_oidc" {
  source = "../../modules/github_oidc"

  project_name         = var.project_name
  environment          = var.environment
  create_oidc_provider = var.create_github_oidc_provider
  github_oidc_subject  = var.github_oidc_subject
  ecr_repository_arn   = module.api_lambda.ecr_repository_arn
  lambda_function_arn  = module.api_lambda.lambda_function_arn
}

resource "aws_budgets_budget" "monthly_cost" {
  count = var.create_monthly_budget ? 1 : 0

  name         = "${var.project_name}-${var.environment}-monthly-budget"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = var.budget_alert_emails
  }
}
