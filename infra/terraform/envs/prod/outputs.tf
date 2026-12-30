output "api_endpoint" {
  description = "Public HTTPS base URL of the API Gateway HTTP API."
  value       = module.api_lambda.api_endpoint
}

output "ecr_repository_name" {
  description = "ECR repository name for GitHub Actions vars.ECR_REPOSITORY."
  value       = module.api_lambda.ecr_repository_name
}

output "ecr_repository_url" {
  description = "ECR repository URL."
  value       = module.api_lambda.ecr_repository_url
}

output "lambda_function_name" {
  description = "Lambda function name for GitHub Actions vars.LAMBDA_FUNCTION_NAME."
  value       = module.api_lambda.lambda_function_name
}

output "github_deploy_role_arn" {
  description = "IAM role ARN for GitHub Actions secrets.AWS_DEPLOY_ROLE_ARN."
  value       = module.github_oidc.deploy_role_arn
}

output "rds_instance_identifier" {
  description = "RDS instance identifier (use with aws rds start-db-instance before demos)."
  value       = module.network_db.db_instance_identifier
}

output "ssm_parameter_prefix" {
  description = "SSM Parameter Store prefix for application secrets."
  value       = module.network_db.ssm_parameter_prefix
}
