output "db_instance_identifier" {
  description = "RDS PostgreSQL instance identifier."
  value       = aws_db_instance.postgres.identifier
}

output "db_endpoint" {
  description = "RDS PostgreSQL endpoint address."
  value       = aws_db_instance.postgres.address
}

output "ssm_parameter_prefix" {
  description = "SSM Parameter Store path prefix for application secrets."
  value       = local.ssm_prefix
}
