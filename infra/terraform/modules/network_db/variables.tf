variable "project_name" {
  description = "Project prefix for resource naming."
  type        = string
}

variable "environment" {
  description = "Deployment environment (e.g. prod)."
  type        = string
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
  description = "Allocated gp3 storage in GB."
  type        = number
  default     = 20
}

variable "db_name" {
  description = "Initial PostgreSQL database name."
  type        = string
  default     = "suburb_scout"
}

variable "db_username" {
  description = "Master PostgreSQL username."
  type        = string
  default     = "suburb_scout_admin"
}

variable "allowed_db_cidrs" {
  description = "CIDR blocks allowed to reach RDS port 5432 (fail-closed empty list by default)."
  type        = list(string)
  default     = []
}

variable "rds_nightly_stop_cron" {
  description = "EventBridge Scheduler cron expression for nightly RDS shutdown."
  type        = string
  default     = "cron(0 23 * * ? *)"
}

variable "schedule_timezone" {
  description = "IANA timezone for EventBridge Scheduler."
  type        = string
  default     = "Australia/Melbourne"
}
