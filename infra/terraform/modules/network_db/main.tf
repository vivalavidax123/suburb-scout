data "aws_caller_identity" "current" {}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

resource "random_password" "db" {
  length  = 32
  special = false
}

resource "aws_db_subnet_group" "postgres" {
  name       = "${var.project_name}-${var.environment}-db-subnets"
  subnet_ids = data.aws_subnets.default.ids
}

resource "aws_security_group" "postgres" {
  name        = "${var.project_name}-${var.environment}-rds-sg"
  description = "PostgreSQL access for Suburb Scout RDS (fail-closed by default)."
  vpc_id      = data.aws_vpc.default.id

  dynamic "ingress" {
    for_each = var.allowed_db_cidrs
    content {
      description = "PostgreSQL TLS ingress"
      from_port   = 5432
      to_port     = 5432
      protocol    = "tcp"
      cidr_blocks = [ingress.value]
    }
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_db_parameter_group" "postgres16" {
  name        = "${var.project_name}-${var.environment}-pg16"
  family      = "postgres16"
  description = "Enforce TLS connections to PostgreSQL 16."

  parameter {
    name  = "rds.force_ssl"
    value = "1"
  }
}

resource "aws_db_instance" "postgres" {
  identifier              = "${var.project_name}-${var.environment}-pg"
  engine                  = "postgres"
  engine_version          = var.postgres_engine_version
  instance_class          = var.db_instance_class
  allocated_storage       = var.db_allocated_storage_gb
  storage_type            = "gp3"
  storage_encrypted       = true
  db_name                 = var.db_name
  username                = var.db_username
  password                = random_password.db.result
  port                    = 5432
  db_subnet_group_name    = aws_db_subnet_group.postgres.name
  vpc_security_group_ids  = [aws_security_group.postgres.id]
  parameter_group_name    = aws_db_parameter_group.postgres16.name
  publicly_accessible     = true
  multi_az                = false
  backup_retention_period = 1
  deletion_protection     = false
  skip_final_snapshot     = true
  apply_immediately       = true
}

locals {
  ssm_prefix = "/${var.project_name}/${var.environment}"
  database_url = format(
    "postgresql+psycopg://%s:%s@%s:%d/%s?sslmode=require&connect_timeout=5",
    var.db_username,
    urlencode(random_password.db.result),
    aws_db_instance.postgres.address,
    aws_db_instance.postgres.port,
    var.db_name,
  )
}

resource "aws_ssm_parameter" "database_url" {
  name        = "${local.ssm_prefix}/database_url"
  description = "PostgreSQL connection URI for Suburb Scout (TLS enforced, 5s connect timeout)."
  type        = "SecureString"
  value       = local.database_url
}

resource "aws_ssm_parameter" "redis_url" {
  name        = "${local.ssm_prefix}/redis_url"
  description = "External TLS Redis URI (e.g. Upstash rediss://...). Update out-of-band."
  type        = "SecureString"
  value       = "rediss://placeholder.invalid:6379/0"

  lifecycle {
    ignore_changes = [value]
  }
}

# --- Cost Guard: Nightly RDS stop via EventBridge Scheduler (manual start before demos) ---

resource "aws_scheduler_schedule_group" "rds_cost_guard" {
  name = "${var.project_name}-${var.environment}-rds-guard"
}

data "aws_iam_policy_document" "scheduler_assume" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }

    condition {
      test     = "ArnEquals"
      variable = "aws:SourceArn"
      values   = [aws_scheduler_schedule_group.rds_cost_guard.arn]
    }
  }
}

resource "aws_iam_role" "rds_nightly_stop" {
  name               = "${var.project_name}-${var.environment}-rds-nightly-stop"
  assume_role_policy = data.aws_iam_policy_document.scheduler_assume.json
}

data "aws_iam_policy_document" "rds_nightly_stop" {
  statement {
    effect    = "Allow"
    actions   = ["rds:StopDBInstance"]
    resources = [aws_db_instance.postgres.arn]
  }
}

resource "aws_iam_role_policy" "rds_nightly_stop" {
  name   = "stop-rds-instance"
  role   = aws_iam_role.rds_nightly_stop.id
  policy = data.aws_iam_policy_document.rds_nightly_stop.json
}

resource "aws_scheduler_schedule" "rds_nightly_stop" {
  name                         = "${var.project_name}-${var.environment}-rds-nightly-stop"
  group_name                   = aws_scheduler_schedule_group.rds_cost_guard.name
  description                  = "Stop RDS PostgreSQL every night to avoid idle compute charges."
  schedule_expression          = var.rds_nightly_stop_cron
  schedule_expression_timezone = var.schedule_timezone

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = "arn:aws:scheduler:::aws-sdk:rds:stopDBInstance"
    role_arn = aws_iam_role.rds_nightly_stop.arn

    input = jsonencode({
      DbInstanceIdentifier = aws_db_instance.postgres.identifier
    })

    retry_policy {
      maximum_event_age_in_seconds = 300
      maximum_retry_attempts       = 2
    }
  }
}
