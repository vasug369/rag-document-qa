# Deploying to AWS ECS Fargate

```
            ALB ──► ECS service ragqa-api (Fargate, N tasks)
                        │        │          │
                        │        │          └── ElastiCache Redis   (rate limits)
                        │        └───────────── Amazon MQ RabbitMQ  (ingest jobs)
                        │                            │
                        └──► RDS PostgreSQL ◄── ECS service ragqa-worker (Fargate)
                             + pgvector
```

The API and the worker are the same image with different commands, deployed as
two ECS services so they scale on different signals: the API on request count
or CPU behind the ALB, the worker on RabbitMQ queue depth (a CloudWatch metric
from Amazon MQ driving Application Auto Scaling).

## One-time setup (not automated here)

1. **RDS PostgreSQL 16** with the `vector` extension available (RDS supports
   pgvector). Run migrations as the master user, then give `rag_app` a login:
   `rag-admin migrate && RAG_APP_PASSWORD=... rag-admin app-login`.
2. **Secrets Manager** entries named in the task definitions:
   `ragqa/database-url` (as `rag_app`, not the master user),
   `ragqa/admin-database-url` (schema owner; only the migration task gets it),
   `ragqa/rabbitmq-url`, `ragqa/redis-url`, `ragqa/gemini-api-key`.
3. **IAM**: an execution role that can read those secrets and pull from ECR,
   and an OIDC role GitHub Actions can assume (`AWS_DEPLOY_ROLE_ARN`).
4. **ECR repository** `ragqa`, an ECS cluster, and the two services.
5. Replace `<ACCOUNT_ID>` and `<REGION>` in `deploy/ecs/*.json`.

## Deploy

`.github/workflows/deploy.yml` is manual (`workflow_dispatch`). It builds and
pushes the image, runs migrations as a one-off Fargate task, then rolls both
services and waits for them to be stable.

## Status

These files are written and reviewed, but have **not** been run against a real
AWS account from this repository. Treat them as the deployment design, and
expect to adjust subnet, security group and role names to your account.
