# deploy/

- `docker-compose.yml`: postgres, redis, mlflow, api, dashboard. Start with `make up` and stop with `make down`.
  Host ports (all on 127.0.0.1, override via `PG_*_PORT` in `.env`): API 8000, dashboard 8090, MLflow 15050, Postgres 15432, Redis 16379.
- MLflow uses a SQLite store inside its volume for now. It moves to Postgres in Phase 4 if needed
  (that needs a psycopg2-enabled image).
- **GPU worker (Phase 4+):** runs on the GPU host, outside compose, with `uv sync --extra ml --extra infra`,
  then `rq worker` pointed at `PROBEGUARD_REDIS_URL`. Notes will be added in Phase 4.
- Nothing in this stack sends traffic to third-party model APIs (ethics rule 1).
