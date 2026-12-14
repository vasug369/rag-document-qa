"""Operator CLI: migrations, tenants and API keys. Runs as the schema owner.

    rag-admin migrate
    rag-admin app-login            # LOGIN + password for rag_app, from RAG_APP_PASSWORD
    rag-admin create-tenant acme --rate-limit 120
    rag-admin issue-key acme       # prints the key once; only its hash is stored
    rag-admin revoke-key <prefix>
"""

from __future__ import annotations

import logging
import os

import psycopg
import typer
from psycopg import sql
from rich.console import Console

from .keys import generate_key
from .migrate import migrate as run_migrations
from .settings import get_service_settings

cli = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


def _admin() -> psycopg.Connection:
    return psycopg.connect(get_service_settings().admin_database_url, autocommit=True)


@cli.command()
def migrate() -> None:
    """Apply pending SQL migrations."""
    logging.basicConfig(level=logging.INFO)
    applied = run_migrations(get_service_settings().admin_database_url)
    console.print(f"applied: {applied or 'nothing pending'}")


@cli.command("app-login")
def app_login() -> None:
    """Let rag_app log in, with the password in $RAG_APP_PASSWORD."""
    password = os.environ.get("RAG_APP_PASSWORD")
    if not password:
        raise typer.BadParameter("set RAG_APP_PASSWORD")
    with _admin() as conn:
        conn.execute(sql.SQL("ALTER ROLE rag_app LOGIN PASSWORD {}").format(sql.Literal(password)))
    console.print("rag_app can log in")


@cli.command("create-tenant")
def create_tenant(name: str, rate_limit: int = typer.Option(60, help="requests per minute")) -> None:
    with _admin() as conn:
        row = conn.execute(
            "INSERT INTO tenants (name, rate_limit_per_min) VALUES (%s, %s) RETURNING id",
            (name, rate_limit),
        ).fetchone()
    console.print(f"tenant {name}: {row[0]}")


@cli.command("issue-key")
def issue_key(tenant: str) -> None:
    """Issue an API key for a tenant (by name). Shown once."""
    key = generate_key()
    with _admin() as conn:
        row = conn.execute("SELECT id FROM tenants WHERE name = %s", (tenant,)).fetchone()
        if row is None:
            raise typer.BadParameter(f"no tenant named {tenant}")
        conn.execute(
            "INSERT INTO api_keys (tenant_id, key_prefix, key_hash) VALUES (%s, %s, %s)",
            (row[0], key.prefix, key.digest),
        )
    console.print(key.plaintext)


@cli.command("revoke-key")
def revoke_key(prefix: str) -> None:
    with _admin() as conn:
        cur = conn.execute(
            "UPDATE api_keys SET revoked_at = now() WHERE key_prefix = %s AND revoked_at IS NULL",
            (prefix,),
        )
    console.print(f"revoked {cur.rowcount} key(s)")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
