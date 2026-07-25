"""Compatibility entry point for PostgreSQL, which needs no Explain Tables."""

from util.db_util import create_explain_tables


if __name__ == "__main__":
    create_explain_tables(schema_name="imdb", cmd_verbose=True)
