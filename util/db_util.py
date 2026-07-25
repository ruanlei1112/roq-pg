import json
import os
import re
import threading
import time
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2 import sql as pg_sql


_last_explain_result = {
    "plan_cost": None,
    "plan_document": None,
    "schema_name": None,
}
_athena_generation_lock = threading.Lock()

_DEFAULT_ATHENA_CONFIG = {
    "enabled": True,
    "connection_string": None,
    "join_order_file": "/tmp/Athena_join_order_plans.txt",
    "max_candidate_plans": 64,
    "deduplicate_plans": True,
    "load_pg_hint_plan": True,
}


def load_athena_config(config_path=None):
    """Load Athena_PG settings, with safe defaults for local deployments."""
    if config_path is None:
        config_path = os.environ.get("ATHENA_PG_CONFIG")
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "config" / "athena_pg.json"

    config = dict(_DEFAULT_ATHENA_CONFIG)
    config_path = Path(config_path)
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as config_file:
            user_config = json.load(config_file)
        if not isinstance(user_config, dict):
            raise ValueError("Athena_PG config must be a JSON object.")
        config.update(user_config)
    return config


def _normalize_join_order(join_order):
    join_order = " ".join(join_order.strip().split())
    if not join_order:
        return None
    # Athena writes only aliases, parentheses and whitespace. Reject anything
    # else before embedding it in a pg_hint_plan comment.
    if not re.fullmatch(r"[()\sA-Za-z0-9_$]+", join_order):
        raise ValueError("Unsafe Athena join order: {!r}".format(join_order))
    if not re.search(r"[A-Za-z_][A-Za-z0-9_$]*", join_order):
        raise ValueError("Athena join order has no table alias: {!r}".format(join_order))
    if join_order.count("(") != join_order.count(")"):
        raise ValueError("Unbalanced Athena join order: {!r}".format(join_order))
    return join_order


def _hinted_sql(statement, join_order):
    return "/*+ Leading({}) */\n{}".format(join_order, statement)


def _parse_join_order(join_order):
    tokens = re.findall(r"\(|\)|[A-Za-z_][A-Za-z0-9_$]*", join_order)
    position = 0
    strictly_binary = True

    def parse_item():
        nonlocal position, strictly_binary
        if position >= len(tokens):
            raise ValueError("Incomplete Athena join order.")
        token = tokens[position]
        position += 1
        if token != "(":
            if token == ")":
                raise ValueError("Unexpected ')' in Athena join order.")
            return token.casefold()

        items = []
        while position < len(tokens) and tokens[position] != ")":
            items.append(parse_item())
        if position >= len(tokens):
            raise ValueError("Unbalanced Athena join order.")
        position += 1
        if len(items) < 2:
            raise ValueError("Athena join groups must contain at least two items.")
        if len(items) != 2:
            strictly_binary = False
        result = items[0]
        for item in items[1:]:
            result = (result, item)
        return result

    structure = parse_item()
    if position != len(tokens):
        raise ValueError("Unexpected trailing Athena join-order tokens.")
    return structure, strictly_binary


def _plan_join_structure(node):
    child_structures = []
    for child in node.get("Plans", []):
        if child.get("Parent Relationship") in ("InitPlan", "SubPlan"):
            continue
        structure = _plan_join_structure(child)
        if structure is not None:
            child_structures.append(structure)

    node_type = node.get("Node Type")
    if node_type in ("Nested Loop", "Hash Join", "Merge Join"):
        if len(child_structures) != 2:
            return None
        return child_structures[0], child_structures[1]
    if len(child_structures) == 1:
        return child_structures[0]
    if child_structures:
        return tuple(child_structures)

    relation_name = node.get("Alias") or node.get("Relation Name")
    return relation_name.casefold() if relation_name else None


def _flatten_join_structure(structure):
    if isinstance(structure, tuple):
        aliases = []
        for item in structure:
            aliases.extend(_flatten_join_structure(item))
        return aliases
    return [structure] if structure is not None else []


def _validate_hinted_plan(join_order, plan_document):
    expected, strictly_binary = _parse_join_order(join_order)
    actual = _plan_join_structure(plan_document[0]["Plan"])
    if _flatten_join_structure(expected) != _flatten_join_structure(actual):
        raise RuntimeError(
            "pg_hint_plan did not produce the Athena join order {!r}.".format(
                join_order
            )
        )
    if strictly_binary and expected != actual:
        raise RuntimeError(
            "pg_hint_plan changed the Athena join tree {!r}.".format(join_order)
        )


def _query_dataframe(connection, statement, params=None):
    with connection.cursor() as cursor:
        cursor.execute(statement, params)
        rows = cursor.fetchall()
        columns = [column.name for column in cursor.description]
    return pd.DataFrame(rows, columns=columns)


def _qualified_name(schema_name, table_name):
    return pg_sql.SQL("{}.{}").format(
        pg_sql.Identifier(schema_name),
        pg_sql.Identifier(table_name),
    )


def connect_to_db(conn_str, verbose=False):
    try:
        connection = psycopg2.connect(conn_str)
        if verbose:
            print("Connected to the database!")
        # Both values are the same psycopg2 connection, returned only for
        # compatibility with the old DB2 interface. They are not independent
        # connections, so callers must close the connection only once.
        return connection, connection
    except psycopg2.Error as exc:
        if verbose:
            print("Connection to the database could not be established: {}".format(exc))
        return None, None


def close_connection_to_db(pg_conn, verbose=False):
    if pg_conn is None:
        rc = False
    else:
        try:
            pg_conn.close()
            rc = pg_conn.closed != 0
        except psycopg2.Error:
            rc = False

    if verbose:
        if rc:
            print("Connection is closed.")
        else:
            print("Closing the connection failed or connection did not exist.")
    return rc


def create_explain_tables(schema_name, cmd_verbose=False):
    # PostgreSQL EXPLAIN returns its result directly and requires no explain tables.
    if cmd_verbose:
        print("PostgreSQL does not require explain tables.")
    return None


def load_db_schema(schema_name, conn_str):
    """Return base tables and their fully qualified columns for a schema."""
    table_cards = load_tab_card(schema_name, conn_str)
    ordered_tables = sorted(
        table_cards,
        key=lambda table: table_cards[table],
        reverse=True,
    )
    pg_conn, pg_dbi_conn = connect_to_db(conn_str, verbose=True)
    if pg_conn is None:
        return {}

    table_dict = {}
    statement = """
        SELECT table_schema || '.' || table_name || '.' || column_name
               AS column_name
        FROM information_schema.columns
        WHERE table_schema = %s AND table_name = %s
        ORDER BY ordinal_position
    """
    try:
        for qualified_table in ordered_tables:
            table_schema, table_name = qualified_table.split(".", 1)
            columns = _query_dataframe(
                pg_dbi_conn,
                statement,
                (table_schema, table_name),
            ).values.flatten().tolist()
            table_dict[qualified_table] = columns
        return table_dict
    finally:
        close_connection_to_db(pg_conn, verbose=True)


def load_tab_card(schema_name, conn_str, exact=False):
    tab_card_dict = {}
    pg_conn, pg_dbi_conn = connect_to_db(conn_str, verbose=False)
    if pg_conn is None:
        return tab_card_dict

    try:
        # Estimated row counts depend on sufficiently recent ANALYZE statistics.
        tables = _query_dataframe(
            pg_dbi_conn,
            """
            SELECT
                n.nspname AS table_schema,
                c.relname AS table_name,
                c.reltuples::bigint AS estimated_rows
            FROM pg_catalog.pg_class c
            JOIN pg_catalog.pg_namespace n
                ON n.oid = c.relnamespace
            WHERE n.nspname = %s
              AND c.relkind IN ('r', 'p')
            ORDER BY c.relname
            """,
            (schema_name,),
        )
        for table_schema, table_name, estimated_rows in tables.itertuples(
            index=False, name=None
        ):
            if exact:
                with pg_dbi_conn.cursor() as cursor:
                    cursor.execute(
                        pg_sql.SQL("SELECT count(*) FROM {}").format(
                            _qualified_name(table_schema, table_name)
                        )
                    )
                    tab_card = cursor.fetchone()[0]
            else:
                tab_card = max(int(estimated_rows), 0)
            tab_card_dict["{}.{}".format(table_schema, table_name)] = tab_card
    finally:
        close_connection_to_db(pg_conn, verbose=False)

    print("Base table cards collected!")
    return tab_card_dict


def load_col_types(schema_name, conn_str):
    pg_conn, pg_dbi_conn = connect_to_db(conn_str, verbose=True)
    if pg_conn is None:
        return pd.DataFrame(columns=["tbcreator", "tbname", "name", "coltype"])

    try:
        return _query_dataframe(
            pg_dbi_conn,
            """
            SELECT
                ns.nspname AS tbcreator,
                cls.relname AS tbname,
                attr.attname AS name,
                pg_catalog.format_type(
                    attr.atttypid,
                    attr.atttypmod
                ) AS coltype
            FROM pg_catalog.pg_attribute attr
            JOIN pg_catalog.pg_class cls
                ON cls.oid = attr.attrelid
            JOIN pg_catalog.pg_namespace ns
                ON ns.oid = cls.relnamespace
            WHERE ns.nspname = %s
              AND cls.relkind IN ('r', 'p')
              AND attr.attnum > 0
              AND NOT attr.attisdropped
            ORDER BY cls.relname, attr.attnum
            """,
            (schema_name,),
        )
    finally:
        close_connection_to_db(pg_conn, verbose=True)


def load_pkfk(schema_name, conn_str):
    pg_conn, pg_dbi_conn = connect_to_db(conn_str, verbose=True)
    if pg_conn is None:
        return pd.DataFrame()

    statement = """
        SELECT src_ns.nspname AS creator,
               src.relname AS tbname,
               src_ns.nspname || '.' || src.relname || '.' || src_att.attname
                   AS fk_column,
               ref_ns.nspname AS reftbcreator,
               ref.relname AS reftbname,
               ref_ns.nspname || '.' || ref.relname || '.' || ref_att.attname
                   AS pk_column
        FROM pg_catalog.pg_constraint con
        JOIN pg_catalog.pg_class src ON src.oid = con.conrelid
        JOIN pg_catalog.pg_namespace src_ns ON src_ns.oid = src.relnamespace
        JOIN pg_catalog.pg_class ref ON ref.oid = con.confrelid
        JOIN pg_catalog.pg_namespace ref_ns ON ref_ns.oid = ref.relnamespace
        JOIN LATERAL unnest(con.conkey, con.confkey)
            WITH ORDINALITY AS keys(src_num, ref_num, ord) ON TRUE
        JOIN pg_catalog.pg_attribute src_att
            ON src_att.attrelid = src.oid AND src_att.attnum = keys.src_num
        JOIN pg_catalog.pg_attribute ref_att
            ON ref_att.attrelid = ref.oid AND ref_att.attnum = keys.ref_num
        WHERE con.contype = 'f' AND src_ns.nspname = %s
        ORDER BY src.relname, con.conname, keys.ord
    """
    try:
        return _query_dataframe(pg_dbi_conn, statement, (schema_name,))
    finally:
        close_connection_to_db(pg_conn, verbose=True)


def pg_execute(sql, pg_conn, guieline=None, def_timeout_threshold=100):
    # Keep the misspelled public parameter for compatibility with existing callers.
    guideline = guieline
    if guideline:
        raise NotImplementedError(
            "PostgreSQL 16.1 has no native equivalent for DB2 optimization guidelines."
        )
    if pg_conn is None or pg_conn.closed:
        return 0.0, "PostgreSQL connection is not available."

    statement = sql.replace("\n", " ").strip().rstrip(";")
    print(statement)

    error_msg = ""
    timeout_value = "{}ms".format(int(def_timeout_threshold * 1000))
    tic = time.perf_counter()
    try:
        with pg_conn.cursor() as cursor:
            cursor.execute(
                "SELECT set_config('statement_timeout', %s, true)",
                (timeout_value,),
            )
            cursor.execute(statement)
        pg_conn.commit()
    except psycopg2.Error as exc:
        pg_conn.rollback()
        error_msg = str(exc)
        print("\n{}\n".format(error_msg))
    except Exception:
        pg_conn.rollback()
        raise
    latency = time.perf_counter() - tic
    return latency, error_msg


def pg_explain(
    schema_name,
    sql,
    query_id,
    hintset=None,
    hintset_id=None,
    opt_plan_path="./optimizer_plans",
    gen_exp_output=False,
    gen_guideline=False,
    return_cost=False,
    conn_str=None,
    cmd_verbose=False,
):
    _last_explain_result["plan_cost"] = None
    _last_explain_result["plan_document"] = None
    _last_explain_result["schema_name"] = None

    if hintset:
        raise NotImplementedError(
            "PostgreSQL 16.1 has no native equivalent for DB2 hintsets; "
            "candidate-plan generation requires an explicit PostgreSQL hint strategy."
        )
    if gen_guideline:
        raise NotImplementedError(
            "PostgreSQL 16.1 cannot generate DB2 optimization guidelines."
        )

    if conn_str is None:
        with open("conn_str", "r") as conn_str_f:
            conn_str = conn_str_f.read().strip()
    os.makedirs(opt_plan_path, exist_ok=True)

    connection, _ = connect_to_db(conn_str)
    if connection is None:
        return None, None, None

    # The query text must come from a trusted workload. pg_sql.SQL() does not
    # escape an entire SQL statement; never pass unvalidated user input here.
    explain_statement = pg_sql.SQL("EXPLAIN (FORMAT JSON) {}").format(
        pg_sql.SQL(sql.rstrip().rstrip(";"))
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                pg_sql.SQL("SET LOCAL search_path TO {}, public").format(
                    pg_sql.Identifier(schema_name)
                )
            )
            cursor.execute(explain_statement)
            explain_value = cursor.fetchone()[0]
        plan_document = (
            explain_value
            if isinstance(explain_value, list)
            else json.loads(explain_value)
        )
        plan_cost = plan_document[0]["Plan"]["Total Cost"]
        connection.rollback()
        _last_explain_result["plan_document"] = plan_document
        _last_explain_result["plan_cost"] = plan_cost
        _last_explain_result["schema_name"] = schema_name
    except psycopg2.Error as exc:
        connection.rollback()
        if cmd_verbose:
            print(
                "EXPLAIN failed for query {}: {}".format(
                    query_id,
                    exc,
                )
            )
        return None, None, None
    finally:
        close_connection_to_db(connection)

    exp_name = None
    if gen_exp_output:
        if hintset_id is None:
            filename = "query#{}.ex".format(query_id)
        else:
            filename = "query#{}-{}.ex".format(query_id, hintset_id)
        exp_name = os.path.join(opt_plan_path, filename)
        with open(exp_name, "w") as output_file:
            json.dump(plan_document, output_file, indent=2)

    if cmd_verbose:
        print("EXPLAIN (FORMAT JSON) {}".format(sql))
    # None retains the original tuple shape when guideline generation was not requested.
    guideline = None
    return exp_name, guideline, plan_cost if return_cost else None


def generate_athena_candidate_plans(
    schema_name,
    sql,
    query_id,
    conn_str=None,
    config_path=None,
    opt_plan_path="./optimizer_plans",
):
    # Athena uses one server-side output file, so serialize generation within
    # this process to prevent concurrent queries from consuming each other's data.
    with _athena_generation_lock:
        return _generate_athena_candidate_plans(
            schema_name,
            sql,
            query_id,
            conn_str=conn_str,
            config_path=config_path,
            opt_plan_path=opt_plan_path,
        )


def _generate_athena_candidate_plans(
    schema_name,
    sql,
    query_id,
    conn_str=None,
    config_path=None,
    opt_plan_path="./optimizer_plans",
):
    """Enumerate Athena join orders and materialize their PostgreSQL plans.

    Athena_PG writes join orders to ``join_order_file``.  Each order is fed
    back through pg_hint_plan as a Leading hint so that Roq receives actual,
    executable candidate plans rather than join-order strings only.
    """
    config = load_athena_config(config_path)
    if not config["enabled"]:
        return []
    if conn_str is None:
        configured_conn_str = config.get("connection_string")
        if configured_conn_str and "CHANGE_ME" not in configured_conn_str:
            conn_str = configured_conn_str
    if conn_str is None:
        with open("conn_str", "r", encoding="utf-8") as conn_str_file:
            conn_str = conn_str_file.read().strip()

    join_order_file = Path(config["join_order_file"])
    max_candidates = int(config["max_candidate_plans"])
    if max_candidates < 1:
        raise ValueError("max_candidate_plans must be at least 1.")

    statement = sql.replace("\n", " ").strip().rstrip(";")
    output_dir = Path(opt_plan_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    connection, _ = connect_to_db(conn_str)
    if connection is None:
        raise RuntimeError("Could not connect to Athena_PG.")

    try:
        _last_explain_result["plan_cost"] = None
        _last_explain_result["plan_document"] = None
        _last_explain_result["schema_name"] = None
        if join_order_file.is_file():
            try:
                join_order_file.unlink()
            except OSError as exc:
                raise RuntimeError(
                    "Could not remove the stale Athena join-order file {!s}: {}".format(
                        join_order_file, exc
                    )
                ) from exc

        with connection.cursor() as cursor:
            cursor.execute(
                pg_sql.SQL("SET LOCAL search_path TO {}, public").format(
                    pg_sql.Identifier(schema_name)
                )
            )
            if config.get("load_pg_hint_plan", True):
                cursor.execute("LOAD 'pg_hint_plan'")
                cursor.execute("SET LOCAL pg_hint_plan.message_level = 'error'")
            cursor.execute("SET LOCAL enable_join_order_plans = on")
            cursor.execute(
                pg_sql.SQL("EXPLAIN (FORMAT JSON) {}").format(
                    pg_sql.SQL(statement)
                )
            )
            cursor.fetchone()
        connection.rollback()

        if not join_order_file.is_file():
            raise FileNotFoundError(
                "Athena join-order file was not found at {!s}. The file is "
                "created on the PostgreSQL server, so Roq must run on that "
                "host or the configured path must be shared.".format(join_order_file)
            )

        join_orders = []
        seen_orders = set()
        with join_order_file.open("r", encoding="utf-8") as order_file:
            for raw_order in order_file:
                order = _normalize_join_order(raw_order)
                if order and order not in seen_orders:
                    seen_orders.add(order)
                    join_orders.append(order)
                if len(join_orders) >= max_candidates:
                    break

        candidates = []
        seen_plans = set()
        for candidate_id, join_order in enumerate(join_orders):
            hinted_statement = _hinted_sql(statement, join_order)
            with connection.cursor() as cursor:
                cursor.execute(
                    pg_sql.SQL("SET LOCAL search_path TO {}, public").format(
                        pg_sql.Identifier(schema_name)
                    )
                )
                cursor.execute("SET LOCAL pg_hint_plan.message_level = 'error'")
                cursor.execute("SET LOCAL enable_join_order_plans = off")
                cursor.execute(
                    pg_sql.SQL("EXPLAIN (FORMAT JSON) {}").format(
                        pg_sql.SQL(hinted_statement)
                    )
                )
                explain_value = cursor.fetchone()[0]
            connection.rollback()
            plan_document = (
                explain_value
                if isinstance(explain_value, list)
                else json.loads(explain_value)
            )
            _validate_hinted_plan(join_order, plan_document)
            plan_signature = json.dumps(
                plan_document[0]["Plan"], sort_keys=True, separators=(",", ":")
            )
            if config.get("deduplicate_plans", True) and plan_signature in seen_plans:
                continue
            seen_plans.add(plan_signature)

            plan_path = output_dir / "query#{}-athena-{}.json".format(
                query_id, candidate_id
            )
            with plan_path.open("w", encoding="utf-8") as plan_file:
                json.dump(plan_document, plan_file, indent=2)
            _last_explain_result["plan_document"] = plan_document
            _last_explain_result["plan_cost"] = plan_document[0]["Plan"]["Total Cost"]
            _last_explain_result["schema_name"] = schema_name
            candidates.append(
                {
                    "candidate_id": candidate_id,
                    "join_order": join_order,
                    "hint": "Leading({})".format(join_order),
                    "sql": hinted_statement,
                    "plan_path": str(plan_path),
                    "plan_cost": plan_document[0]["Plan"]["Total Cost"],
                    "plan_document": plan_document,
                }
            )
        return candidates
    finally:
        close_connection_to_db(connection)


# Temporary compatibility names for Roq modules that still use the old DB2 API.
# Candidate generation should call generate_athena_candidate_plans directly.
db2_explain = pg_explain
db2_execute = pg_execute


def get_last_plan_cost(conn_str):
    # conn_str is retained for compatibility; the cached EXPLAIN result is local.
    return _last_explain_result["plan_cost"]


def get_card_sel(conn_str):
    plan_document = _last_explain_result["plan_document"]
    if plan_document is None:
        return []

    schema_name = _last_explain_result["schema_name"]
    table_cards = (
        load_tab_card(schema_name, conn_str)
        if schema_name is not None and conn_str
        else {}
    )
    nodes = []

    def collect_nodes(node):
        actual_rows = node.get("Actual Rows")
        actual_loops = node.get("Actual Loops")
        if actual_rows is None:
            actual_cardinality = None
        else:
            actual_cardinality = actual_rows * (
                actual_loops if actual_loops is not None else 1
            )

        rows_removed = node.get("Rows Removed by Filter")
        node_type = node.get("Node Type")
        selectivity = None
        if (
            node_type
            and "Scan" in node_type
            and rows_removed is not None
            and actual_cardinality is not None
        ):
            loops = actual_loops if actual_loops is not None else 1
            actual_input_rows = actual_cardinality + rows_removed * loops
            if actual_input_rows:
                selectivity = actual_cardinality / actual_input_rows
        elif node_type and "Scan" in node_type and node.get("Relation Name"):
            table_key = "{}.{}".format(schema_name, node["Relation Name"])
            estimated_input_rows = table_cards.get(table_key)
            plan_rows = node.get("Plan Rows")
            if estimated_input_rows and plan_rows is not None:
                selectivity = min(plan_rows / estimated_input_rows, 1.0)

        nodes.append(
            {
                "node_type": node_type,
                "relation_name": node.get("Relation Name"),
                "alias": node.get("Alias"),
                "plan_rows": node.get("Plan Rows"),
                "actual_rows": actual_rows,
                "actual_loops": actual_loops,
                "actual_cardinality": actual_cardinality,
                "rows_removed_by_filter": rows_removed,
                "selectivity": selectivity,
            }
        )
        for child in node.get("Plans", []):
            collect_nodes(child)

    collect_nodes(plan_document[0]["Plan"])
    return nodes
