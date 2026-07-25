import os
import pandas as pd
import shutil
from psycopg2 import sql as pg_sql
from util.db_util import load_db_schema,connect_to_db,close_connection_to_db

def sampleData(schema_name, SAMPLE_SIZE):
    samples_dir = './sample_data_{}_{}/'.format(schema_name.lower(),str(SAMPLE_SIZE))

    with open("conn_str", "r") as conn_str_f:
        conn_str = conn_str_f.read().strip()
        
    table_dict=load_db_schema(schema_name,conn_str)

    print("table_dict",table_dict)

    tables = list(table_dict.keys())

    if not os.path.exists(samples_dir):
        os.mkdir(samples_dir)
        print("\n" + samples_dir + " Created...\n")
    else:
        shutil.rmtree(samples_dir)
        os.mkdir(samples_dir)
        print("\n" + samples_dir + " Deleted and created again......\n")

    pg_conn, pg_dbi_conn = connect_to_db(conn_str, verbose=True)
    if pg_conn is None:
        raise RuntimeError("PostgreSQL connection could not be established.")

    try:
        for table in tables:
            table_schema, table_name = table.split(".", 1)
            statement = pg_sql.SQL(
                "SELECT * FROM {}.{} ORDER BY random() LIMIT %s"
            ).format(
                pg_sql.Identifier(table_schema),
                pg_sql.Identifier(table_name),
            )
            with pg_dbi_conn.cursor() as cursor:
                cursor.execute(statement, (int(SAMPLE_SIZE),))
                rows = cursor.fetchall()
                columns = [column.name for column in cursor.description]
            sample_df = pd.DataFrame(rows, columns=columns)
            print(sample_df.head())

            tab_path = os.path.join(samples_dir,'{}_sample.csv'.format(table))
            sample_df.to_csv(tab_path, index = None, header=True)
    finally:
        close_connection_to_db(pg_conn)

if __name__ == '__main__':
    sampleData(
        schema_name = "imdb", # schema name
        SAMPLE_SIZE = 2000 # max number of rows to be sampled from each table
        )
