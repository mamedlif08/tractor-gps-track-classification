import os
import pandas as pd
from dotenv import load_dotenv
from trino.dbapi import connect
from trino.auth import BasicAuthentication

load_dotenv()

FLEET_TABLE = os.getenv("FLEET_TABLE", "fleet_locations")
GEOZONE_TABLE = os.getenv("GEOZONE_TABLE", "geozones")


def get_conn():
    user = os.getenv("TRINO_USER")
    password = os.getenv("TRINO_PASSWORD")
    return connect(
        host=os.getenv("TRINO_HOST"),
        port=int(os.getenv("TRINO_PORT", 443)),
        user=user,
        auth=BasicAuthentication(user, password) if password else None,
        http_scheme="https",
    )


def query(sql: str) -> pd.DataFrame:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        cols = [c[0] for c in cur.description]
        return pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()