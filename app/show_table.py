# show_tables.py
from tabulate import tabulate
import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path

DB_URL = "sqlite:///./wms.db"

def query_df(sql: str, params: dict | None = None) -> pd.DataFrame:
    eng = create_engine(DB_URL, connect_args={"check_same_thread": False})
    with eng.connect() as conn:
        df = pd.read_sql(text(sql), conn, params=params or {})
    return df

def show_products():
    sql = """
    SELECT
        product_code,
        name,
        uom,
        COALESCE(shelf_life_days, '') AS shelf_life_days,
        datetime(created_at) AS created_at
    FROM products
    ORDER BY product_code;
    """
    df = query_df(sql)
    print("\nProducts")
    print(tabulate(df, headers="keys", tablefmt="github", showindex=False))

def show_active_batches():
    sql = """
    SELECT
        b.batch_id,
        b.product_code,
        CAST(b.quantity AS FLOAT) AS quantity,
        datetime(b.goods_receipt_date) AS goods_receipt_date,
        CASE WHEN b.is_active THEN 'Y' ELSE 'N' END AS is_active
    FROM inventory_batches b
    WHERE b.is_active = 1
    ORDER BY b.product_code, b.goods_receipt_date, b.batch_id;
    """
    df = query_df(sql)
    print("\nActive Batches")
    print(tabulate(df, headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

def show_recent_transactions(limit: int = 50):
    sql = f"""
    SELECT
        t.trx_id,
        t.batch_id,
        b.product_code,
        t.trx_type,
        CAST(t.quantity AS FLOAT) AS quantity,
        datetime(t.timestamp) AS timestamp,
        COALESCE(t.reference, '') AS reference
    FROM inventory_transactions t
    JOIN inventory_batches b ON b.batch_id = t.batch_id
    ORDER BY t.timestamp DESC
    LIMIT {limit};
    """
    df = query_df(sql)
    print(f"\nRecent Transactions (Top {limit})")
    print(tabulate(df, headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

def show_stock_by_product():
    sql = """
    SELECT
        b.product_code,
        SUM(CAST(b.quantity AS FLOAT)) AS total_quantity,
        SUM(CASE WHEN b.is_active = 1 THEN CAST(b.quantity AS FLOAT) ELSE 0 END) AS active_quantity,
        COUNT(*) AS batch_count,
        SUM(CASE WHEN b.is_active = 1 THEN 1 ELSE 0 END) AS active_batches
    FROM inventory_batches b
    GROUP BY b.product_code
    ORDER BY b.product_code;
    """
    df = query_df(sql)
    print("\nStock by Product")
    print(tabulate(df, headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

def main():
    db_file = Path("wms.db")
    if not db_file.exists():
        print("Database wms.db not found. Run seed.py first.")
        return

    show_products()
    show_stock_by_product()
    show_active_batches()
    show_recent_transactions(limit=50)

if __name__ == "__main__":
    main()
