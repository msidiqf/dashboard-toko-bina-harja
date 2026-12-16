import io
import json
import os
import re
import requests
import pandas as pd
import numpy as np
import streamlit as st

try:
    from sqlalchemy import create_engine, text
except ImportError:
    create_engine = None
    text = None

SKU_TO_ID = {f"P{i:04d}": i for i in range(1, 21)}

DEFAULT_CATALOG = [
    ("P0001", "Philip LED 3W", "Philip", "Lampu"),
    ("P0002", "Philip LED 5W", "Philip", "Lampu"),
    ("P0003", "Philip LED 9W", "Philip", "Lampu"),
    ("P0004", "Philip LED 12W", "Philip", "Lampu"),
    ("P0005", "Hannochs LED 10W", "Hannochs", "Lampu"),
    ("P0006", "Kabel NYA 1.5mm Eterna (Roll)", "Eterna", "Kabel"),
    ("P0007", "Kabel NYA 2.5mm Eterna (Roll)", "Eterna", "Kabel"),
    ("P0008", "Kabel NYM 2x1.5mm Eterna (Roll)", "Eterna", "Kabel"),
    ("P0009", "Kabel NYM 3x2.5mm Supreme (Roll)", "Supreme", "Kabel"),
    ("P0010", "Saklar Tunggal Broco", "Broco", "Saklar & Stop Kontak"),
    ("P0011", "Saklar Ganda Broco", "Broco", "Saklar & Stop Kontak"),
    ("P0012", "Stop Kontak Tanam Broco", "Broco", "Saklar & Stop Kontak"),
    ("P0013", "Stop Kontak 4 Lubang Uticon", "Uticon", "Saklar & Stop Kontak"),
    ("P0014", "MCB 1 Phase 4A Schneider", "Schneider", "Panel & Proteksi"),
    ("P0015", "MCB 1 Phase 6A Schneider", "Schneider", "Panel & Proteksi"),
    ("P0016", "MCB 1 Phase 10A Schneider", "Schneider", "Panel & Proteksi"),
    ("P0017", "Isolasi Listrik Nitto", "Nitto", "Aksesoris Listrik"),
    ("P0018", "Fitting Lampu Gantung Broco", "Broco", "Aksesoris Listrik"),
    ("P0019", "Steker Arde Broco", "Broco", "Aksesoris Listrik"),
    ("P0020", "Pipa Conduit 20mm Clipsal", "Clipsal", "Aksesoris Listrik"),
]

REQUIRED_HIST_BASE = {"sku", "transaction_date", "units_sold", "stock"}
REQUIRED_PRED_COLS = {"sku", "predicted_units_7d", "predicted_units_14d"}


def extract_gdrive_file_id(url_or_id: str) -> str:
    """Ambil FILE_ID dari tautan berbagi Google Drive atau terima ID langsung."""
    text = url_or_id.strip()
    match = re.search(r"/d/([a-zA-Z0-9_-]+)", text)
    if match:
        return match.group(1)
    match_id = re.search(r"id=([a-zA-Z0-9_-]+)", text)
    if match_id:
        return match_id.group(1)
    return text


def download_from_gdrive(url_or_id: str, file_format: str = "parquet"):
    """Unduh konten file dari Google Drive ke memori (bytes) sesuai panduan DS."""
    file_id = extract_gdrive_file_id(url_or_id)
    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    resp = requests.get(download_url, timeout=30)
    resp.raise_for_status()
    buf = io.BytesIO(resp.content)

    if file_format == "parquet":
        if resp.content[:4] != b"PAR1":
            raise ValueError("Konten yang diunduh bukan file Parquet valid (pastikan izin berbagi Drive publik).")
        return pd.read_parquet(buf)
    elif file_format == "csv":
        return pd.read_csv(buf)
    elif file_format == "json":
        raw = json.loads(resp.content.decode("utf-8"))
        return raw["data"] if isinstance(raw, dict) and "data" in raw else raw
    raise ValueError(f"Format tidak didukung: {file_format}")


def load_local_or_uploaded(source):
    """Membaca file .parquet, .csv, atau .json dari path lokal maupun file_uploader."""
    if source is None:
        return None
    name = source.name if hasattr(source, "name") else str(source)
    lower = name.lower()

    if hasattr(source, "seek"):
        source.seek(0)

    if lower.endswith(".parquet"):
        return pd.read_parquet(source)
    elif lower.endswith(".csv"):
        return pd.read_csv(source)
    elif lower.endswith(".json"):
        if hasattr(source, "read"):
            raw = json.load(source)
        else:
            with open(source, "r", encoding="utf-8") as f:
                raw = json.load(f)
        if isinstance(raw, dict) and "data" in raw:
            return raw["data"]
        return raw
    raise ValueError("Format file harus .parquet, .csv, atau .json.")


def build_fallback_hist_from_pred(df_pred: pd.DataFrame) -> pd.DataFrame:
    """Bangun dataset historis sementara bila bina_harja_cleaned.csv belum ditaruh di folder data/."""
    rng = np.random.default_rng(42)
    end_date = (
        pd.to_datetime(df_pred["transaction_date"]).max()
        if "transaction_date" in df_pred.columns and not df_pred.empty
        else pd.Timestamp("2023-12-31")
    )
    dates = pd.date_range(end=end_date, periods=90, freq="D")

    latest_pred = (
        df_pred.sort_values("transaction_date").groupby("sku", as_index=False).last()
        if "transaction_date" in df_pred.columns
        else df_pred.drop_duplicates("sku")
    )
    pred_map = latest_pred.set_index("sku").to_dict(orient="index")

    rows = []
    for sku, name, brand, category in DEFAULT_CATALOG:
        info = pred_map.get(sku, {})
        base_daily = max(5.0, float(info.get("predicted_units_7d", 700)) / 7.0)
        latest_stock = int(info.get("stock", 250))

        for i, d in enumerate(dates):
            is_promo = int(d.dayofweek in [5, 6] and rng.random() < 0.35)
            mult = 1.25 if (i >= 76 and sku in ["P0001", "P0011", "P0014"]) else 1.0
            stk = latest_stock if i == len(dates) - 1 else int(rng.integers(50, 500))
            if i >= 60 and sku in ["P0011", "P0009", "P0017"] and rng.random() < 0.12:
                stk = 0
            sold = int(max(0, min(stk, round(rng.normal(base_daily * mult, base_daily * 0.25)))))
            disc = 10 if is_promo else 0
            cost_p = 20000
            sell_p = 30000
            rev = sold * sell_p
            rev_net = int(round(rev * (1 - disc / 100.0)))
            tot_cost = sold * cost_p
            rows.append({
                "transaction_date": d,
                "sku": sku,
                "name": name,
                "brand": brand,
                "category": category,
                "cost_price": cost_p,
                "selling_price": sell_p,
                "stock": stk,
                "units_sold": sold,
                "discount_pct": disc,
                "is_promo_or_holiday": is_promo,
                "is_stockout": int(stk == 0),
                "total_revenue": rev,
                "total_revenue_net": rev_net,
                "total_cost": tot_cost,
                "gross_profit": rev - tot_cost,
            })
    return pd.DataFrame(rows)


def validate_and_clean_hist(
    df: pd.DataFrame,
    sku_id_map: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Input guardrails untuk data historis (bina_harja_cleaned.csv / wrangled_full.parquet / Neon)."""
    warnings = []
    df = df.copy()

    missing = REQUIRED_HIST_BASE - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib data historis tidak ditemukan: {sorted(missing)}")

    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    bad_dates = int(df["transaction_date"].isna().sum())
    if bad_dates > 0:
        warnings.append(f"{bad_dates} baris dengan format `transaction_date` tidak valid dihapus.")
        df = df.dropna(subset=["transaction_date"])

    df["sku"] = df["sku"].astype(str).str.strip().str.upper()

    # Pemetaan product_id dinamis: prioritaskan ID dari database Neon (`sku_id_map`),
    # lalu fallback ke SKU_TO_ID bawaan, dan beri ID berurutan otomatis untuk SKU baru lainnya.
    resolved_map = dict(SKU_TO_ID)
    if sku_id_map:
        for k, v in sku_id_map.items():
            if pd.notna(v):
                resolved_map[str(k).strip().upper()] = int(v)

    unknown_skus = sorted(s for s in df["sku"].unique() if s not in resolved_map)
    next_id = max(resolved_map.values(), default=0) + 1
    for s in unknown_skus:
        resolved_map[s] = next_id
        next_id += 1

    df["product_id"] = df["sku"].map(resolved_map).astype(int)

    dup_count = int(df.duplicated(subset=["sku", "transaction_date"]).sum())
    if dup_count > 0:
        warnings.append(f"Ditemukan {dup_count} duplikasi kunci `(sku, transaction_date)` dan telah dideduplikasi.")
        df = df.drop_duplicates(subset=["sku", "transaction_date"], keep="last")

    for col in ["units_sold", "stock"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0).round().astype(int)

    if "is_stockout" not in df.columns:
        df["is_stockout"] = (df["stock"] <= 0).astype(int)
    else:
        df["is_stockout"] = pd.to_numeric(df["is_stockout"], errors="coerce").fillna(0).clip(0, 1).astype(int)

    if "is_promo_or_holiday" not in df.columns:
        df["is_promo_or_holiday"] = 0
    else:
        df["is_promo_or_holiday"] = pd.to_numeric(df["is_promo_or_holiday"], errors="coerce").fillna(0).clip(0, 1).astype(int)

    for opt_num in ["discount_pct", "cost_price", "selling_price", "total_revenue", "total_revenue_net", "total_cost", "gross_profit"]:
        if opt_num in df.columns:
            df[opt_num] = pd.to_numeric(df[opt_num], errors="coerce").fillna(0).clip(lower=0)

    if "total_revenue" not in df.columns:
        df["total_revenue"] = df["units_sold"] * df["selling_price"] if "selling_price" in df.columns else 0
    if "total_revenue_net" not in df.columns:
        if "discount_pct" in df.columns:
            df["total_revenue_net"] = (df["total_revenue"] * (100 - df["discount_pct"]) / 100.0).round()
        else:
            df["total_revenue_net"] = df["total_revenue"]
    if "total_cost" not in df.columns:
        df["total_cost"] = df["units_sold"] * df["cost_price"] if "cost_price" in df.columns else 0
    if "gross_profit" not in df.columns:
        df["gross_profit"] = (df["total_revenue"] - df["total_cost"]).clip(lower=0)

    return df.sort_values(["sku", "transaction_date"]).reset_index(drop=True), warnings


def validate_and_clean_pred(raw_pred) -> tuple[pd.DataFrame, dict | None, list[str]]:
    """Input guardrails untuk test_predictions.parquet atau JSON keluaran DS."""
    warnings = []
    ds_json_meta = None

    if isinstance(raw_pred, dict) and "product_insights" in raw_pred:
        ds_json_meta = raw_pred
        df = pd.DataFrame(raw_pred["product_insights"])
    else:
        df = pd.DataFrame(raw_pred).copy()

    rename_map = {
        "pred_units_7d": "predicted_units_7d",
        "pred_units_14d": "predicted_units_14d",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    missing = REQUIRED_PRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib data prediksi tidak ditemukan: {sorted(missing)}")

    df["sku"] = df["sku"].astype(str).str.strip().str.upper()

    if "transaction_date" in df.columns:
        df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
        df = df.dropna(subset=["transaction_date"])
        dup_pred = int(df.duplicated(subset=["sku", "transaction_date"]).sum())
        if dup_pred > 0:
            warnings.append(f"Ditemukan {dup_pred} duplikasi pada data prediksi dan telah dideduplikasi.")
            df = df.drop_duplicates(subset=["sku", "transaction_date"], keep="last")
        df = df.sort_values(["sku", "transaction_date"]).reset_index(drop=True)
    else:
        df = df.drop_duplicates(subset=["sku"], keep="last").reset_index(drop=True)

    for col in ["predicted_units_7d", "predicted_units_14d"]:
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        vals = np.where(np.isfinite(vals), vals, 0.0)
        df[col] = np.clip(vals, 0.0, None)

    for opt_col in ["stock", "target_7d", "target_14d", "needs_restock_7d", "needs_restock_14d"]:
        if opt_col in df.columns:
            df[opt_col] = pd.to_numeric(df[opt_col], errors="coerce").fillna(0).clip(lower=0).round().astype(int)

    return df, ds_json_meta, warnings

def get_database_url() -> str | None:
    """Ambil DATABASE_URL dari Streamlit Secrets atau environment variable secara aman."""
    env_url = os.environ.get("DATABASE_URL")
    if env_url and str(env_url).strip():
        return str(env_url).strip()
    try:
        if "DATABASE_URL" in st.secrets:
            val = st.secrets["DATABASE_URL"]
            if val and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return None


def has_database_url() -> bool:
    """Periksa apakah kredensial Neon PostgreSQL tersedia."""
    return get_database_url() is not None


@st.cache_resource(show_spinner=False)
def get_neon_engine():
    """Buat engine SQLAlchemy dengan pool_pre_ping=True agar tahan idle/suspend Neon."""
    if create_engine is None:
        raise ImportError(
            'Library `SQLAlchemy` belum terinstal. Jalankan `pip install SQLAlchemy "psycopg[binary]"`.'
        )
    db_url = get_database_url()
    if not db_url:
        raise ValueError("DATABASE_URL belum diatur di Streamlit Secrets.")
    return create_engine(db_url, pool_pre_ping=True)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_neon_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tarik master produk (stok live) dan detail transaksi dari Neon PostgreSQL (refresh tiap 60 detik)."""
    engine = get_neon_engine()
    df_products = pd.read_sql(
        """
        SELECT id, sku, name, category, unit, buy_price, sell_price, stock, min_stock, updated_at
        FROM products
        ORDER BY sku ASC
        """,
        engine,
    )
    df_sales = pd.read_sql(
        """
        SELECT
            t.created_at,
            p.sku,
            ti.quantity,
            ti.buy_price,
            ti.unit_price,
            ti.subtotal
        FROM transaction_items ti
        JOIN transactions t ON t.id = ti.transaction_id
        JOIN products p ON p.id = ti.product_id
        ORDER BY t.created_at ASC
        """,
        engine,
    )
    return df_products, df_sales


def apply_live_stock_snapshot(df_hist: pd.DataFrame, df_products: pd.DataFrame) -> pd.DataFrame:
    """Buat salinan df_hist dengan nilai stok tanggal terbaru diisi 100% live dari tabel `products` Neon."""
    df_live = df_hist.copy()
    if df_live.empty or df_products is None or df_products.empty:
        return df_live

    prod_meta = (
        df_products.assign(sku=df_products["sku"].astype(str).str.strip().str.upper())
        .set_index("sku")["stock"]
        .to_dict()
    )
    latest_date = df_live["transaction_date"].max()
    latest_mask = df_live["transaction_date"] == latest_date
    df_live.loc[latest_mask, "stock"] = df_live.loc[latest_mask, "sku"].map(
        lambda s: int(prod_meta[s]) if s in prod_meta else 0
    )
    df_live.loc[latest_mask, "is_stockout"] = (
        df_live.loc[latest_mask, "stock"] <= 0
    ).astype(int)
    return df_live


def build_neon_hybrid_dataset(
    base_hist_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int, list[str]]:
    """
    Gabungkan riwayat penjualan CSV dengan transaksi baru & stok terkini 100% live dari Neon.

    Mengembalikan dua versi DataFrame historis agar tidak menimbulkan artefak stok habis palsu:
    - df_hist_clean: Riwayat penjualan & stok historis utuh (untuk KPI Kejadian Stok Habis & Tab 4 Risiko Stok Habis).
    - df_hist_live: Salinan df_hist_clean dengan stok tanggal terbaru memakai stok live Neon (untuk model ML & prioritas restok).
    """
    df_products, df_sales_raw = fetch_neon_tables()
    if df_products.empty:
        raise ValueError("Tabel `products` di Neon masih kosong (0 baris).")

    df_products = df_products.copy()
    df_products["sku"] = df_products["sku"].astype(str).str.strip().str.upper()

    prod_meta = df_products.set_index("sku").to_dict(orient="index")
    active_skus = df_products["sku"].tolist()

    df_csv = base_hist_df.copy()
    brand_map = {}
    if "brand" in df_csv.columns:
        brand_map = df_csv.dropna(subset=["brand"]).groupby("sku")["brand"].last().to_dict()
    for sku, _, brand, _ in DEFAULT_CATALOG:
        brand_map.setdefault(sku, brand)

    neon_tx_rows = len(df_sales_raw)

    if not df_sales_raw.empty:
        sales = df_sales_raw.copy()
        sales["sku"] = sales["sku"].astype(str).str.strip().str.upper()
        sales["transaction_date"] = (
            pd.to_datetime(sales["created_at"], utc=True)
            .dt.tz_convert("Asia/Jakarta")
            .dt.tz_localize(None)
            .dt.normalize()
        )
        sales["quantity"] = pd.to_numeric(sales["quantity"], errors="coerce").fillna(0)
        sales["buy_price"] = pd.to_numeric(sales["buy_price"], errors="coerce").fillna(0)
        sales["subtotal"] = pd.to_numeric(sales["subtotal"], errors="coerce").fillna(0)
        sales["line_cost"] = sales["buy_price"] * sales["quantity"]

        daily_neon = (
            sales.groupby(["sku", "transaction_date"], as_index=False)
            .agg(
                units_sold=("quantity", "sum"),
                total_revenue=("subtotal", "sum"),
                total_cost=("line_cost", "sum"),
            )
        )

        neon_min_date = daily_neon["transaction_date"].min()
        neon_max_date = daily_neon["transaction_date"].max()
        csv_max_date = df_csv["transaction_date"].max()

        if pd.notna(csv_max_date) and (neon_min_date - csv_max_date).days > 1:
            shift_delta = (neon_min_date - pd.Timedelta(days=1)) - csv_max_date
            df_csv["transaction_date"] = df_csv["transaction_date"] + shift_delta

        df_csv_past = df_csv[df_csv["transaction_date"] < neon_min_date].copy()

        neon_dates = pd.date_range(start=neon_min_date, end=neon_max_date, freq="D")
        grid = pd.MultiIndex.from_product(
            [active_skus, neon_dates], names=["sku", "transaction_date"]
        ).to_frame(index=False)

        neon_grid = grid.merge(daily_neon, on=["sku", "transaction_date"], how="left")
        neon_grid["units_sold"] = neon_grid["units_sold"].fillna(0).round().astype(int)
        neon_grid["total_revenue"] = neon_grid["total_revenue"].fillna(0)
        neon_grid["total_cost"] = neon_grid["total_cost"].fillna(0)
        neon_grid["total_revenue_net"] = neon_grid["total_revenue"]
        neon_grid["gross_profit"] = (neon_grid["total_revenue"] - neon_grid["total_cost"]).clip(lower=0)
        neon_grid["discount_pct"] = 0
        neon_grid["is_promo_or_holiday"] = neon_grid["transaction_date"].dt.dayofweek.isin([5, 6]).astype(int)
        neon_grid["name"] = neon_grid["sku"].map(lambda s: prod_meta.get(s, {}).get("name", s))
        neon_grid["brand"] = neon_grid["sku"].map(lambda s: brand_map.get(s, ""))
        neon_grid["category"] = neon_grid["sku"].map(lambda s: prod_meta.get(s, {}).get("category", "Lainnya"))
        neon_grid["cost_price"] = neon_grid["sku"].map(lambda s: int(prod_meta.get(s, {}).get("buy_price", 0)))
        neon_grid["selling_price"] = neon_grid["sku"].map(lambda s: int(prod_meta.get(s, {}).get("sell_price", 0)))

        # Di tabel products Neon, `stock` adalah sisa stok terkini SETELAH transaksi berjalan.
        # Untuk catatan historis harian (stok awal hari), tambahkan units_sold agar (stock - units_sold) == sisa stok aktual.
        live_stock_series = neon_grid["sku"].map(lambda s: int(prod_meta.get(s, {}).get("stock", 0)))
        neon_grid["stock"] = live_stock_series + neon_grid["units_sold"]
        neon_grid["is_stockout"] = (live_stock_series <= 0).astype(int)

        df_combined = pd.concat([df_csv_past, neon_grid], ignore_index=True)
    else:
        # Tidak menimpa stok historis CSV saat tabel transaksi Neon masih kosong,
        # namun tetap menyertakan produk baru yang ditambahkan di tabel `products` Neon.
        df_combined = df_csv.copy()
        csv_skus = set(df_combined["sku"].astype(str).str.strip().str.upper().unique())
        new_neon_skus = [s for s in active_skus if s not in csv_skus]
        if new_neon_skus:
            ref_date = df_combined["transaction_date"].max()
            if pd.isna(ref_date):
                ref_date = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None).normalize()
            new_rows = []
            for s in new_neon_skus:
                meta_s = prod_meta.get(s, {})
                stk = int(meta_s.get("stock", 0))
                new_rows.append({
                    "transaction_date": ref_date,
                    "sku": s,
                    "name": meta_s.get("name", s),
                    "brand": brand_map.get(s, ""),
                    "category": meta_s.get("category", "Lainnya"),
                    "cost_price": int(meta_s.get("buy_price", 0)),
                    "selling_price": int(meta_s.get("sell_price", 0)),
                    "stock": stk,
                    "units_sold": 0,
                    "discount_pct": 0,
                    "is_promo_or_holiday": int(pd.Timestamp(ref_date).dayofweek in [5, 6]),
                    "is_stockout": int(stk <= 0),
                    "total_revenue": 0,
                    "total_revenue_net": 0,
                    "total_cost": 0,
                    "gross_profit": 0,
                })
            df_combined = pd.concat([df_combined, pd.DataFrame(new_rows)], ignore_index=True)

    df_combined["name"] = df_combined["sku"].map(
        lambda s: prod_meta[s]["name"] if s in prod_meta else s
    )
    df_combined["category"] = df_combined["sku"].map(
        lambda s: prod_meta[s]["category"] if s in prod_meta else "Lainnya"
    )
    df_combined["cost_price"] = df_combined["sku"].map(
        lambda s: int(prod_meta[s]["buy_price"]) if s in prod_meta else 0
    )
    df_combined["selling_price"] = df_combined["sku"].map(
        lambda s: int(prod_meta[s]["sell_price"]) if s in prod_meta else 0
    )

    neon_sku_id_map = {
        s: int(meta["id"]) for s, meta in prod_meta.items() if "id" in meta and pd.notna(meta["id"])
    }
    df_hist_clean, warnings = validate_and_clean_hist(df_combined, sku_id_map=neon_sku_id_map)
    df_hist_live = apply_live_stock_snapshot(df_hist_clean, df_products)
    return df_hist_clean, df_hist_live, df_products, neon_tx_rows, warnings


def sync_recommendations_to_neon(df_insights: pd.DataFrame) -> tuple[bool, str]:
    """Simpan hasil prediksi & rekomendasi restok 7 hari ke tabel `restock_recommendations` di Neon."""
    if not has_database_url() or create_engine is None or text is None:
        return False, "Koneksi Neon belum aktif."
    if df_insights is None or df_insights.empty:
        return False, "Data rekomendasi kosong."

    try:
        engine = get_neon_engine()
        with engine.begin() as conn:
            table_exists = conn.execute(
                text("SELECT to_regclass('public.restock_recommendations')")
            ).scalar()
            if table_exists is None:
                return False, "Menunggu migrasi tabel `restock_recommendations` dari tim Full-stack."

            upsert_sql = text(
                """
                INSERT INTO restock_recommendations (
                    sku,
                    predicted_units_7d,
                    recommended_restock_qty_7d,
                    suggested_min_stock,
                    restock_priority,
                    updated_at
                )
                VALUES (
                    :sku,
                    :predicted_units_7d,
                    :recommended_restock_qty_7d,
                    :suggested_min_stock,
                    :restock_priority,
                    NOW()
                )
                ON CONFLICT (sku) DO UPDATE SET
                    predicted_units_7d = EXCLUDED.predicted_units_7d,
                    recommended_restock_qty_7d = EXCLUDED.recommended_restock_qty_7d,
                    suggested_min_stock = EXCLUDED.suggested_min_stock,
                    restock_priority = EXCLUDED.restock_priority,
                    updated_at = NOW();
                """
            )

            records = []
            for _, row in df_insights.iterrows():
                records.append({
                    "sku": str(row["sku"]).strip().upper(),
                    "predicted_units_7d": int(round(float(row.get("predicted_units_7d", 0)))),
                    "recommended_restock_qty_7d": int(round(float(row.get("recommended_restock_qty_7d", 0)))),
                    "suggested_min_stock": int(round(float(row.get("suggested_min_stock_threshold", 0)))),
                    "restock_priority": str(row.get("restock_priority", "AMAN")),
                })
            conn.execute(upsert_sql, records)

        return True, f"Tersinkron ke Neon ({len(records)} SKU di tabel `restock_recommendations`)."
    except Exception as exc:
        return False, f"Gagal menyinkronkan ke Neon: {exc}"
