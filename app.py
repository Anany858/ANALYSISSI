from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
import os

app = Flask(__name__)
CORS(app)

state = {'df': None, 'engine': None, 'table': 'inventory'}


@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


# ── Connect to PostgreSQL ─────────────────────────────────────────────────────

@app.route('/api/connect', methods=['POST'])
def connect():
    b = request.json
    url = f"postgresql+psycopg://{b['user']}:{b['password']}@{b['host']}:{b.get('port', 5432)}/{b['db']}?sslmode=require"
    try:
        engine = create_engine(url)
        with engine.connect() as conn:
            conn.execute(text('SELECT 1'))
        state['engine'] = engine
        return jsonify({'ok': True})

    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 400


# ── Upload file ───────────────────────────────────────────────────────────────

@app.route('/api/upload', methods=['POST'])
def upload():
    file = request.files.get('file')
    if not file:
        return jsonify({'error': 'No file provided'}), 400
    df = pd.read_csv(file) if file.filename.endswith('.csv') else pd.read_excel(file)
    state['df'] = df
    return jsonify({
        'rows': len(df),
        'columns': list(df.columns),
        'nulls': int(df.isnull().sum().sum()),
        'preview': to_json(df.head(10))
    })


# ── Clean data ────────────────────────────────────────────────────────────────

@app.route('/api/clean', methods=['POST'])
def clean():
    df = state['df']
    if df is None:
        return jsonify({'error': 'Upload a file first'}), 400

    log = []
    df = df.copy()

    # Clean column names
    df.columns = [
        c.strip().lower().replace(' ', '_')
         .replace('($)', '').replace('(', '').replace(')', '').strip('_')
        for c in df.columns
    ]
    log.append('Column names converted to snake_case')

    # Strip whitespace and fix casing on text columns
    for col in df.select_dtypes('object').columns:
        df[col] = df[col].str.strip().str.title()
    log.append('Whitespace stripped, text Title-cased')

    # Remove duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    if before - len(df):
        log.append(f'Removed {before - len(df)} duplicate rows')

    # Fix negative quantities
    for col in df.columns:
        if 'quantity' in col or 'stock' in col:
            neg = (df[col] < 0).sum()
            if neg:
                df[col] = df[col].abs()
                log.append(f'Fixed {neg} negative values in {col}')

    # Fill nulls
    for col in df.columns:
        nulls = df[col].isnull().sum()
        if nulls:
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna('Unknown')
            log.append(f'Filled {nulls} nulls in {col}')

    # Parse date columns
    for col in df.columns:
        if 'date' in col or 'updated' in col:
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce', format='mixed')
                log.append(f'Parsed {col} as datetime')
            except Exception:
                pass

    # Add computed columns
    if 'unit_cost' in df.columns and 'quantity_in_stock' in df.columns:
        df['stock_value'] = (df['unit_cost'] * df['quantity_in_stock']).round(2)
        log.append('Computed stock_value = unit_cost × quantity_in_stock')
    if 'selling_price' in df.columns and 'unit_cost' in df.columns:
        df['margin_pct'] = ((df['selling_price'] - df['unit_cost']) / df['unit_cost'].replace(0, np.nan) * 100).round(2)
        log.append('Computed margin_pct')
    if 'quantity_in_stock' in df.columns and 'reorder_level' in df.columns:
        df['needs_reorder'] = df['quantity_in_stock'] <= df['reorder_level']
        log.append('Computed needs_reorder flag')

    state['df'] = df
    return jsonify({'log': log, 'rows': len(df), 'columns': list(df.columns), 'preview': to_json(df.head(10))})


# ── Load to PostgreSQL ────────────────────────────────────────────────────────

@app.route('/api/load', methods=['POST'])
def load():
    df = state['df']
    engine = state['engine']
    if df is None:
        return jsonify({'error': 'Upload and clean first'}), 400
    if engine is None:
        return jsonify({'error': 'Not connected to PostgreSQL'}), 400

    table = request.json.get('table', 'inventory')
    state['table'] = table

    for col in df.select_dtypes('datetime64[ns]').columns:
        df[col] = df[col].astype(str)

    df.to_sql(table, engine, if_exists='replace', index=False)
    return jsonify({'ok': True, 'rows': len(df), 'table': table})


# ── Run SQL query ─────────────────────────────────────────────────────────────

@app.route('/api/query', methods=['POST'])
def query():
    engine = state['engine']
    if engine is None:
        return jsonify({'error': 'Not connected to PostgreSQL'}), 400
    sql = request.json.get('query', '').strip()
    if not sql:
        return jsonify({'error': 'No query provided'}), 400
    try:
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            rows = [dict(r._mapping) for r in result]
            cols = list(result.keys())
        return jsonify({'rows': safe(rows), 'columns': cols, 'count': len(rows)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ── Analytics for dashboard ───────────────────────────────────────────────────

@app.route('/api/analytics')
def analytics():
    engine = state['engine']
    if engine is None:
        return jsonify({'error': 'Not connected'}), 400

    t = state['table']
    df = state['df']
    cols = list(df.columns) if df is not None else []

    cat  = next((c for c in cols if 'category' in c), 'category')
    qty  = next((c for c in cols if 'quantity' in c or ('stock' in c and 'value' not in c)), 'quantity_in_stock')
    val  = next((c for c in cols if 'stock_value' in c), 'stock_value')
    sup  = next((c for c in cols if 'supplier' in c), 'supplier')
    name = next((c for c in cols if 'name' in c), 'product_name')
    mar  = next((c for c in cols if 'margin' in c), 'margin_pct')

    def q(sql):
        try:
            with engine.connect() as conn:
                r = conn.execute(text(sql))
                return [dict(x._mapping) for x in r]
        except Exception:
            return []

    out = {}

    kpi = q(f"SELECT COUNT(*) AS products, SUM({qty}) AS units, ROUND(SUM({val})::numeric,2) AS stock_value, SUM(CASE WHEN needs_reorder THEN 1 ELSE 0 END) AS reorder_count, ROUND(AVG({mar})::numeric,2) AS avg_margin FROM {t}")
    if kpi:
        out['kpis'] = kpi[0]

    rows = q(f"SELECT {cat}, SUM({qty}) AS total FROM {t} GROUP BY {cat} ORDER BY total DESC")
    if rows:
        out['by_category'] = {'labels': [r[cat] for r in rows], 'values': [r['total'] for r in rows]}

    rows = q(f"SELECT {cat}, ROUND(SUM({val})::numeric,2) AS total FROM {t} GROUP BY {cat} ORDER BY total DESC")
    if rows:
        out['by_value'] = {'labels': [r[cat] for r in rows], 'values': [r['total'] for r in rows]}

    rows = q(f"SELECT {name}, ROUND({val}::numeric,2) AS v FROM {t} ORDER BY {val} DESC LIMIT 10")
    if rows:
        out['top10'] = {'labels': [r[name] for r in rows], 'values': [r['v'] for r in rows]}

    rows = q(f"SELECT {sup}, SUM({qty}) AS total FROM {t} GROUP BY {sup} ORDER BY total DESC")
    if rows:
        out['by_supplier'] = {'labels': [r[sup] for r in rows], 'values': [r['total'] for r in rows]}

    return jsonify(out)


# ── Helpers ───────────────────────────────────────────────────────────────────

def to_json(df):
    return [{k: v_(v) for k, v in row.items()} for row in df.to_dict(orient='records')]

def safe(rows):
    return [{k: v_(v) for k, v in r.items()} for r in rows]

def v_(v):
    if v is None: return None
    try:
        if pd.isna(v): return None
    except Exception: pass
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, np.floating): return float(v)
    if isinstance(v, np.bool_): return bool(v)
    if isinstance(v, pd.Timestamp): return v.isoformat()
    return v


if __name__ == '__main__':
    print('\n  Open http://localhost:5050\n')
    app.run(port=5050, debug=True)
