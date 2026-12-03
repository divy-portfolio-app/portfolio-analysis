"""Local SQLite store: every uploaded/fetched price series, every analysis run and its estimates.
New data MERGES into history (same date -> newest value wins), so estimates are always computed on the longest
history the app has ever seen. File: portfolio_data/portfolio.db next to the app (override with PORTFOLIO_DB)."""
import os, json, sqlite3, threading, datetime as dt
import pandas as pd

_ctx = threading.local()      # per-visitor database path (each Streamlit session runs in its own thread)

DB_PATH = os.environ.get("PORTFOLIO_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "portfolio_data", "portfolio.db"))


def set_path(path):
    """Use a different database file for the current visitor/session."""
    _ctx.path = path


def current_path():
    return getattr(_ctx, "path", DB_PATH)


def _conn():
    os.makedirs(os.path.dirname(current_path()), exist_ok=True)
    c = sqlite3.connect(current_path())
    c.executescript("""
    CREATE TABLE IF NOT EXISTS prices(kind TEXT, name TEXT, date TEXT, price REAL, source TEXT, saved_at TEXT,
        PRIMARY KEY(kind,name,date));
    CREATE TABLE IF NOT EXISTS factors(name TEXT, date TEXT, value REAL, saved_at TEXT, PRIMARY KEY(name,date));
    CREATE TABLE IF NOT EXISTS uploads(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, kind TEXT, source TEXT, detail TEXT);
    CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, params TEXT, n_obs INTEGER, ppy INTEGER,
        first_date TEXT, last_date TEXT);
    CREATE TABLE IF NOT EXISTS estimates(run_id INTEGER, asset TEXT, mu REAL, sigma REAL, beta REAL, se_mu REAL, n_obs INTEGER);
    CREATE TABLE IF NOT EXISTS results(run_id INTEGER, key TEXT, payload TEXT);
    """)
    return c


def save_prices(kind, series_dict, source):
    """Upsert. Returns {name: (rows_added, rows_updated)}."""
    now = dt.datetime.now().isoformat(timespec="seconds")
    out = {}
    with _conn() as c:
        for name, s in series_dict.items():
            old = dict(c.execute("SELECT date, price FROM prices WHERE kind=? AND name=?", (kind, name)).fetchall())
            add = upd = 0
            rows = []
            for d, p in s.items():
                k = pd.Timestamp(d).strftime("%Y-%m-%d")
                if k not in old:
                    add += 1
                elif abs(old[k] - float(p)) > 1e-12:
                    upd += 1
                rows.append((kind, name, k, float(p), source, now))
            c.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?)", rows)
            out[name] = (add, upd)
        c.execute("INSERT INTO uploads(ts,kind,source,detail) VALUES (?,?,?,?)",
                  (now, kind, source, json.dumps({k: v for k, v in out.items()})))
    return out


def list_names(kind):
    with _conn() as c:
        return pd.read_sql_query("SELECT name, COUNT(*) AS rows, MIN(date) AS first, MAX(date) AS last, MAX(source) AS source "
                                 "FROM prices WHERE kind=? GROUP BY name ORDER BY name", c, params=(kind,))


def load_prices(kind, names):
    out = {}
    with _conn() as c:
        for n in names:
            df = pd.read_sql_query("SELECT date, price FROM prices WHERE kind=? AND name=? ORDER BY date", c, params=(kind, n))
            if len(df):
                s = pd.Series(df["price"].values, index=pd.to_datetime(df["date"]), name=n)
                out[n] = s
    return out


def delete_name(kind, name):
    with _conn() as c:
        c.execute("DELETE FROM prices WHERE kind=? AND name=?", (kind, name))


def save_factors(df):
    now = dt.datetime.now().isoformat(timespec="seconds")
    with _conn() as c:
        rows = [(col, d.strftime("%Y-%m-%d"), float(v), now) for col in df.columns for d, v in df[col].dropna().items()]
        c.executemany("INSERT OR REPLACE INTO factors VALUES (?,?,?,?)", rows)
        c.execute("INSERT INTO uploads(ts,kind,source,detail) VALUES (?,?,?,?)", (now, "factors", "upload", json.dumps(list(df.columns))))


def load_factors():
    with _conn() as c:
        df = pd.read_sql_query("SELECT name, date, value FROM factors", c)
    if df.empty:
        return None
    p = df.pivot(index="date", columns="name", values="value")
    p.index = pd.to_datetime(p.index)
    return p.sort_index()


def save_run(params, n_obs, ppy, first, last, estimates, results=None):
    now = dt.datetime.now().isoformat(timespec="seconds")
    with _conn() as c:
        cur = c.execute("INSERT INTO runs(ts,params,n_obs,ppy,first_date,last_date) VALUES (?,?,?,?,?,?)",
                        (now, json.dumps(params, default=str), n_obs, ppy, str(first), str(last)))
        rid = cur.lastrowid
        c.executemany("INSERT INTO estimates VALUES (?,?,?,?,?,?,?)",
                      [(rid, a, e["mu"], e["sigma"], e.get("beta"), e["se_mu"], n_obs) for a, e in estimates.items()])
        for k, v in (results or {}).items():
            c.execute("INSERT INTO results VALUES (?,?,?)", (rid, k, json.dumps(v, default=str)))
    return rid


def run_history():
    with _conn() as c:
        return pd.read_sql_query("SELECT r.id AS run, r.ts, r.n_obs, r.first_date, r.last_date, e.asset, e.mu, e.sigma, e.beta, e.se_mu "
                                 "FROM runs r JOIN estimates e ON e.run_id=r.id ORDER BY r.id", c)


def export_csv(folder):
    os.makedirs(folder, exist_ok=True)
    with _conn() as c:
        for t in ("prices", "factors", "runs", "estimates"):
            pd.read_sql_query(f"SELECT * FROM {t}", c).to_csv(os.path.join(folder, f"{t}.csv"), index=False)


def backup_bytes():
    """Whole database as bytes (for the 'save my data' download)."""
    import tempfile
    with _conn() as c:
        pass
    src = sqlite3.connect(current_path())
    fd, tmp = tempfile.mkstemp(suffix=".db"); os.close(fd)
    dst = sqlite3.connect(tmp)
    src.backup(dst); dst.close(); src.close()
    with open(tmp, "rb") as f:
        b = f.read()
    os.remove(tmp)
    return b


def restore_bytes(b):
    """Merge a backup made by backup_bytes() into the current database (same date -> backup value wins). Returns counts."""
    import tempfile
    fd, tmp = tempfile.mkstemp(suffix=".db"); os.close(fd)
    with open(tmp, "wb") as f:
        f.write(b)
    try:
        chk = sqlite3.connect(tmp)
        tabs = {r[0] for r in chk.execute("select name from sqlite_master where type='table'")}
        chk.close()
        if not {"prices", "factors", "runs", "estimates"} <= tabs:
            raise ValueError("This file is not a backup made by this app.")
        with _conn() as c:
            c.execute("ATTACH DATABASE ? AS bk", (tmp,))
            n_p = c.execute("select count(*) from bk.prices").fetchone()[0]
            c.execute("INSERT OR REPLACE INTO prices SELECT * FROM bk.prices")
            c.execute("INSERT OR REPLACE INTO factors SELECT * FROM bk.factors")
            off = c.execute("select coalesce(max(id),0) from runs").fetchone()[0]
            c.execute("INSERT INTO runs(ts,params,n_obs,ppy,first_date,last_date) SELECT ts,params,n_obs,ppy,first_date,last_date FROM bk.runs ORDER BY id")
            c.execute("INSERT INTO estimates SELECT run_id+?,asset,mu,sigma,beta,se_mu,n_obs FROM bk.estimates", (off,))
            c.commit()
            c.execute("DETACH DATABASE bk")
        return n_p
    finally:
        os.remove(tmp)
