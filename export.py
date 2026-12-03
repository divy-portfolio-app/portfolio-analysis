"""Excel export: every result table plus native Excel charts (pie, scatter, line, bar) and a colour-scale heatmap."""
import io
import numpy as np
import pandas as pd


def build_excel(tables, charts):
    """tables: ordered dict name -> DataFrame (index written).  charts: list of dict(kind, sheet, title, ...)"""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter", datetime_format="yyyy-mm-dd") as xw:
        wb = xw.book
        hdr = wb.add_format({"bold": True, "bg_color": "#DCE6F1", "border": 1})
        pos = {}
        for name, df in tables.items():
            sn = name[:31]
            d = df.copy()
            if isinstance(d, pd.Series):
                d = d.to_frame()
            d.to_excel(xw, sheet_name=sn)
            ws = xw.sheets[sn]
            ws.set_column(0, 0, 28)
            ws.set_column(1, max(1, d.shape[1]), 16)
            ws.freeze_panes(1, 1)
            pos[sn] = (d, ws)
        for ch in charts:
            sn = ch["sheet"][:31]
            if sn not in pos:
                continue
            d, ws = pos[sn]
            n = len(d)
            col = lambda c: list(d.columns).index(c) + 1   # +1 for the index column
            kind = ch["kind"]
            if kind == "heatmap":
                ws.conditional_format(1, 1, n, d.shape[1], {"type": "3_color_scale", "min_type": "num", "min_value": -1,
                                                           "mid_type": "num", "mid_value": 0, "max_type": "num", "max_value": 1,
                                                           "min_color": "#2166AC", "mid_color": "#FFFFFF", "max_color": "#B2182B"})
                continue
            c = wb.add_chart({"type": {"pie": "pie", "scatter": "scatter", "line": "line", "bar": "bar", "column": "column"}[kind],
                              **({"subtype": "smooth"} if kind == "scatter" and ch.get("smooth") else {})})
            for y in ch["y"]:
                s = {"name": [sn, 0, col(y)], "values": [sn, 1, col(y), n, col(y)]}
                if kind == "scatter":
                    s["categories"] = [sn, 1, col(ch["x"]), n, col(ch["x"])]
                    s["marker"] = {"type": "circle", "size": 5}
                elif ch.get("x") == "index":
                    s["categories"] = [sn, 1, 0, n, 0]
                elif ch.get("x"):
                    s["categories"] = [sn, 1, col(ch["x"]), n, col(ch["x"])]
                else:
                    s["categories"] = [sn, 1, 0, n, 0]
                if kind == "line":
                    s["line"] = {"width": 1.5}
                c.add_series(s)
            c.set_title({"name": ch["title"]})
            if kind in ("scatter", "line", "bar", "column"):
                if ch.get("xtitle"): c.set_x_axis({"name": ch["xtitle"]})
                if ch.get("ytitle"): c.set_y_axis({"name": ch["ytitle"]})
            c.set_size({"width": 720, "height": 380})
            ws.insert_chart(1, d.shape[1] + 3, c)
    return buf.getvalue()
