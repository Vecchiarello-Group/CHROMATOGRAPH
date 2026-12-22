import ast
import copy
import importlib
import importlib.util
import sys
import types
from datetime import datetime
from pathlib import Path
import ipywidgets as widgets
from IPython.display import display, clear_output

def launch_config_gui():

    # ==============================================================================
    # 1. Locate Project Root, Deep-Merge Configs, Check Nested Schema, Load DBs
    # ==============================================================================
    here = Path(__file__).resolve()
    for candidate in [Path.cwd().resolve(), Path.cwd().resolve().parent, here.parents[1], here.parents[2]]:
        if (candidate / "chroma_config.py").exists() or (candidate / "chroma_config_auto.py").exists():
            ROOT = candidate
            break

    MASTER_CONFIG_FILE = ROOT / "chroma_config.py"
    AUTO_CONFIG_FILE = ROOT / "chroma_config_auto.py"
    assert MASTER_CONFIG_FILE.exists(), f"Base template chroma_config.py not found at {MASTER_CONFIG_FILE}"

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


    def _load_config_dict(py_path: Path) -> dict:
        """Load public data variables from a config .py file directly from disk."""
        spec = importlib.util.spec_from_file_location(f"_cfg_{py_path.stem}", py_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        data = {}
        for k, v in vars(mod).items():
            if k.startswith("_") or k == "ACTIVE_ISOTHERM_CONFIG":
                continue
            if isinstance(v, (types.ModuleType, type)) or callable(v):
                continue
            data[k] = copy.deepcopy(v)
        return data


    def deep_merge(base, overlay):
        """Overlay dict values onto a deep copy of base; lists/scalars replace directly."""
        if isinstance(base, dict) and isinstance(overlay, dict):
            merged = copy.deepcopy(base)
            for k, v in overlay.items():
                if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
                    merged[k] = deep_merge(merged[k], v)
                else:
                    merged[k] = copy.deepcopy(v)
            return merged
        return copy.deepcopy(overlay)


    # Always start from chroma_config.py so new parameters inherit their defaults
    master_cfg = _load_config_dict(MASTER_CONFIG_FILE)
    if AUTO_CONFIG_FILE.exists():
        auto_cfg = _load_config_dict(AUTO_CONFIG_FILE)
        merged_cfg = deep_merge(master_cfg, auto_cfg)
        LOADED_FROM = f"{MASTER_CONFIG_FILE.name} (base) + {AUTO_CONFIG_FILE.name} (overrides)"
    else:
        merged_cfg = copy.deepcopy(master_cfg)
        LOADED_FROM = f"{MASTER_CONFIG_FILE.name} (no auto config yet)"

    # Expose merged config as cfg.<PARAM> so Sections 2–9 work unchanged
    cfg = types.SimpleNamespace(**merged_cfg)

    # Nested schema of keys currently exposed by the GUI
    #   dict  -> check nested keys recursively
    #   [dict]-> check keys inside each dict element of a list
    #   None  -> scalar/leaf exposed directly
    #   "*"   -> dynamic section rendered automatically by the GUI
    GUI_EXPOSED_SCHEMA = {
        "BASE_PKA_DIR": None,
        "COLUMN_PARAMS": {"length": None, "diameter": None, "porosity_extra": None},
        "RESIN_PARAMS": {
            "resin_name": None,
            "resin_type": None,
            "particle_dia_microns": None,
            "porosity_intra": None,
            "IEX_settings": {
                "sites": [{"name": None, "pka": None, "capacity": None}],
            },
        },
        "BUFFER_PARAMS": {
            "Load": {
                "pH": None,
                "salt_mM": None,
                "buffer_species": [{"name": None, "conc_mM": None}],
            },
            "Elute": {
                "pH": None,
                "salt_mM": None,
                "buffer_species": [{"name": None, "conc_mM": None}],
            },
        },
        "PROTEIN_PARAMS": {
            "protein_binding": None,
            "cf_total": None,
            "species": [{
                "name": None, "fraction": None, "mw_kDa": None,
                "diffusion_coeff": None, "extinction_coeff": None, "pka_csv": None,
            }],
        },
        "ISOTHERM_TYPE": None,
        "ISOTHERM_LIBRARY": "*",
        "OPERATING_PARAMS": {
            "flow_rate": None,
            "gradient_type": None,
            "volumes": {"equilibrate": None, "load": None, "wash": None},
            "linear_settings": {"elute": None, "hold": None},
            "step_settings": [{"cv": None, "ratio": None}],
        },
        "SKID_PARAMS": {
            "system_dead_volume": None,
            "UV_saturation_limit": None,
            "protein_plot_units": None,
        },
        "SOLVER_PARAMS": {
            "nrad": None,
            "nax": None,
            "discretization": None,
            "rtol": None,
            "ion_atol": None,
            "protein_atol": None,
            "log_comp_atol": None,
            "Davies_eqn": None,
            "enable_profiling": None,
        },
    }


    def find_unexposed_keys(data, schema, prefix="") -> list[str]:
        if schema == "*":
            return []
        unexposed = []
        if isinstance(data, dict) and isinstance(schema, dict):
            for k, v in data.items():
                path = f"{prefix}.{k}" if prefix else k
                if k not in schema:
                    unexposed.append(path)
                else:
                    unexposed.extend(find_unexposed_keys(v, schema[k], path))
        elif isinstance(data, list) and isinstance(schema, list) and schema:
            item_schema = schema[0]
            seen = set()
            for item in data:
                if isinstance(item, dict) and isinstance(item_schema, dict):
                    for path in find_unexposed_keys(item, item_schema, f"{prefix}[]"):
                        if path not in seen:
                            seen.add(path)
                            unexposed.append(path)
        return unexposed


    unexposed_keys = find_unexposed_keys(master_cfg, GUI_EXPOSED_SCHEMA)
    if unexposed_keys:
        print("⚠️ Parameters in chroma_config.py not yet exposed in the GUI (defaults will be preserved on save):")
        for key_path in unexposed_keys:
            print(f"   - {key_path}")


    def _find_repo_file(filename: str) -> Path | None:
        search_paths = [
            ROOT / filename,
            ROOT / "colsim" / filename,
            ROOT / "colsim" / "utils" / filename,
            ROOT / "utils" / filename,
        ]
        for p in search_paths:
            if p.exists():
                return p
        return next(ROOT.rglob(filename), None)


    def _load_dict_from_module(filename: str, preferred_names: list[str]) -> tuple[dict, Path | None]:
        path = _find_repo_file(filename)
        if path is None:
            return {}, None
        try:
            spec = importlib.util.spec_from_file_location(path.stem, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for attr in preferred_names:
                val = getattr(mod, attr, None)
                if isinstance(val, dict) and val:
                    return val, path
            candidates = [
                v for k, v in vars(mod).items()
                if not k.startswith("_") and isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values())
            ]
            if candidates:
                return max(candidates, key=len), path
        except Exception as exc:
            print(f"⚠️ Could not load {path.name}: {exc}")
        return {}, path


    RESIN_DB, RESIN_DB_PATH = _load_dict_from_module(
        "resin_database.py",
        ["RESIN_DATABASE", "RESIN_DB", "RESINS", "resin_database", "resin_db"],
    )
    BUFFER_DB, BUFFER_DB_PATH = _load_dict_from_module(
        "buffer_database.py",
        ["BUFFER_DATABASE", "BUFFER_DB", "BUFFERS", "BUFFER_SPECIES", "buffer_database", "buffer_db"],
    )

    # ==============================================================================
    # 2. Formatting & Parsing Helpers
    # ==============================================================================
    style_lbl = {"description_width": "180px"}
    layout_w = widgets.Layout(width="430px")

    def _fmt_num(val) -> str:
        if isinstance(val, (int, float)):
            if val != 0 and (abs(val) < 1e-3 or abs(val) >= 1e5):
                return f"{val:.6g}"
            return str(val)
        return str(val)

    def _parse_float(raw: str, label: str) -> float:
        try:
            return float(str(raw).strip())
        except ValueError:
            raise ValueError(f"Invalid number for '{label}': {raw!r}")

    def _to_py_literal(obj, indent: int = 0) -> str:
        """Format dicts/lists cleanly as valid Python code (keeps short numeric lists inline)."""
        pad = " " * indent
        next_pad = " " * (indent + 4)
        if isinstance(obj, dict):
            if not obj:
                return "{}"
            items = [f"{next_pad}{repr(k)}: {_to_py_literal(v, indent + 4)}" for k, v in obj.items()]
            return "{\n" + ",\n".join(items) + f"\n{pad}}}"
        if isinstance(obj, list):
            if not obj:
                return "[]"
            if all(isinstance(x, (int, float, bool)) for x in obj):
                return "[" + ", ".join(repr(x) for x in obj) + "]"
            items = [f"{next_pad}{_to_py_literal(v, indent + 4)}" for v in obj]
            return "[\n" + ",\n".join(items) + f"\n{pad}]"
        return repr(obj)

    def _norm_key(s: str) -> str:
        return str(s).strip().lower().replace(" ", "").replace("_", "").replace("-", "")

    # ==============================================================================
    # 3. Tab 0: Paths & Column Geometry
    # ==============================================================================
    w_pka_dir = widgets.Text(
        value=str(getattr(cfg, "BASE_PKA_DIR", Path("pka/results/protein_pka_analysis"))),
        description="Base pKa Dir:", style=style_lbl, layout=layout_w
    )
    col = copy.deepcopy(cfg.COLUMN_PARAMS)
    w_col_len = widgets.FloatText(value=col["length"], description="Length (cm):", step=0.1, style=style_lbl, layout=layout_w)
    w_col_dia = widgets.FloatText(value=col["diameter"], description="Inner Diameter (cm):", step=0.05, style=style_lbl, layout=layout_w)
    w_col_por = widgets.FloatText(value=col["porosity_extra"], description="Extra Porosity (e_c):", step=0.01, style=style_lbl, layout=layout_w)

    tab_col = widgets.VBox([
        widgets.HTML("<b>File Paths & Column Geometry</b>"),
        w_pka_dir, w_col_len, w_col_dia, w_col_por
    ])

    # ==============================================================================
    # 4. Tab 1: Resin Properties (Dropdown + Auto-populate + IEX Site Boxes)
    # ==============================================================================
    res = copy.deepcopy(cfg.RESIN_PARAMS)
    resin_db_names = sorted(RESIN_DB.keys())
    resin_options = resin_db_names + ["Custom"]

    # Match initial resin_name case/space-insensitively against resin_database.py
    raw_res_name = str(res.get("resin_name", "Custom"))
    matched_res_name = "Custom"
    for db_name in resin_db_names:
        if _norm_key(db_name) == _norm_key(raw_res_name):
            matched_res_name = db_name
            break

    resin_note_html = (
        "<div style='background:#f4f7fb;border-left:4px solid #2b6cb0;padding:8px 12px;margin:4px 0 8px 0;'>"
        "<b>Instructions:</b> Select a resin from <code>resin_database.py</code> or choose <b>Custom</b>. "
        "The lower parameter boxes are <b>only required when Custom is selected</b>—for database resins, "
        "they auto-populate below as a read-only preview (if a database resin omits <code>porosity_intra</code>, "
        "that field stays editable as a fallback)."
        + (f"<br><small>Loaded {len(resin_db_names)} resins from <code>{RESIN_DB_PATH.name}</code>.</small>"
        if resin_db_names else
        "<br><small style='color:#b7791f;'>⚠️ Could not auto-load resin entries from resin_database.py; only 'Custom' is listed.</small>")
        + "</div>"
    )

    w_res_name = widgets.Dropdown(
        options=resin_options,
        value=matched_res_name,
        description="Resin Name:", style=style_lbl, layout=layout_w
    )
    w_res_type = widgets.Dropdown(
        options=["CEX", "AEX", "ProA"],
        value=res.get("resin_type", "CEX") if res.get("resin_type", "CEX") in ["CEX", "AEX", "ProA"] else "CEX",
        description="Resin Type:", style=style_lbl, layout=layout_w
    )
    w_res_part = widgets.FloatText(value=res.get("particle_dia_microns", 70.0), description="Particle Dia (µm):", step=1.0, style=style_lbl, layout=layout_w)
    w_res_pori = widgets.FloatText(value=res.get("porosity_intra", 0.9), description="Intra Porosity (e_p):", step=0.01, style=style_lbl, layout=layout_w)

    # Dynamic IEX site boxes (no raw JSON)
    iex_site_rows = []
    iex_sites_box = widgets.VBox()
    btn_add_site = widgets.Button(description="+ Add IEX Site", button_style="info", layout=widgets.Layout(width="140px"))

    def _refresh_iex_sites_ui():
        iex_sites_box.children = tuple(r["hbox"] for r in iex_site_rows)

    def _add_iex_site_row(name="Site", pka=4.6, capacity=0.087, disabled=False):
        w_n = widgets.Text(value=str(name), description="Name:", style={"description_width": "50px"}, layout=widgets.Layout(width="175px"), disabled=disabled)
        w_p = widgets.Text(value=_fmt_num(pka), description="pKa:", style={"description_width": "40px"}, layout=widgets.Layout(width="125px"), disabled=disabled)
        w_c = widgets.Text(value=_fmt_num(capacity), description="Cap (M):", style={"description_width": "60px"}, layout=widgets.Layout(width="155px"), disabled=disabled)
        btn_rm = widgets.Button(description="✕", button_style="danger", layout=widgets.Layout(width="34px"), disabled=disabled)
        row = {"name": w_n, "pka": w_p, "capacity": w_c, "rm": btn_rm}
        row["hbox"] = widgets.HBox([w_n, w_p, w_c, btn_rm])

        def _on_rm(_):
            if len(iex_site_rows) > 1:
                iex_site_rows.remove(row)
                _refresh_iex_sites_ui()
        btn_rm.on_click(_on_rm)
        iex_site_rows.append(row)
        _refresh_iex_sites_ui()

    def _set_iex_sites(sites_list: list[dict], disabled: bool):
        iex_site_rows.clear()
        for s in (sites_list or [{"name": "Site_1", "pka": 4.6, "capacity": 0.087}]):
            _add_iex_site_row(s.get("name", "Site"), s.get("pka", 4.6), s.get("capacity", 0.087), disabled=disabled)

    def _read_iex_sites() -> list[dict]:
        sites = []
        for i, r in enumerate(iex_site_rows, start=1):
            sites.append({
                "name": r["name"].value.strip() or f"Site_{i}",
                "pka": _parse_float(r["pka"].value, f"IEX Site {i} pKa"),
                "capacity": _parse_float(r["capacity"].value, f"IEX Site {i} capacity"),
            })
        return sites

    btn_add_site.on_click(lambda _: _add_iex_site_row(f"Site_{len(iex_site_rows)+1}", 5.0, 0.05, disabled=False))

    # Cache user's custom resin settings so toggling away and back preserves them
    custom_resin_cache = {
        "resin_type": w_res_type.value,
        "particle_dia_microns": w_res_part.value,
        "porosity_intra": w_res_pori.value,
        "sites": copy.deepcopy(res.get("IEX_settings", {}).get("sites", [])),
    }

    def _extract_db_resin_fields(entry: dict) -> dict:
        """Safely read fields from a resin_database.py entry across common key naming variants."""
        r_type = entry.get("resin_type") or entry.get("type") or entry.get("mode")
        p_dia = entry.get("particle_dia_microns")
        if p_dia is None:
            p_dia = entry.get("particle_diameter") or entry.get("dp_um")
        por_i = entry.get("porosity_intra")
        if por_i is None:
            por_i = entry.get("e_p")
        sites = None
        if isinstance(entry.get("IEX_settings"), dict) and "sites" in entry["IEX_settings"]:
            sites = entry["IEX_settings"]["sites"]
        elif "sites" in entry:
            sites = entry["sites"]
        return {"resin_type": r_type, "particle_dia_microns": p_dia, "porosity_intra": por_i, "sites": sites}

    def _apply_resin_selection(selected_name: str, save_prev_custom: bool = False):
        if save_prev_custom:
            try:
                custom_resin_cache["resin_type"] = w_res_type.value
                custom_resin_cache["particle_dia_microns"] = float(w_res_part.value)
                custom_resin_cache["porosity_intra"] = float(w_res_pori.value)
                custom_resin_cache["sites"] = _read_iex_sites()
            except Exception:
                pass

        if selected_name == "Custom" or selected_name not in RESIN_DB:
            w_res_type.value = custom_resin_cache["resin_type"]
            w_res_part.value = custom_resin_cache["particle_dia_microns"]
            w_res_pori.value = custom_resin_cache["porosity_intra"]
            w_res_type.disabled = False
            w_res_part.disabled = False
            w_res_pori.disabled = False
            btn_add_site.disabled = False
            _set_iex_sites(custom_resin_cache["sites"], disabled=False)
        else:
            fields = _extract_db_resin_fields(RESIN_DB[selected_name])
            if fields["resin_type"] in ["CEX", "AEX", "ProA"]:
                w_res_type.value = fields["resin_type"]
            if fields["particle_dia_microns"] is not None:
                w_res_part.value = float(fields["particle_dia_microns"])
            has_por_i = fields["porosity_intra"] is not None
            if has_por_i:
                w_res_pori.value = float(fields["porosity_intra"])

            w_res_type.disabled = True
            w_res_part.disabled = True
            w_res_pori.disabled = has_por_i  # Remains editable as fallback if missing from DB
            btn_add_site.disabled = True
            _set_iex_sites(fields["sites"] or custom_resin_cache["sites"], disabled=True)

    def _on_resin_change(change):
        if change["name"] == "value":
            _apply_resin_selection(change["new"], save_prev_custom=(change["old"] == "Custom"))

    w_res_name.observe(_on_resin_change, names="value")
    _apply_resin_selection(matched_res_name, save_prev_custom=False)

    tab_resin = widgets.VBox([
        widgets.HTML(resin_note_html),
        w_res_name,
        widgets.HTML("<b>Custom Resin Parameters</b> <small>(auto-populated & locked when a database resin is selected)</small>"),
        w_res_type, w_res_part, w_res_pori,
        widgets.HTML("<b>IEX Binding Sites</b>"),
        iex_sites_box,
        btn_add_site,
    ])

    # ==============================================================================
    # 5. Tab 2: Buffers (Auto-expanding Species Dropdown + Conc mM to the Right)
    # ==============================================================================
    buf = copy.deepcopy(cfg.BUFFER_PARAMS)

    DEFAULT_BUFFER_SPECIES = [
        "Acetate", "Citrate", "Phosphate", "Tris", "MES", "MOPS",
        "HEPES", "Histidine", "Bis-Tris", "Glycine", "Formate", "Carbonate"
    ]
    existing_buf_names = [
        s["name"]
        for phase in ("Load", "Elute")
        for s in buf.get(phase, {}).get("buffer_species", [])
        if isinstance(s, dict) and s.get("name")
    ]
    ALL_BUFFER_SPECIES = sorted(set(DEFAULT_BUFFER_SPECIES) | {v.get("full_name", k) for k, v in BUFFER_DB.items()} | set(existing_buf_names))
    BUF_PLACEHOLDER = "-- Select species --"

    def make_dynamic_buffer_list(initial_species: list[dict]):
        rows = []
        container = widgets.VBox()

        def refresh():
            container.children = tuple(r["hbox"] for r in rows)

        def append_row(name: str = BUF_PLACEHOLDER, conc_mM: float = 20.0):
            opts = [BUF_PLACEHOLDER] + ALL_BUFFER_SPECIES
            val = name if name in opts else BUF_PLACEHOLDER
            w_sp = widgets.Dropdown(
                options=opts, value=val,
                description="Species:", style={"description_width": "65px"},
                layout=widgets.Layout(width="250px")
            )
            w_conc = widgets.FloatText(
                value=float(conc_mM) if val != BUF_PLACEHOLDER else 0.0,
                description="Conc (mM):", style={"description_width": "80px"},
                step=5.0, layout=widgets.Layout(width="185px")
            )
            btn_rm = widgets.Button(description="✕", button_style="danger", layout=widgets.Layout(width="34px"))
            row = {"name": w_sp, "conc": w_conc, "rm": btn_rm}
            row["hbox"] = widgets.HBox([w_sp, w_conc, btn_rm])

            def on_sp_change(change):
                if change["name"] == "value":
                    # Auto-spawn a fresh dropdown below whenever the last row gets a species selected
                    if row is rows[-1] and change["new"] != BUF_PLACEHOLDER:
                        if w_conc.value == 0.0:
                            w_conc.value = 20.0
                        append_row(BUF_PLACEHOLDER, 0.0)

            def on_rm(_):
                if row in rows:
                    rows.remove(row)
                    if not rows or rows[-1]["name"].value != BUF_PLACEHOLDER:
                        append_row(BUF_PLACEHOLDER, 0.0)
                    else:
                        refresh()

            w_sp.observe(on_sp_change, names="value")
            btn_rm.on_click(on_rm)
            rows.append(row)
            refresh()

        for sp in initial_species:
            append_row(sp.get("name", BUF_PLACEHOLDER), sp.get("conc_mM", 20.0))
        # Always keep one trailing blank dropdown ready for the next species
        append_row(BUF_PLACEHOLDER, 0.0)

        def read_species() -> list[dict]:
            out = []
            for r in rows:
                sp_name = r["name"].value
                if sp_name != BUF_PLACEHOLDER:
                    out.append({"name": sp_name, "conc_mM": float(r["conc"].value)})
            return out

        return container, read_species

    w_load_ph = widgets.FloatText(value=buf["Load"]["pH"], description="Load pH:", step=0.1, style=style_lbl, layout=layout_w)
    w_load_salt = widgets.FloatText(value=buf["Load"]["salt_mM"], description="Load Salt (mM):", step=5.0, style=style_lbl, layout=layout_w)
    load_sp_box, read_load_species = make_dynamic_buffer_list(buf["Load"].get("buffer_species", []))

    w_elute_ph = widgets.FloatText(value=buf["Elute"]["pH"], description="Elute pH:", step=0.1, style=style_lbl, layout=layout_w)
    w_elute_salt = widgets.FloatText(value=buf["Elute"]["salt_mM"], description="Elute Salt (mM):", step=10.0, style=style_lbl, layout=layout_w)
    elute_sp_box, read_elute_species = make_dynamic_buffer_list(buf["Elute"].get("buffer_species", []))

    tab_buffers = widgets.VBox([
        widgets.HTML("<b>Buffer A — Equilibration / Load / Wash</b>"),
        w_load_ph, w_load_salt,
        widgets.HTML("<small>Select a species from the dropdown to automatically add another row below it.</small>"),
        load_sp_box,
        widgets.HTML("<hr><b>Buffer B — Elution</b>"),
        w_elute_ph, w_elute_salt,
        widgets.HTML("<small>Select a species from the dropdown to automatically add another row below it.</small>"),
        elute_sp_box,
    ])

    # ==============================================================================
    # 6. Tab 3: Protein Properties (Open Text Boxes per Protein Field)
    # ==============================================================================
    prot = copy.deepcopy(cfg.PROTEIN_PARAMS)
    w_prot_bind = widgets.Checkbox(value=bool(prot.get("protein_binding", True)), description="Enable Protein Binding", style=style_lbl)
    w_prot_cf = widgets.Text(value=_fmt_num(prot.get("cf_total", 5.0)), description="Total Feed (mg/mL):", style=style_lbl, layout=layout_w)

    protein_rows = []
    proteins_box = widgets.VBox()
    btn_add_protein = widgets.Button(description="+ Add Protein", button_style="info", layout=widgets.Layout(width="140px"))

    # Forward reference so protein changes can refresh the Isotherm tab labels/lengths
    _on_protein_count_changed = lambda: None

    def _refresh_proteins_ui():
        proteins_box.children = tuple(r["card"] for r in protein_rows)

    def _add_protein_row(sp: dict | None = None, trigger_iso_sync: bool = True):
        idx = len(protein_rows) + 1
        sp = sp or {
            "name": f"Protein {idx}",
            "fraction": 0.0,
            "mw_kDa": 150.0,
            "diffusion_coeff": 3.0e-8,
            "extinction_coeff": 1.42, # (mg/ml)-1 cm-1
            "pka_csv": str(Path(w_pka_dir.value) / "Blank_protein" / "Blank_protein_no_residues.csv"),
        }
        w_name = widgets.Text(value=str(sp.get("name", f"Protein {idx}")), description="Name:", style=style_lbl, layout=layout_w)
        w_frac = widgets.Text(value=_fmt_num(sp.get("fraction", 0.0)), description="Feed Fraction:", style=style_lbl, layout=layout_w)
        w_mw = widgets.Text(value=_fmt_num(sp.get("mw_kDa", 150.0)), description="MW (kDa):", style=style_lbl, layout=layout_w)
        w_diff = widgets.Text(value=_fmt_num(sp.get("diffusion_coeff", 3.0e-8)), description="Diffusion Coeff (cm2/s):", style=style_lbl, layout=layout_w)
        w_ext = widgets.Text(value=_fmt_num(sp.get("extinction_coeff", 1.42)), description="Extinct Coeff ((mg/ml)-1 cm-1):", style=style_lbl, layout=layout_w)
        w_pka = widgets.Text(value=str(sp.get("pka_csv", "")), description="pKa CSV Path:", style=style_lbl, layout=widgets.Layout(width="620px"))
        btn_rm = widgets.Button(description="Remove Protein", button_style="danger", layout=widgets.Layout(width="135px"))

        header = widgets.HBox([widgets.HTML(f"<b>Protein Species #{idx}</b>"), btn_rm])
        card = widgets.VBox(
            [header, w_name, w_frac, w_mw, w_diff, w_ext, w_pka],
            layout=widgets.Layout(border="1px solid #cbd5e0", padding="8px", margin="6px 0")
        )
        row = {"name": w_name, "fraction": w_frac, "mw_kDa": w_mw, "diffusion_coeff": w_diff, "extinction_coeff": w_ext, "pka_csv": w_pka, "card": card}

        def _on_rm(_):
            if len(protein_rows) > 1:
                protein_rows.remove(row)
                _refresh_proteins_ui()
                _on_protein_count_changed()

        btn_rm.on_click(_on_rm)
        w_name.observe(lambda ch: _on_protein_count_changed() if ch["name"] == "value" else None, names="value")
        protein_rows.append(row)
        _refresh_proteins_ui()
        if trigger_iso_sync:
            _on_protein_count_changed()

    for _sp in prot.get("species", []):
        _add_protein_row(_sp, trigger_iso_sync=False)
    if not protein_rows:
        _add_protein_row(trigger_iso_sync=False)

    btn_add_protein.on_click(lambda _: _add_protein_row(None, trigger_iso_sync=True))

    tab_proteins = widgets.VBox([
        widgets.HTML("<b>Protein Properties</b> <small>(scientific notation such as <code>3.0e-8</code> is accepted)</small>"),
        w_prot_bind, w_prot_cf, proteins_box, btn_add_protein
    ])

    # ==============================================================================
    # 7. Tab 4: Dynamic Isotherm Parameter Boxes
    # ==============================================================================
    iso_lib_state = copy.deepcopy(cfg.ISOTHERM_LIBRARY)
    iso_options = list(iso_lib_state.keys())

    # Case-insensitive match for initial ISOTHERM_TYPE (handles 'COLLOIDAL_BRISKOT_pH')
    cur_iso_raw = str(cfg.ISOTHERM_TYPE)
    cur_iso = next((k for k in iso_options if k.lower() == cur_iso_raw.lower()), iso_options[0])

    w_iso_type = widgets.Dropdown(
        options=iso_options, value=cur_iso,
        description="Isotherm Type:", style=style_lbl, layout=layout_w
    )
    iso_params_box = widgets.VBox()
    active_iso_key = [cur_iso]
    active_iso_widgets = {}  # param_name -> ("scalar", w) | ("list1d", [w...]) | ("list2d", [[w...], ...])

    ISO_HINTS = {
        "K_sma": "SMA equilibrium constants",
        "nu": "Characteristic charge",
        "sigma": "Steric shielding factor",
        "k_LDF": "Linear driving force constant (1/s)",
        "K_vec": "pH-dependent K fit vector [4 params/protein]",
        "q_vec": "Max capacity fit vector (mol/L particle)",
        "B_vec": "Colloidal B fit vector [4 params/protein]",
        "qm": "Max adsorption capacity (mol/L particle)",
        "b": "Equilibrium constant",
        "Km": "Characteristic charge parameter",
        "gamma": "Steric factor",
        "beta": "Adsorption energy parameter",
        "a": "Protein radius",
        "phi": "Phase ratio (m^-1)",
        "kappa": "Debye screening parameter (m^-1)",
        "A_s0": "Total accessible resin surface area (1/nm)",
        "A_si": "Protein-accessible resin surface area (1/nm)",
        "T": "Temperature (K)",
        "pH_ref": "Reference pH",
        "log10_Delta_i": "Low-load fitting parameter (unitless)",
        "Delta_i": "Low-load fitting parameter (m^2/C)",
        "Delta_G0i": "Protein adsorption Gibbs energy change",
        "Delta_G0s": "Counterion association Gibbs energy change",
        "nu0": "Characteristic charge at pH=0",
    }

    def _protein_labels() -> list[str]:
        return [r["name"].value.strip() or f"Protein {i+1}" for i, r in enumerate(protein_rows)]

    def _sync_active_iso_to_state():
        key = active_iso_key[0]
        if key not in iso_lib_state or not active_iso_widgets:
            return
        params_out = {}
        for pname, (kind, wref) in active_iso_widgets.items():
            if kind == "scalar":
                params_out[pname] = _parse_float(wref.value, f"{key}.{pname}")
            elif kind == "list1d":
                params_out[pname] = [_parse_float(w.value, f"{key}.{pname}[{i}]") for i, w in enumerate(wref)]
            elif kind == "list2d":
                params_out[pname] = [
                    [_parse_float(w.value, f"{key}.{pname}[{i}][{j}]") for j, w in enumerate(row_ws)]
                    for i, row_ws in enumerate(wref)
                ]
        iso_lib_state[key]["params"] = params_out

    def _pad_or_trim_per_protein(vals: list, n_prot: int) -> list:
        vals = copy.deepcopy(vals)
        if not vals:
            return [0.0] * n_prot
        while len(vals) < n_prot:
            vals.append(copy.deepcopy(vals[-1]))
        return vals[:n_prot]

    def _render_isotherm_widgets(iso_key: str):
        active_iso_widgets.clear()
        p_names = _protein_labels()
        n_prot = len(p_names)
        entry = iso_lib_state[iso_key]
        params = entry["params"]

        children = [widgets.HTML(f"<b>Parameters for <code>{iso_key}</code></b> <small>(model: {entry.get('model', iso_key)})</small>")]

        for pname, pval in params.items():
            hint = ISO_HINTS.get(pname, "")
            hint_html = f" <small style='color:#4a5568;'>— {hint}</small>" if hint else ""

            if isinstance(pval, list) and pval and isinstance(pval[0], list):
                # 2D per-protein vector (e.g. K_vec, q_vec, B_vec)
                rows_vals = _pad_or_trim_per_protein(pval, n_prot)
                children.append(widgets.HTML(f"<b>{pname}</b>{hint_html}"))
                grid_ws = []
                for p_idx, vec in enumerate(rows_vals):
                    row_ws = [
                        widgets.Text(value=_fmt_num(x), layout=widgets.Layout(width="105px"))
                        for x in vec
                    ]
                    grid_ws.append(row_ws)
                    lbl = widgets.HTML(f"<div style='width:120px;'>{p_names[p_idx]}:</div>")
                    children.append(widgets.HBox([lbl] + row_ws))
                active_iso_widgets[pname] = ("list2d", grid_ws)

            elif isinstance(pval, list):
                # 1D per-protein list (e.g. K_sma, nu, sigma, qm)
                vals = _pad_or_trim_per_protein(pval, n_prot)
                children.append(widgets.HTML(f"<b>{pname}</b>{hint_html}"))
                row_ws = []
                for p_idx, x in enumerate(vals):
                    row_ws.append(
                        widgets.Text(
                            value=_fmt_num(x),
                            description=f"{p_names[p_idx]}:",
                            style={"description_width": "85px"},
                            layout=widgets.Layout(width="205px"),
                        )
                    )
                children.append(widgets.HBox(row_ws))
                active_iso_widgets[pname] = ("list1d", row_ws)

            else:
                # Scalar parameter (e.g. k_LDF, phi, T)
                w_s = widgets.Text(
                    value=_fmt_num(pval),
                    description=f"{pname}:",
                    style=style_lbl,
                    layout=widgets.Layout(width="320px"),
                )
                children.append(widgets.HBox([w_s, widgets.HTML(hint_html)]))
                active_iso_widgets[pname] = ("scalar", w_s)

        iso_params_box.children = tuple(children)

    def _on_iso_change(change):
        if change["name"] == "value":
            try:
                _sync_active_iso_to_state()
            except Exception:
                pass
            active_iso_key[0] = change["new"]
            _render_isotherm_widgets(change["new"])

    w_iso_type.observe(_on_iso_change, names="value")

    def _sync_proteins_to_iso():
        try:
            _sync_active_iso_to_state()
        except Exception:
            pass
        _render_isotherm_widgets(active_iso_key[0])

    _on_protein_count_changed = _sync_proteins_to_iso
    _render_isotherm_widgets(cur_iso)

    tab_isotherm = widgets.VBox([
        widgets.HTML("<b>Isotherm Model & Parameters</b>"),
        w_iso_type,
        iso_params_box,
    ])

    # ==============================================================================
    # 8. Tab 5: Operating Strategy (Linear Settings + Step Settings Boxes)
    # ==============================================================================
    op = copy.deepcopy(cfg.OPERATING_PARAMS)
    w_flow = widgets.FloatText(value=op["flow_rate"], description="Flow Rate (mL/min):", step=0.1, style=style_lbl, layout=layout_w)
    w_grad_type = widgets.Dropdown(
        options=["linear", "step"],
        value=op.get("gradient_type", "linear"),
        description="Gradient Type:", style=style_lbl, layout=layout_w
    )
    w_vol_eq = widgets.FloatText(value=op["volumes"]["equilibrate"], description="Equilibrate (CVs):", step=0.5, style=style_lbl, layout=layout_w)
    w_vol_load = widgets.FloatText(value=op["volumes"]["load"], description="Load (CVs):", step=0.5, style=style_lbl, layout=layout_w)
    w_vol_wash = widgets.FloatText(value=op["volumes"]["wash"], description="Wash (CVs):", step=0.5, style=style_lbl, layout=layout_w)

    # Linear settings section
    w_lin_elute = widgets.FloatText(value=op["linear_settings"]["elute"], description="Linear Elute (CVs):", step=1.0, style=style_lbl, layout=layout_w)
    w_lin_hold = widgets.FloatText(value=op["linear_settings"]["hold"], description="Linear Hold (CVs):", step=1.0, style=style_lbl, layout=layout_w)
    linear_section = widgets.VBox([
        widgets.HTML("<b>Linear Gradient Settings</b>"),
        w_lin_elute, w_lin_hold
    ])

    # Dynamic Step settings section
    step_rows = []
    steps_list_box = widgets.VBox()
    btn_add_step = widgets.Button(description="+ Add Step", button_style="info", layout=widgets.Layout(width="120px"))

    def _refresh_steps_ui():
        for idx, r in enumerate(step_rows, start=1):
            r["lbl"].value = f"<b>Step {idx}:</b>"
        steps_list_box.children = tuple(r["hbox"] for r in step_rows)

    def _add_step_row(cv: float = 10.0, ratio: float = 1.0):
        lbl = widgets.HTML(layout=widgets.Layout(width="60px"))
        w_cv = widgets.FloatText(value=float(cv), description="CVs:", style={"description_width": "40px"}, step=1.0, layout=widgets.Layout(width="150px"))
        w_ratio = widgets.FloatText(value=float(ratio), description="Buffer B Ratio (0-1):", style={"description_width": "130px"}, step=0.1, layout=widgets.Layout(width="245px"))
        btn_rm = widgets.Button(description="✕", button_style="danger", layout=widgets.Layout(width="34px"))
        row = {"lbl": lbl, "cv": w_cv, "ratio": w_ratio}
        row["hbox"] = widgets.HBox([lbl, w_cv, w_ratio, btn_rm])

        def _on_rm(_):
            if len(step_rows) > 1:
                step_rows.remove(row)
                _refresh_steps_ui()

        btn_rm.on_click(_on_rm)
        step_rows.append(row)
        _refresh_steps_ui()

    for _st in op.get("step_settings", [{"cv": 10.0, "ratio": 1.0}]):
        _add_step_row(_st.get("cv", 10.0), _st.get("ratio", 1.0))

    btn_add_step.on_click(lambda _: _add_step_row(10.0, 1.0))

    step_section = widgets.VBox([
        widgets.HTML("<b>Step Gradient Settings</b> <small>(ratio = fraction of Buffer B, from 0.0 to 1.0)</small>"),
        steps_list_box,
        btn_add_step,
    ])

    def _toggle_grad_sections(grad_type: str):
        linear_section.layout.display = "flex" if grad_type == "linear" else "none"
        step_section.layout.display = "flex" if grad_type == "step" else "none"

    w_grad_type.observe(lambda ch: _toggle_grad_sections(ch["new"]) if ch["name"] == "value" else None, names="value")
    _toggle_grad_sections(w_grad_type.value)

    tab_operating = widgets.VBox([
        widgets.HTML("<b>Operating Strategy</b>"),
        w_flow, w_grad_type,
        widgets.HTML("<b>Core Phase Volumes</b>"),
        w_vol_eq, w_vol_load, w_vol_wash,
        widgets.HTML("<hr>"),
        linear_section,
        step_section,
    ])

    # ==============================================================================
    # 9. Tab 6: Skid Parameters
    # ==============================================================================
    skd = copy.deepcopy(getattr(cfg, "SKID_PARAMS", {}))
    w_system_dead_volume = widgets.Text(
        value=_fmt_num(skd.get("system_dead_volume", 0.0)),
        description="System Dead Volume (mL):",
        style=style_lbl,
        layout=layout_w,
    )
    w_UV_saturation_limit = widgets.Text(
        value=_fmt_num(skd.get("UV_saturation_limit", 2.5)),
        description="UV Saturation Limit (AU):",
        style=style_lbl,
        layout=layout_w,
    )

    plot_unit_options = ["mg/ml", "AU"]
    raw_plot_units = str(skd.get("protein_plot_units", "mg/ml")).strip()
    matched_plot_units = next(
        (opt for opt in plot_unit_options if opt.lower() == raw_plot_units.lower()),
        "mg/ml",
    )
    w_protein_plot_units = widgets.Dropdown(
        options=plot_unit_options,
        value=matched_plot_units,
        description="Protein Plot Units:",
        style=style_lbl,
        layout=layout_w,
    )

    tab_skid = widgets.VBox([
        widgets.HTML("<b>Skid Parameters</b>"),
        w_system_dead_volume,
        w_UV_saturation_limit,
        w_protein_plot_units,
    ])

    # ==============================================================================
    # 10. Tab 7: Solver Settings
    # ==============================================================================
    slv = copy.deepcopy(cfg.SOLVER_PARAMS)
    w_nrad = widgets.IntText(value=slv["nrad"], description="Radial Grid (nrad):", step=2, style=style_lbl, layout=layout_w)
    w_nax = widgets.IntText(value=slv["nax"], description="Axial Grid (nax):", step=5, style=style_lbl, layout=layout_w)
    w_disc = widgets.Dropdown(
        options=["WENO5", "BFD"], value=slv.get("discretization", "WENO5"),
        description="Discretization:", style=style_lbl, layout=layout_w
    )
    w_rtol = widgets.Text(value=_fmt_num(slv["rtol"]), description="rtol:", style=style_lbl, layout=layout_w)
    w_ion_atol = widgets.Text(value=_fmt_num(slv["ion_atol"]), description="ion_atol (M):", style=style_lbl, layout=layout_w)
    w_prot_atol = widgets.Text(value=_fmt_num(slv["protein_atol"]), description="protein_atol (mg/mL):", style=style_lbl, layout=layout_w)
    w_log_atol = widgets.Text(value=_fmt_num(slv["log_comp_atol"]), description="log_comp_atol:", style=style_lbl, layout=layout_w)
    w_davies = widgets.Dropdown(
        options=["Enabled", "Disabled"], value=slv.get("Davies_eqn", "Enabled"),
        description="Davies Eqn:", style=style_lbl, layout=layout_w
    )
    w_enable_profiling = widgets.Checkbox(
        value=bool(slv.get("enable_profiling", False)),
        description="Enable Profiling (default = off)",
        style=style_lbl,
    )

    tab_solver = widgets.VBox([
        widgets.HTML("<b>Numerical Solver Settings</b>"),
        w_nrad, w_nax, w_disc, w_rtol, w_ion_atol, w_prot_atol, w_log_atol, w_davies, w_enable_profiling
    ])

    # ==============================================================================
    # 11. Assemble Tabs & Save Over chroma_config_auto.py (Preserving Unexposed Keys)
    # ==============================================================================
    tabs = widgets.Tab(children=[
        tab_col, tab_resin, tab_buffers, tab_proteins, tab_isotherm, tab_operating, tab_skid, tab_solver
    ])
    for i, title in enumerate(["Paths & Column", "Resin", "Buffers", "Proteins", "Isotherm", "Operating", "Skid", "Solver"]):
        tabs.set_title(i, title)

    save_btn = widgets.Button(description="Save to chroma_config_auto.py", button_style="success", icon="save", layout=widgets.Layout(width="240px"))
    out_box = widgets.Output()

    STANDARD_TOP_KEYS = [
        "BASE_PKA_DIR", "COLUMN_PARAMS", "RESIN_PARAMS", "BUFFER_PARAMS",
        "PROTEIN_PARAMS", "ISOTHERM_TYPE", "ISOTHERM_LIBRARY",
        "OPERATING_PARAMS", "SKID_PARAMS", "SOLVER_PARAMS",
    ]

    def collect_and_validate():
        if w_col_len.value <= 0 or w_col_dia.value <= 0:
            raise ValueError("Column length and diameter must be > 0.")
        if not (0.0 < w_col_por.value < 1.0):
            raise ValueError("Extra porosity must be between 0 and 1.")
        if w_flow.value <= 0:
            raise ValueError("Flow rate must be > 0.")
        if w_nrad.value < 1 or w_nax.value < 1:
            raise ValueError("nrad and nax must be >= 1.")

        dead_vol = _parse_float(w_system_dead_volume.value, "System Dead Volume (mL)")
        if dead_vol < 0:
            raise ValueError("System dead volume must be >= 0.")
        uv_sat_limit = _parse_float(w_UV_saturation_limit.value, "UV Saturation Limit (AU)")
        if uv_sat_limit <= 0:
            raise ValueError("UV saturation limit must be > 0.")

        _sync_active_iso_to_state()

        prot_species = []
        for i, r in enumerate(protein_rows, start=1):
            prot_species.append({
                "name": r["name"].value.strip() or f"Protein {i}",
                "fraction": _parse_float(r["fraction"].value, f"Protein {i} fraction"),
                "mw_kDa": _parse_float(r["mw_kDa"].value, f"Protein {i} mw_kDa"),
                "diffusion_coeff": _parse_float(r["diffusion_coeff"].value, f"Protein {i} diffusion_coeff"),
                "extinction_coeff": _parse_float(r["extinction_coeff"].value, f"Protein {i} extinction_coeff"),
                "pka_csv": r["pka_csv"].value.strip(),
            })

        step_settings = []
        for i, r in enumerate(step_rows, start=1):
            cv_val = float(r["cv"].value)
            ratio_val = float(r["ratio"].value)
            if cv_val <= 0:
                raise ValueError(f"Step {i} duration (CVs) must be > 0.")
            if not (0.0 <= ratio_val <= 1.0):
                raise ValueError(f"Step {i} Buffer B ratio must be between 0.0 and 1.0.")
            step_settings.append({"cv": cv_val, "ratio": ratio_val})

        gui_updates = {
            "BASE_PKA_DIR": w_pka_dir.value.strip(),
            "COLUMN_PARAMS": {
                "length": float(w_col_len.value),
                "diameter": float(w_col_dia.value),
                "porosity_extra": float(w_col_por.value),
            },
            "RESIN_PARAMS": {
                "resin_name": w_res_name.value,
                "resin_type": w_res_type.value,
                "particle_dia_microns": float(w_res_part.value),
                "porosity_intra": float(w_res_pori.value),
                "IEX_settings": {"sites": _read_iex_sites()},
            },
            "BUFFER_PARAMS": {
                "Load": {
                    "pH": float(w_load_ph.value),
                    "salt_mM": float(w_load_salt.value),
                    "buffer_species": read_load_species(),
                },
                "Elute": {
                    "pH": float(w_elute_ph.value),
                    "salt_mM": float(w_elute_salt.value),
                    "buffer_species": read_elute_species(),
                },
            },
            "PROTEIN_PARAMS": {
                "protein_binding": bool(w_prot_bind.value),
                "cf_total": _parse_float(w_prot_cf.value, "Total Feed (mg/mL)"),
                "species": prot_species,
            },
            "ISOTHERM_TYPE": w_iso_type.value,
            "ISOTHERM_LIBRARY": copy.deepcopy(iso_lib_state),
            "OPERATING_PARAMS": {
                "flow_rate": float(w_flow.value),
                "gradient_type": w_grad_type.value,
                "volumes": {
                    "equilibrate": float(w_vol_eq.value),
                    "load": float(w_vol_load.value),
                    "wash": float(w_vol_wash.value),
                },
                "linear_settings": {
                    "elute": float(w_lin_elute.value),
                    "hold": float(w_lin_hold.value),
                },
                "step_settings": step_settings,
            },
            "SKID_PARAMS": {
                "system_dead_volume": dead_vol,
                "UV_saturation_limit": uv_sat_limit,
                "protein_plot_units": w_protein_plot_units.value,
            },
            "SOLVER_PARAMS": {
                "nrad": int(w_nrad.value),
                "nax": int(w_nax.value),
                "discretization": w_disc.value,
                "rtol": _parse_float(w_rtol.value, "rtol"),
                "ion_atol": _parse_float(w_ion_atol.value, "ion_atol"),
                "protein_atol": _parse_float(w_prot_atol.value, "protein_atol"),
                "log_comp_atol": _parse_float(w_log_atol.value, "log_comp_atol"),
                "Davies_eqn": w_davies.value,
                "enable_profiling": bool(w_enable_profiling.value),
            },
        }

        # Overlay GUI edits onto merged_cfg so unexposed nested/top-level keys from chroma_config.py survive
        return deep_merge(merged_cfg, gui_updates)

    def on_save_clicked(_):
        with out_box:
            clear_output(wait=True)
            try:
                payload = collect_and_validate()
            except Exception as exc:
                print(f"❌ Validation error: {exc}")
                return

            frac_sum = sum(s["fraction"] for s in payload["PROTEIN_PARAMS"]["species"])
            if abs(frac_sum - 1.0) > 1e-3:
                print(f"⚠️ Note: Protein feed fractions currently sum to {frac_sum:.4f} (normally 1.0).")

            # Preserve any brand-new top-level variables added to chroma_config.py
            extra_blocks = [
                f"{k} = {_to_py_literal(payload[k])}"
                for k in payload
                if k not in STANDARD_TOP_KEYS
            ]
            extra_section = (
                "\n# --- Preserved Extra Parameters from chroma_config.py ---\n"
                + "\n\n".join(extra_blocks) + "\n"
            ) if extra_blocks else ""

            lines = [
                '"""',
                "chroma_config_auto.py",
                "---------------------",
                f"Auto-generated via chroma_config_gui.ipynb on {datetime.now().isoformat(timespec='seconds')}.",
                '"""',
                "import os",
                "import numpy as np",
                "",
                f"BASE_PKA_DIR = {repr(payload['BASE_PKA_DIR'])}",
                "",
                f"COLUMN_PARAMS = {_to_py_literal(payload['COLUMN_PARAMS'])}",
                "",
                f"RESIN_PARAMS = {_to_py_literal(payload['RESIN_PARAMS'])}",
                "",
                f"BUFFER_PARAMS = {_to_py_literal(payload['BUFFER_PARAMS'])}",
                "",
                f"PROTEIN_PARAMS = {_to_py_literal(payload['PROTEIN_PARAMS'])}",
                "",
                f"ISOTHERM_TYPE = {repr(payload['ISOTHERM_TYPE'])}",
                "",
                f"ISOTHERM_LIBRARY = {_to_py_literal(payload['ISOTHERM_LIBRARY'])}",
                "",
                "ACTIVE_ISOTHERM_CONFIG = ISOTHERM_LIBRARY[ISOTHERM_TYPE]",
                "",
                f"OPERATING_PARAMS = {_to_py_literal(payload['OPERATING_PARAMS'])}",
                "",
                f"SKID_PARAMS = {_to_py_literal(payload['SKID_PARAMS'])}",
                "",
                f"SOLVER_PARAMS = {_to_py_literal(payload['SOLVER_PARAMS'])}",
            ]
            if extra_section:
                lines.append(extra_section)

            new_content = "\n".join(lines) + "\n"
            AUTO_CONFIG_FILE.write_text(new_content, encoding="utf-8")
            merged_cfg.clear()
            merged_cfg.update(payload)
            print(f"✅ Overwrote {AUTO_CONFIG_FILE} (saved at {datetime.now().strftime('%H:%M:%S')})")

    save_btn.on_click(on_save_clicked)
    print(f"Loaded initial values from: {LOADED_FROM}")
    display(tabs, save_btn, out_box)