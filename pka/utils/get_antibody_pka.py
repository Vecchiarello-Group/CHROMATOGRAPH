
import os
import pandas as pd

def process_antibody_fab_fc_csvs(pka_results, job_name):

    fab_dfs = []
    fc_dfs = []
    fab_c_terminal_position = None  # offset for Fc renumbering

    # =============================
    # Process each fragment
    # =============================
    for fragment, fragment_data in pka_results.items():
        for query, csv_path in fragment_data.items():
            print(f"\n🔧 Processing {fragment} CSV for {query}")
            df = pd.read_csv(csv_path)

            # -----------------------------
            # FAB processing
            # -----------------------------
            if fragment == "Fab":
                # Step 1: B → A
                df_fab1 = df.copy()
                df_fab1["Chain"] = df_fab1["Chain"].replace({"A": "H"})
                df_fab1["Chain"] = df_fab1["Chain"].replace({"B": "L"})
                # Step 2–3: duplicate and relabel
                df_fab2 = df_fab1.copy()
                df_fab2["Chain"] = df_fab2["Chain"].replace({
                    "H": "V",
                    "L": "M"
                })

                # Step 4: merge
                df_final_fab = pd.concat([df_fab1, df_fab2], ignore_index=True)

                # Step 5: remove C- in chains C or D
                df_final_fab = df_final_fab[
                    ~(
                        (df_final_fab["Residue"] == "C-") &
                        (df_final_fab["Chain"].isin(["H", "V"]))
                    )
                ]

                # 🔑 Get Fab C-terminal position (only once)
                if fab_c_terminal_position is None:
                    c_terminal_rows = df[df["Residue"] == "C-"]
                    if c_terminal_rows.empty:
                        raise ValueError("No C-terminal (C-) residue found in Fab CSV")

                    fab_c_terminal_position = int(
                        c_terminal_rows.iloc[0]["Position"]
                    )

                df_final_fab["Fragment"] = "Fab"
                fab_dfs.append(df_final_fab)

            # -----------------------------
            # HINGE_FC processing
            # -----------------------------
            elif fragment == "Hinge_Fc":
                if fab_c_terminal_position is None:
                    raise ValueError("Fab must be processed before Hinge_Fc")

                df_final_fc = df.copy()

                # A → H, B → V
                df_final_fc["Chain"] = df_final_fc["Chain"].replace({
                    "A": "H",
                    "B": "V"
                })

                # Remove N+
                df_final_fc = df_final_fc[
                    df_final_fc["Residue"] != "N+"
                ]

                # 🔢 Renumber positions using Fab C-terminal
                df_final_fc["Position"] = (
                    df_final_fc["Position"] + fab_c_terminal_position
                )

                df_final_fc["Fragment"] = "Hinge_Fc"
                fc_dfs.append(df_final_fc)

            else:
                raise ValueError(f"Unknown fragment type: {fragment}")

    # =============================
    # Merge Fab + Hinge_Fc
    # =============================
    if not fab_dfs or not fc_dfs:
        raise ValueError("Both Fab and Hinge_Fc results are required")

    antibody_df = pd.concat(fab_dfs + fc_dfs, ignore_index=True)


    # =============================
    # Check exact duplicate rows (all columns)
    # =============================
    dup_all = antibody_df[antibody_df.duplicated(keep=False)]

    if not dup_all.empty:
        print("\n⚠️ Duplicate rows detected (ALL columns):")
        print(dup_all.sort_values(list(antibody_df.columns)))

        print("\nCount of exact duplicate rows:", dup_all.shape[0])
    else:
        print("\n✅ No exact duplicate rows found (all columns).")
    
    # =============================
    # Save final antibody CSV
    # =============================
    out_dir = f"results/protein_pka_analysis/{job_name}"
    os.makedirs(out_dir, exist_ok=True)

    out_csv = os.path.join(out_dir, f"{job_name}_pka_exposed_residues.csv")
    antibody_df.to_csv(out_csv, index=False)

    print(f"\n💾 Final antibody CSV saved at:\n{out_csv}")

    return out_csv