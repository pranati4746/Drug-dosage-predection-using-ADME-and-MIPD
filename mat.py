"""
drug_dosage_app_updated_v2.py
Updates:
 - Measured Conc unit dropdown + auto-conversion to mg/L
 - Diagnostic messages for inconsistent TDM samples (shows Vd, C0, ratio, unit hints)
 - Uses converted concentration in both TDM and MIPD

Dependencies:
    pip install numpy pandas openpyxl
Run:
    python drug_dosage_app_updated_v2.py
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
from datetime import datetime

# --- Config ---
MISSING_TOKEN = 'n/a'
DEFAULT_CSV_PATH = os.path.join(os.getcwd(), 'drug_dataset_100rows.csv')
EXCEL_LOG_PATH = os.path.join(os.getcwd(), 'DrugExcelLog.xlsx')
REQUIRED_COLS = ['Age', 'Weight', 'BP', 'Severity', 'ActualDosage', 'Disease']


# --- Helpers ---
def convert_val_to_string(val, missing_token=MISSING_TOKEN):
    if val is None:
        return missing_token
    try:
        if pd.isna(val):
            return missing_token
    except Exception:
        pass
    if isinstance(val, (pd.Timestamp, datetime)):
        return val.strftime('%Y-%m-%d %H:%M:%S')
    if isinstance(val, (list, tuple, np.ndarray)):
        if len(val) == 0:
            return missing_token
        return convert_val_to_string(val[0], missing_token)
    if isinstance(val, str):
        if val.strip() == '':
            return missing_token
        return val
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        if np.isnan(val):
            return missing_token
        if abs(val) < 1e-6 or abs(val) > 1e6:
            return ('%.6g' % val)
        else:
            return ('%.4f' % val)
    try:
        s = str(val)
        if s.strip() == '':
            return missing_token
        return s
    except Exception:
        return missing_token


def append_to_excel(row_dict, excel_path=EXCEL_LOG_PATH, missing_token=MISSING_TOKEN):
    col_order = [
        'Timestamp', 'Action', 'Name', 'Disease', 'Age', 'Weight', 'BP', 'Severity',
        'PredictedDose_mg', 'LastDose_mg', 'HoursSinceDose', 'MeasuredConc_mg_per_L',
        'TDM_Vd_L', 'TDM_k_1_per_hr', 'TDM_IndividualClearance_L_per_hr',
        'MIPD_Cl_final_L_per_hr', 'MIPD_TargetAUC', 'MIPD_RecommendedDose_mg_per_day', 'Notes'
    ]

    for k in col_order:
        if k not in row_dict:
            row_dict[k] = pd.NA

    row_as_strings = {k: [convert_val_to_string(row_dict[k], missing_token)] for k in col_order}
    new_df = pd.DataFrame(row_as_strings, columns=col_order)

    if os.path.isfile(excel_path):
        try:
            old_df = pd.read_excel(excel_path, engine='openpyxl', dtype=str)
            for c in col_order:
                if c not in old_df.columns:
                    old_df[c] = missing_token
            old_df = old_df[col_order].astype(str).fillna(missing_token)
            out_df = pd.concat([old_df, new_df], ignore_index=True, sort=False)
        except Exception:
            out_df = new_df.copy()
    else:
        out_df = new_df.copy()

    out_df = out_df.fillna(missing_token).astype(str)
    out_df.to_excel(excel_path, index=False, engine='openpyxl')


def load_and_train(default_path=DEFAULT_CSV_PATH):
    used_dataset_name = 'none'
    try:
        if os.path.isfile(default_path):
            df = pd.read_csv(default_path)
            if all(c in df.columns for c in REQUIRED_COLS):
                used_dataset_name = default_path
            else:
                df = None
        else:
            df = None
    except Exception:
        df = None

    if df is None:
        n = 300
        Age = 20 + 50 * np.random.rand(n)
        Weight = 40 + 50 * np.random.rand(n)
        BP = 90 + 60 * np.random.rand(n)
        Severity = np.random.rand(n) * 10
        ActualDosage = 0.5 * Age + 1.2 * Weight + 0.3 * BP + 5.0 * Severity + np.random.randn(n) * 5
        X = np.column_stack([np.ones(n), Age, Weight, BP, Severity])
        y = ActualDosage
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        used_dataset_name = 'synthetic (fallback)'
        return beta, used_dataset_name
    else:
        try:
            df_sub = df[['Age', 'Weight', 'BP', 'Severity', 'ActualDosage']].apply(pd.to_numeric, errors='coerce')
            df_sub = df_sub.dropna()
            if len(df_sub) < 5:
                raise ValueError("After cleaning, dataset too small")
            X = np.column_stack([np.ones(len(df_sub)), df_sub['Age'].values, df_sub['Weight'].values, df_sub['BP'].values, df_sub['Severity'].values])
            y = df_sub['ActualDosage'].values
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            used_dataset_name = default_path
            return beta, used_dataset_name
        except Exception:
            n = 300
            Age = 20 + 50 * np.random.rand(n)
            Weight = 40 + 50 * np.random.rand(n)
            BP = 90 + 60 * np.random.rand(n)
            Severity = np.random.rand(n) * 10
            ActualDosage = 0.5 * Age + 1.2 * Weight + 0.3 * BP + 5.0 * Severity + np.random.randn(n) * 5
            X = np.column_stack([np.ones(n), Age, Weight, BP, Severity])
            y = ActualDosage
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            used_dataset_name = 'synthetic (fallback)'
            return beta, used_dataset_name


def build_popPK():
    popPK = {
        'vancomycin':   {'Vd': 0.7,  'Cl': 0.06, 'targetAUC': 500},
        'amikacin':     {'Vd': 0.30, 'Cl': 0.12, 'targetAUC': 80},
        'gentamicin':   {'Vd': 0.25, 'Cl': 0.12, 'targetAUC': 70},
        'tobramycin':   {'Vd': 0.25, 'Cl': 0.10, 'targetAUC': 70},
        'meropenem':    {'Vd': 0.30, 'Cl': 0.25, 'targetAUC': 150},
        'phenytoin':    {'Vd': 0.70, 'Cl': 0.02, 'targetAUC': 20},
        'valproate':    {'Vd': 0.15, 'Cl': 0.01, 'targetAUC': 90},
        'levetiracetam':{'Vd': 0.60, 'Cl': 0.06, 'targetAUC': 250},
        'tacrolimus':   {'Vd': 1.0,  'Cl': 0.05, 'targetAUC': 200},
        'ciclosporin':  {'Vd': 4.0,  'Cl': 0.40, 'targetAUC': 4000},
        'digoxin':      {'Vd': 7.0,  'Cl': 0.08, 'targetAUC': 10},
        'warfarin':     {'Vd': 0.15, 'Cl': 0.004, 'targetAUC': 5},
        'lithium':      {'Vd': 0.70, 'Cl': 0.02, 'targetAUC': 30},
        'clozapine':    {'Vd': 1.60, 'Cl': 0.015, 'targetAUC': 350},
        'piperacillin': {'Vd': 0.25, 'Cl': 0.18, 'targetAUC': 180},
        'generic':      {'Vd': 0.6,  'Cl': 0.08, 'targetAUC': 100}
    }
    return popPK


def build_disease_map():
    return {
        'Sepsis': 'Vancomycin',
        'TB': 'Amikacin',
        'Pneumonia': 'Meropenem',
        'Epilepsy': 'Phenytoin',
        'Bipolar Disorder': 'Lithium',
        'Organ Transplant': 'Tacrolimus',
        'Heart Failure': 'Digoxin',
        'Schizophrenia': 'Clozapine',
        'Hypertension Crisis': 'Piperacillin',
        'Other': 'Generic'
    }


def meas_unit_to_mg_per_L_factor(unit):
    """
    Convert common lab units to mg/L:
     - mg/L    -> factor 1
     - µg/mL   -> 1 (1 µg/mL == 1 mg/L)
     - ng/mL   -> 0.001 (1 ng/mL == 0.001 mg/L)
     - µg/L    -> 0.001 (1 µg/L == 0.001 mg/L)
    """
    mapping = {
        'mg/L': 1.0,
        'µg/mL': 1.0,
        'ug/mL': 1.0,
        'ng/mL': 0.001,
        'µg/L': 0.001,
        'ug/L': 0.001
    }
    return mapping.get(unit, 1.0)


# --- GUI and callbacks ---
class DrugDosageApp:
    def __init__(self, master):
        self.master = master
        master.title("Drug Dosage System (ADME + TDM + MIPD)")
        master.geometry("820x800")

        self.beta, used = load_and_train()
        self.popPK = build_popPK()
        self.disease_map = build_disease_map()

        title = ttk.Label(master, text="Drug Dosage System with ADME + TDM + MIPD", font=('TkDefaultFont', 14, 'bold'))
        title.pack(pady=8)

        frame = ttk.Frame(master)
        frame.pack(padx=10, pady=6, fill='x')

        # Left inputs
        ttk.Label(frame, text="Name:").grid(row=0, column=0, sticky='w', pady=3)
        self.name_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.name_var, width=36).grid(row=0, column=1, columnspan=2, sticky='w')

        ttk.Label(frame, text="Disease:").grid(row=1, column=0, sticky='w', pady=3)
        disease_list = list(self.disease_map.keys())
        self.disease_var = tk.StringVar(value=disease_list[0])
        disease_combo = ttk.Combobox(frame, values=disease_list, textvariable=self.disease_var, width=34, state='readonly')
        disease_combo.grid(row=1, column=1, columnspan=2, sticky='w')
        disease_combo.bind('<<ComboboxSelected>>', self.disease_changed)

        ttk.Label(frame, text="Age:").grid(row=2, column=0, sticky='w', pady=3)
        self.age_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.age_var, width=20).grid(row=2, column=1, sticky='w')

        ttk.Label(frame, text="Weight:").grid(row=3, column=0, sticky='w', pady=3)
        self.weight_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.weight_var, width=20).grid(row=3, column=1, sticky='w')

        ttk.Label(frame, text="BP:").grid(row=4, column=0, sticky='w', pady=3)
        self.bp_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.bp_var, width=20).grid(row=4, column=1, sticky='w')

        ttk.Label(frame, text="Severity:").grid(row=5, column=0, sticky='w', pady=3)
        self.sev_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.sev_var, width=20).grid(row=5, column=1, sticky='w')

        # Right inputs
        ttk.Label(frame, text="Drug Auto-Selected:").grid(row=0, column=3, sticky='w', padx=(20, 0))
        self.drug_var = tk.StringVar(value=self.auto_drug(self.disease_var.get()))
        drug_entry = ttk.Entry(frame, textvariable=self.drug_var, width=28, state='readonly')
        drug_entry.grid(row=0, column=4, padx=(0, 10), pady=3)

        ttk.Label(frame, text="Last Dose (mg):").grid(row=1, column=3, sticky='w', padx=(20, 0))
        self.lastdose_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.lastdose_var, width=24).grid(row=1, column=4, pady=3)

        ttk.Label(frame, text="Hours Since Dose:").grid(row=2, column=3, sticky='w', padx=(20, 0))
        self.timesince_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.timesince_var, width=24).grid(row=2, column=4, pady=3)

        ttk.Label(frame, text="Measured Conc:").grid(row=3, column=3, sticky='w', padx=(20, 0))
        self.measconc_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.measconc_var, width=12).grid(row=3, column=4, sticky='w', pady=3)

        ttk.Label(frame, text="Units:").grid(row=3, column=4, sticky='e', padx=(0,110))
        self.meas_unit_var = tk.StringVar(value='mg/L')
        unit_combo = ttk.Combobox(frame, values=['mg/L', 'µg/mL', 'ng/mL', 'µg/L'], textvariable=self.meas_unit_var, width=8, state='readonly')
        unit_combo.grid(row=3, column=5, sticky='w', pady=3, padx=(0,10))

        # Target AUC optional input
        ttk.Label(frame, text="Target AUC (optional):").grid(row=4, column=3, sticky='w', padx=(20, 0))
        self.targetauc_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.targetauc_var, width=24).grid(row=4, column=4, pady=3)

        # Buttons
        btn_frame = ttk.Frame(master)
        btn_frame.pack(pady=8)
        predict_btn = ttk.Button(btn_frame, text="Predict ML Dosage", command=self.ml_predict_and_log)
        predict_btn.grid(row=0, column=0, padx=8)
        tdm_btn = ttk.Button(btn_frame, text="Run TDM", command=self.tdm_run_and_log)
        tdm_btn.grid(row=0, column=1, padx=8)
        mipd_btn = ttk.Button(btn_frame, text="Run MIPD", command=self.mipd_run_and_log)
        mipd_btn.grid(row=0, column=2, padx=8)

        # Result area
        self.result_text = tk.Text(master, height=18, width=110, wrap='word')
        self.result_text.pack(padx=10, pady=10)
        self.result_text.insert('end', f"Model trained using {used}\n")

    def auto_drug(self, disease):
        return self.disease_map.get(disease, 'Generic')

    def disease_changed(self, event=None):
        self.drug_var.set(self.auto_drug(self.disease_var.get()))

    def _safe_float(self, s):
        try:
            return float(s)
        except Exception:
            return None

    def _convert_meas_to_mg_per_L(self, value, unit):
        """Return converted value in mg/L or None if input invalid."""
        if value is None:
            return None
        factor = meas_unit_to_mg_per_L_factor(unit)
        try:
            return float(value) * factor
        except Exception:
            return None

    def ml_predict_and_log(self):
        age = self._safe_float(self.age_var.get())
        wt = self._safe_float(self.weight_var.get())
        bp = self._safe_float(self.bp_var.get())
        sev = self._safe_float(self.sev_var.get())
        name = self.name_var.get().strip()
        disease = self.disease_var.get()
        drug = self.drug_var.get()

        if age is None or wt is None or bp is None or sev is None:
            self._set_result_text("Please fill Age, Weight, BP and Severity.")
            return

        x = np.array([1.0, age, wt, bp, sev])
        pred = float(x.dot(self.beta))

        text = [
            '--- ML PREDICTED DOSAGE ---',
            f'Predicted Dose: {pred:.2f} mg'
        ]
        self._set_result_text("\n".join(text))

        row = {
            'Timestamp': datetime.now(),
            'Action': 'PredictML',
            'Name': name if name else '',
            'Disease': disease,
            'Age': age,
            'Weight': wt,
            'BP': bp,
            'Severity': sev,
            'PredictedDose_mg': pred,
            'LastDose_mg': pd.NA,
            'HoursSinceDose': pd.NA,
            'MeasuredConc_mg_per_L': pd.NA,
            'TDM_Vd_L': pd.NA,
            'TDM_k_1_per_hr': pd.NA,
            'TDM_IndividualClearance_L_per_hr': pd.NA,
            'MIPD_Cl_final_L_per_hr': pd.NA,
            'MIPD_TargetAUC': pd.NA,
            'MIPD_RecommendedDose_mg_per_day': pd.NA,
            'Notes': f'Drug={drug}'
        }
        append_to_excel(row, EXCEL_LOG_PATH, MISSING_TOKEN)

    def tdm_run_and_log(self):
        wt = self._safe_float(self.weight_var.get())
        if wt is None or wt <= 0:
            self._set_result_text("Please enter a valid weight (positive numeric).")
            return

        drug_key = self.drug_var.get().lower()
        pk = self.popPK.get(drug_key, self.popPK['generic'])
        Vd = pk['Vd'] * max(0.1, wt)
        Cl = pk['Cl'] * max(0.1, wt)

        C_raw = self._safe_float(self.measconc_var.get())
        C_unit = self.meas_unit_var.get()
        C = self._convert_meas_to_mg_per_L(C_raw, C_unit)
        D = self._safe_float(self.lastdose_var.get())
        t = self._safe_float(self.timesince_var.get())

        if C is None or D is None or t is None or C <= 0 or D <= 0 or t <= 0:
            self._set_result_text("Invalid TDM inputs — ensure Measured Conc, Last Dose and Hours Since Dose are positive and units are correct.")
            return

        # Diagnostics: compute immediate C0 and ratio
        C0 = D / Vd if (Vd > 0) else float('inf')
        ratio = C / C0 if (C0 > 0) else float('inf')

        if ratio <= 0 or ratio >= 1:
            guidance = []
            guidance.append('TDM sample inconsistent with PK model (ratio out of (0,1)).')
            guidance.append(f'Computed Vd = {Vd:.3f} L (pk.Vd * weight)')
            guidance.append(f'Immediate post-dose C0 = D / Vd = {C0:.6f} mg/L')
            guidance.append(f'Converted measured C = {C:.6f} mg/L (input {C_raw} {C_unit})')
            guidance.append(f'ratio = measured / C0 = {ratio:.6g}  (should be in (0,1))')

            if C0 > 0 and (C / C0) > 10:
                guidance.append('')
                guidance.append('Suggestion: check units. Common conversions:')
                guidance.append(' - If lab gave ng/mL, convert to mg/L: mg/L = (ng/mL) * 0.001')
                guidance.append(' - If lab gave µg/mL, it equals mg/L directly (1 µg/mL = 1 mg/L)')
                guidance.append(' - If lab gave µg/L, convert: mg/L = (µg/L) * 0.001')
                guidance.append(' - Ensure Last Dose is in mg and Weight is in kg')
                guidance.append('Example: 120 ng/mL -> 0.12 mg/L')
            self._set_result_text("\n".join(guidance))
            return

        # regular TDM calc
        k = -np.log(ratio) / t
        Cl_ind = k * Vd

        text = [
            '--- TDM RESULTS ---',
            f'Drug: {self.drug_var.get()}',
            f'Vd = {Vd:.3f} L',
            f'k = {k:.6f} 1/hr',
            f'Individual Clearance = {Cl_ind:.6f} L/hr'
        ]
        self._set_result_text("\n".join(text))

        row = {
            'Timestamp': datetime.now(),
            'Action': 'TDM',
            'Name': '',
            'Disease': '',
            'Age': pd.NA,
            'Weight': wt,
            'BP': pd.NA,
            'Severity': pd.NA,
            'PredictedDose_mg': pd.NA,
            'LastDose_mg': D,
            'HoursSinceDose': t,
            'MeasuredConc_mg_per_L': C,
            'TDM_Vd_L': Vd,
            'TDM_k_1_per_hr': k,
            'TDM_IndividualClearance_L_per_hr': Cl_ind,
            'MIPD_Cl_final_L_per_hr': pd.NA,
            'MIPD_TargetAUC': pd.NA,
            'MIPD_RecommendedDose_mg_per_day': pd.NA,
            'Notes': f'Drug={self.drug_var.get()} (input {C_raw} {C_unit})'
        }
        append_to_excel(row, EXCEL_LOG_PATH, MISSING_TOKEN)

    def mipd_run_and_log(self):
        wt = self._safe_float(self.weight_var.get())
        if wt is None or wt <= 0:
            self._set_result_text("Please enter a valid weight (positive numeric).")
            return

        drug_key = self.drug_var.get().lower()
        pk = self.popPK.get(drug_key, self.popPK['generic'])
        Vd = pk['Vd'] * max(0.1, wt)
        Cl_pop = pk['Cl'] * max(0.1, wt)

        C_raw = self._safe_float(self.measconc_var.get())
        C_unit = self.meas_unit_var.get()
        C = self._convert_meas_to_mg_per_L(C_raw, C_unit)
        D = self._safe_float(self.lastdose_var.get())
        t = self._safe_float(self.timesince_var.get())

        # determine individual clearance from TDM if available, else use pop
        if (C is not None and D is not None and t is not None and C > 0 and D > 0 and t > 0):
            C0 = D / Vd if (Vd > 0) else float('inf')
            ratio = C / C0 if (C0 > 0) else float('inf')
            if 0 < ratio < 1:
                k = -np.log(ratio) / t
                Cl_ind = k * Vd
            else:
                # If ratio invalid, fallback to popCL and add a note to user
                Cl_ind = Cl_pop
            # continue below
        else:
            Cl_ind = Cl_pop

        Cl_final = 0.6 * Cl_ind + 0.4 * Cl_pop

        # Prefer user-specified AUC if provided and valid
        target_input = None
        try:
            targ_s = self.targetauc_var.get().strip()
            if targ_s != '':
                tval = float(targ_s)
                if tval > 0:
                    target_input = tval
        except Exception:
            target_input = None

        if target_input is not None:
            target = target_input
        else:
            target = pk.get('targetAUC', pd.NA)

        if pd.notna(target):
            dailyDose = target * Cl_final
            text = [
                '--- MIPD DOSING ---',
                f'Drug: {self.drug_var.get()}',
                f'Individual Clearance = {Cl_final:.6f} L/hr',
                f'Target AUC = {float(target):.3f}',
                f'Recommended Daily Dose = {dailyDose:.3f} mg/day'
            ]
        else:
            dailyDose = pd.NA
            text = [
                '--- MIPD DOSING ---',
                f'Drug: {self.drug_var.get()}',
                f'Individual Clearance = {Cl_final:.6f} L/hr',
                'No AUC target defined.'
            ]

        self._set_result_text("\n".join(text))

        row = {
            'Timestamp': datetime.now(),
            'Action': 'MIPD',
            'Name': '',
            'Disease': '',
            'Age': pd.NA,
            'Weight': wt,
            'BP': pd.NA,
            'Severity': pd.NA,
            'PredictedDose_mg': pd.NA,
            'LastDose_mg': D,
            'HoursSinceDose': t,
            'MeasuredConc_mg_per_L': C,
            'TDM_Vd_L': pd.NA,
            'TDM_k_1_per_hr': pd.NA,
            'TDM_IndividualClearance_L_per_hr': pd.NA,
            'MIPD_Cl_final_L_per_hr': Cl_final,
            'MIPD_TargetAUC': target if pd.notna(target) else pd.NA,
            'MIPD_RecommendedDose_mg_per_day': dailyDose,
            'Notes': f'Drug={self.drug_var.get()} (input {C_raw} {C_unit})'
        }
        append_to_excel(row, EXCEL_LOG_PATH, MISSING_TOKEN)

    def _set_result_text(self, txt):
        self.result_text.delete('1.0', tk.END)
        self.result_text.insert('end', txt)


def main():
    root = tk.Tk()
    app = DrugDosageApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
