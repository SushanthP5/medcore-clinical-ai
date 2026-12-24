import sqlite3
import pandas as pd
import numpy as np

BODY_PART_KEYWORDS = {
    "Nervous System": ["headache", "dizz", "numb", "tingl", "seizure", "memory", "confus", "tremor", "faint", "vertigo", "paresthesia", "speech", "slur", "coma", "paralysis"],
    "Skin": ["skin", "rash", "itch", "redness", "dry", "lesion", "ulcer", "blister", "acne", "sweat", "jaundice", "yellow", "bruis", "nail", "hair", "peel", "wart", "hive"],
    "ENT": ["throat", "hear", "ear", "nasal", "nose", "sinus", "tonsil", "voice", "hoarse", "smell", "sneez", "tinnitus", "congestion"],
    "Eyes": ["eye", "vision", "blind", "watery", "pupil", "eyelid", "blur", "photophobia", "diplopia"],
    "Cardiac Muscle": ["chest", "heart", "palpitation", "breath", "dyspnea", "arrhythmia", "angina", "pulse"],
    "Stomach": ["stomach", "abdom", "nausea", "vomit", "diarrhea", "constipat", "bloat", "heartburn", "acid", "bowel", "stool", "appetite", "liver", "gastric", "indigestion"],
    "Spine": ["spine", "lower_back", "lumbar", "sciatica", "vertebra"],
    "Back Muscles": ["back_pain", "upper_back", "back_muscle"],
    "Neck": ["neck", "cervical"],
    "Head": ["head", "face", "facial", "jaw", "tooth", "gum", "mouth", "tongue", "lip", "scalp"],
    "Bones": ["bone", "joint", "fracture", "arthritis", "osteo", "swell"],
    "Muscles": ["muscle", "weakness", "stiff", "cramp", "spasm", "fatigue", "ache", "pain", "fever", "chill"],
    "Hip": ["hip", "pelvi", "groin"],
    "Thighs": ["thigh", "femur", "hamstring"],
    "Calves": ["calf", "calves", "leg", "ankle", "foot", "feet", "toe", "knee"],
    "Biceps": ["bicep", "arm", "elbow", "shoulder", "wrist", "hand", "finger"],
    "Triceps": ["tricep"],
    "Traps": ["trap", "trapezius"],
    "Obliques": ["oblique", "flank", "side_pain"]
}

PHYSICAL_KEYWORDS = ["fracture", "strain", "sprain", "injury", "burn", "trauma", "dislocation", "tear", "spasm", "concussion", "wound", "bite", "sting"]

def infer_body_part(symptom_name):
    s = symptom_name.lower()
    for part, keywords in BODY_PART_KEYWORDS.items():
        if any(k in s for k in keywords):
            return part
    return "General / Systemic"

def infer_cause_type(disease_name):
    d = disease_name.lower()
    return "Physical" if any(k in d for k in PHYSICAL_KEYWORDS) else "Disease"

def run_massive_etl():
    print("[1/4] Loading massive_clinical_data.csv...")
    df = pd.read_csv("massive_clinical_data.csv")
    
    target_candidates = [c for c in df.columns if c.lower() in ["diseases", "disease", "prognosis", "label"]]
    target_col = target_candidates[0] if target_candidates else df.columns[0]
    
    df = df.rename(columns={target_col: "disease"})
    df["disease"] = df["disease"].astype(str).str.strip()

    class_counts = df["disease"].value_counts()
    valid_classes = class_counts[class_counts >= 15].index
    df = df[df["disease"].isin(valid_classes)].reset_index(drop=True)

    feature_cols = [c for c in df.columns if c != "disease"]
    X = (df[feature_cols].fillna(0) > 0).astype(np.uint8)
    clean_df = pd.concat([X, df[["disease"]]], axis=1)

    print(f"[2/4] Dataset Ready: {len(clean_df):,} records | {clean_df['disease'].nunique()} conditions | {len(feature_cols)} symptoms.")
    clean_df.to_pickle("processed_massive_data.pkl")

    print("[3/4] Building SQLite 'medical_db.sqlite'...")
    conn = sqlite3.connect("medical_db.sqlite")
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS cause_symptom")
    cur.execute("DROP TABLE IF EXISTS symptoms")
    cur.execute("DROP TABLE IF EXISTS causes")
    cur.execute("DROP TABLE IF EXISTS body_parts")

    cur.execute("CREATE TABLE body_parts (part_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL)")
    cur.execute("CREATE TABLE symptoms (symptom_id INTEGER PRIMARY KEY AUTOINCREMENT, code_name TEXT UNIQUE NOT NULL, description TEXT NOT NULL, part_id INTEGER)")
    cur.execute("CREATE TABLE causes (cause_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, type TEXT, description TEXT)")
    cur.execute("CREATE TABLE cause_symptom (cause_id INTEGER, symptom_id INTEGER, prevalence REAL, PRIMARY KEY (cause_id, symptom_id))")

    all_parts = list(BODY_PART_KEYWORDS.keys()) + ["General / Systemic"]
    cur.executemany("INSERT INTO body_parts (name) VALUES (?)", [(p,) for p in all_parts])

    cur.execute("SELECT name, part_id FROM body_parts")
    part_map = dict(cur.fetchall())

    sym_rows = [(col, col.replace("_", " ").strip().capitalize(), part_map[infer_body_part(col)]) for col in feature_cols]
    cur.executemany("INSERT INTO symptoms (code_name, description, part_id) VALUES (?, ?, ?)", sym_rows)

    unique_diseases = sorted(clean_df["disease"].unique())
    cause_rows = [
        (d, infer_cause_type(d), f"{d} ({infer_cause_type(d)}): Clinical condition identified through multi-symptom probabilistic modeling. Consult a specialist for confirmatory diagnostic workup.")
        for d in unique_diseases
    ]
    cur.executemany("INSERT INTO causes (name, type, description) VALUES (?, ?, ?)", cause_rows)

    print("[4/4] Computing symptom-prevalence graph...")
    cur.execute("SELECT code_name, symptom_id FROM symptoms")
    sym_id_map = dict(cur.fetchall())
    cur.execute("SELECT name, cause_id FROM causes")
    cause_id_map = dict(cur.fetchall())

    prevalence_df = clean_df.groupby("disease")[feature_cols].mean()
    graph_edges = []
    for disease_name, row in prevalence_df.iterrows():
        c_id = cause_id_map[disease_name]
        top_syms = row[row >= 0.15]
        for sym_code, prob in top_syms.items():
            graph_edges.append((c_id, sym_id_map[sym_code], round(float(prob), 3)))

    cur.executemany("INSERT INTO cause_symptom (cause_id, symptom_id, prevalence) VALUES (?, ?, ?)", graph_edges)
    conn.commit()
    conn.close()
    print(f"[SUCCESS] SQLite 'medical_db.sqlite' built with {len(unique_diseases)} causes, {len(feature_cols)} symptoms, and {len(graph_edges):,} edges!")

if __name__ == "__main__":
    run_massive_etl()
