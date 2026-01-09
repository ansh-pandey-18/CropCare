"""
Disease Solution Recommendations System (Complete for PlantVillage)

- Full default database covering the 38 PlantVillage classes (detailed entries).
- Robust loading and saving of JSON file.
- Exact, case-insensitive, fuzzy, and partial matching.
- Management API: add/update/remove/list/export/import.
- Backwards-compatible methods: get_solution(class_name) and print_solution(class_name).
- CLI helper at bottom for quick checks.
"""

from __future__ import annotations
import json
import os
import difflib
from pathlib import Path
from typing import Dict, Any, List, Optional


class DiseaseSolutionProvider:
    """
    Provides structured solutions for detected plant diseases.
    Use:
        provider = DiseaseSolutionProvider("disease_solutions.json")
        info = provider.get_solution("Tomato___Late_blight")
        provider.print_solution("Tomato___Late_blight")
    """

    def __init__(self, solutions_file: str = "disease_solutions.json", auto_save: bool = True, fuzzy_cutoff: float = 0.75):
        self.solutions_path = Path(solutions_file)
        self.auto_save = auto_save
        self.fuzzy_cutoff = fuzzy_cutoff
        self.solutions: Dict[str, Dict[str, Any]] = self._load_or_create()

    # -----------------------------
    # Loading / saving
    # -----------------------------
    def _load_or_create(self) -> Dict[str, Dict[str, Any]]:
        """Load JSON if exists and valid; otherwise create default DB and save."""
        if self.solutions_path.exists():
            try:
                with open(self.solutions_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict) and data:
                        return data
                    print(f"⚠️ Warning: {self.solutions_path} is empty or invalid. Rebuilding default DB.")
            except Exception as e:
                print(f"⚠️ Warning: Failed to read {self.solutions_path}: {e}. Rebuilding default DB.")
        default = self._default_db()
        try:
            self._save(default)
        except Exception as e:
            print(f"⚠️ Warning: Could not save default DB to {self.solutions_path}: {e}")
        return default

    def _save(self, data: Dict[str, Dict[str, Any]]):
        """Write JSON data to file path."""
        parent = self.solutions_path.parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        with open(self.solutions_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def save(self):
        """Save current in-memory DB to disk."""
        self._save(self.solutions)

    # -----------------------------
    # Lookup & matching
    # -----------------------------
    def get_solution(self, class_name: str) -> Dict[str, Any]:
        """
        Return structured solution for class_name.
        Matching priority:
          1) exact key
          2) case-insensitive exact
          3) fuzzy (difflib)
          4) substring partial match
          5) generic fallback built from class_name
        """
        if not class_name:
            return self._generic("Unknown", "Unknown")

        # 1) exact
        if class_name in self.solutions:
            return self.solutions[class_name]

        # 2) case-insensitive exact
        lower_map = {k.lower(): k for k in self.solutions}
        if class_name.lower() in lower_map:
            return self.solutions[lower_map[class_name.lower()]]

        # 3) fuzzy
        matches = difflib.get_close_matches(class_name, list(self.solutions.keys()), n=1, cutoff=self.fuzzy_cutoff)
        if matches:
            return self.solutions[matches[0]]

        # 4) partial substring search
        for key, val in self.solutions.items():
            if class_name.lower() in key.lower() or key.lower() in class_name.lower():
                return val

        # 5) fallback generic
        return self._generic_from_class(class_name)

    # -----------------------------
    # Pretty printing
    # -----------------------------
    def print_solution(self, class_name):
        """Print formatted solution information"""
        solution = self.get_solution(class_name)
        
        if not solution:
            print(f"No solution found for: {class_name}")
            return
        
        print("\n" + "="*70)
        print(f"🧾 DISEASE INFORMATION: {solution['disease_name']}")
        print(f"🌿 CROP: {solution['crop']}")
        print(f"⚠️ SEVERITY: {solution['severity']}")
        print("="*70)

        print("\n📋 SYMPTOMS:")
        for symptom in solution['symptoms']:
            print(f"  • {symptom}")

        print("\n🔍 CAUSES:")
        for cause in solution['causes']:
            print(f"  • {cause}")

        print("\n🛡️ PREVENTION MEASURES:")
        for prevention in solution['prevention']:
            print(f"  • {prevention}")

        print("\n💊 TREATMENT OPTIONS:")
        for treatment in solution['treatment']:
            print(f"  • {treatment}")
        print("="*70 + "\n")


    # -----------------------------
    # Management helpers
    # -----------------------------
    def add_solution(self, class_name: str, entry: Dict[str, Any], overwrite: bool = False):
        if not class_name:
            raise ValueError("class_name must be non-empty")
        if class_name in self.solutions and not overwrite:
            raise ValueError(f"Entry '{class_name}' exists. Use overwrite=True to replace.")
        self.solutions[class_name] = entry
        if self.auto_save:
            self.save()

    def update_solution(self, class_name: str, patch: Dict[str, Any]):
        if class_name in self.solutions:
            self.solutions[class_name].update(patch)
        else:
            self.solutions[class_name] = patch
        if self.auto_save:
            self.save()

    def remove_solution(self, class_name: str) -> bool:
        if class_name in self.solutions:
            del self.solutions[class_name]
            if self.auto_save:
                self.save()
            return True
        return False

    def list_classes(self) -> List[str]:
        return sorted(self.solutions.keys())

    def export_json(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.solutions, f, indent=2, ensure_ascii=False)

    def import_json(self, path: str, overwrite: bool = False):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Imported JSON must be dict mapping class -> entry")
        if overwrite:
            self.solutions = data
        else:
            self.solutions.update(data)
        if self.auto_save:
            self.save()

    # -----------------------------
    # Generic fallback generator
    # -----------------------------
    def _generic_from_class(self, class_name: str) -> Dict[str, Any]:
        parts = class_name.split("___")
        crop = parts[0].replace("_", " ").title() if parts else "Crop"
        disease = parts[1].replace("_", " ").title() if len(parts) > 1 else "Disease"
        return self._generic(crop, disease)

    def _generic(self, crop: str, disease: str) -> Dict[str, Any]:
        return {
            "disease_name": disease,
            "crop": crop,
            "symptoms": ["Symptoms vary depending on disease and severity."],
            "causes": ["Pathogen (fungus/bacteria/virus) or environmental stress."],
            "prevention": [
                "Use certified disease-free planting material.",
                "Rotate crops with non-hosts.",
                "Maintain proper spacing and airflow.",
                "Sanitize tools and remove infected debris.",
                "Monitor regularly and act early."
            ],
            "treatment": [
                "Isolate infected plants when possible.",
                "Remove severely affected tissue and dispose safely.",
                "Apply appropriate chemical or organic control as advised locally.",
                "Consult agricultural extension for diagnosis."
            ],
            "severity": "Unknown"
        }

    # -----------------------------
    # The full default database for PlantVillage (38 classes)
    # -----------------------------
    def _default_db(self) -> Dict[str, Dict[str, Any]]:
        """
        Full curated entries. Each key matches the PlantVillage class naming convention.
        (38 classes covered)
        """
        return {
            # --- Apple ---
            "Apple___Apple_scab": {
                "disease_name": "Apple Scab",
                "crop": "Apple",
                "symptoms": [
                    "Olive-green or brown spots on leaves",
                    "Velvety lesions that may coalesce",
                    "Premature leaf drop and fruit scarring"
                ],
                "causes": ["Venturia inaequalis (fungus)", "Warm, wet spring weather"],
                "prevention": [
                    "Plant resistant cultivars",
                    "Prune for air circulation",
                    "Remove fallen leaves",
                    "Apply protective fungicides in early season"
                ],
                "treatment": [
                    "Apply recommended fungicides (e.g., captan, myclobutanil)",
                    "Remove and destroy infected leaves and fruit"
                ],
                "severity": "Moderate"
            },
            "Apple___Black_rot": {
                "disease_name": "Apple Black Rot",
                "crop": "Apple",
                "symptoms": ["Circular brown spots with concentric rings", "Black fruit rot", "Cankers on branches"],
                "causes": ["Botryosphaeria obtusa (fungus)", "Infection through wounds"],
                "prevention": ["Prune dead wood", "Sanitize tools", "Avoid overhead irrigation"],
                "treatment": ["Prune/remove infected parts", "Fungicidal sprays as recommended"],
                "severity": "Moderate"
            },
            "Apple___Cedar_apple_rust": {
                "disease_name": "Cedar Apple Rust",
                "crop": "Apple",
                "symptoms": ["Yellow-orange spots on leaves", "Galls on junipers (alternate host)"],
                "causes": ["Gymnosporangium species (fungus)", "Requires juniper apple life cycle"],
                "prevention": ["Avoid nearby junipers", "Use resistant cultivars", "Apply protective fungicides"],
                "treatment": ["Remove galls from junipers", "Fungicide sprays during susceptibility period"],
                "severity": "Moderate"
            },
            "Apple___healthy": {
                "disease_name": "Healthy",
                "crop": "Apple",
                "symptoms": ["No visible disease symptoms"],
                "causes": ["N/A"],
                "prevention": ["Maintain good cultural practices"],
                "treatment": ["No treatment required"],
                "severity": "None"
            },

            # --- Blueberry ---
            "Blueberry___healthy": {
                "disease_name": "Healthy",
                "crop": "Blueberry",
                "symptoms": ["No visible disease symptoms"],
                "causes": ["N/A"],
                "prevention": ["Good practices, monitoring"],
                "treatment": ["No treatment"],
                "severity": "None"
            },

            # --- Cherry ---
            "Cherry___Powdery_mildew": {
                "disease_name": "Powdery Mildew",
                "crop": "Cherry",
                "symptoms": ["White powdery growth on leaves and stems", "Distorted leaves"],
                "causes": ["Erysiphales fungi", "Warm dry days with cool nights"],
                "prevention": ["Good air circulation", "Resistant varieties", "Sanitation"],
                "treatment": ["Sulfur or fungicide applications", "Remove infected tissue"],
                "severity": "Moderate"
            },
            "Cherry___healthy": {
                "disease_name": "Healthy",
                "crop": "Cherry",
                "symptoms": ["No visible disease"],
                "causes": ["N/A"],
                "prevention": ["Standard care"],
                "treatment": ["None"],
                "severity": "None"
            },

            # --- Corn (maize) ---
            "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
                "disease_name": "Gray Leaf Spot (Cercospora)",
                "crop": "Corn (Maize)",
                "symptoms": ["Rectangular tan/gray lesions stretching between veins", "Leaf blighting with age"],
                "causes": ["Cercospora spp. fungus", "Warm, humid conditions and residue-borne inoculum"],
                "prevention": ["Crop rotation", "Residue management", "Resistant hybrids"],
                "treatment": ["Fungicide sprays when required", "Improve drainage and airflow"],
                "severity": "Moderate"
            },
            "Corn_(maize)___Common_rust": {
                "disease_name": "Common Rust",
                "crop": "Corn (Maize)",
                "symptoms": ["Small reddish-brown pustules on both leaf surfaces", "Yellowing between lesions"],
                "causes": ["Puccinia sorghi (rust fungus)", "Cool, moist weather"],
                "prevention": ["Resistant hybrids", "Crop rotation"],
                "treatment": ["Fungicides for severe outbreaks", "Good cultural practices"],
                "severity": "Moderate"
            },
            "Corn_(maize)___Northern_Leaf_Blight": {
                "disease_name": "Northern Leaf Blight",
                "crop": "Corn (Maize)",
                "symptoms": ["Long cigar-shaped tan lesions", "Leaves may wither under heavy infection"],
                "causes": ["Exserohilum turcicum (fungus)", "Cool, wet conditions"],
                "prevention": ["Resistant hybrids", "Crop rotation", "Tillage to bury residue"],
                "treatment": ["Fungicide sprays if warranted", "Residue management"],
                "severity": "High"
            },
            "Corn_(maize)___healthy": {
                "disease_name": "Healthy",
                "crop": "Corn (Maize)",
                "symptoms": ["No visible disease"],
                "causes": ["N/A"],
                "prevention": ["Maintain crop health"],
                "treatment": ["None"],
                "severity": "None"
            },

            # --- Grape ---
            "Grape___Black_rot": {
                "disease_name": "Grape Black Rot",
                "crop": "Grape",
                "symptoms": ["Round brown leaf spots, black fruit mummies", "Circular lesions on berries"],
                "causes": ["Guignardia bidwellii (fungus)", "Warm, wet conditions"],
                "prevention": ["Resistant cultivars", "Prune for airflow", "Sanitation"],
                "treatment": ["Mancozeb/captan sprays", "Remove infected fruit and canes"],
                "severity": "High"
            },
            "Grape___Black_measles": {
                "disease_name": "Black Measles (Anthracnose-like)",
                "crop": "Grape",
                "symptoms": ["Dark spots on fruit and leaves", "Berries may shrivel"],
                "causes": ["Fungal pathogens/physiological stress", "Wet conditions"],
                "prevention": ["Good canopy management", "Sanitation"],
                "treatment": ["Fungicides where appropriate", "Remove damaged tissue"],
                "severity": "Moderate"
            },
            "Grape___Leaf_blight": {
                "disease_name": "Leaf Blight",
                "crop": "Grape",
                "symptoms": ["Brown/necrotic lesions on leaves", "Premature defoliation in severe cases"],
                "causes": ["Bacterial or fungal pathogens (varies)"],
                "prevention": ["Canopy management", "Resistant cultivars"],
                "treatment": ["Appropriate fungicide or bactericide", "Remove infected material"],
                "severity": "Moderate"
            },
            "Grape___healthy": {
                "disease_name": "Healthy",
                "crop": "Grape",
                "symptoms": ["No visible disease"],
                "causes": ["N/A"],
                "prevention": ["Standard vineyard practices"],
                "treatment": ["None"],
                "severity": "None"
            },

            # --- Orange (Citrus) ---
            "Orange___Haunglongbing_(Citrus_greening)": {
                "disease_name": "Huanglongbing (Citrus Greening)",
                "crop": "Orange (Citrus)",
                "symptoms": ["Yellowing of leaves (asymmetric), twig dieback", "Misshapen, bitter fruits"],
                "causes": ["Bacterium (Candidatus Liberibacter) transmitted by psyllids"],
                "prevention": ["Use disease-free stock", "Control psyllid vectors", "Quarantine measures"],
                "treatment": ["No cure; remove infected trees and control vectors"],
                "severity": "Very High"
            },

            # --- Peach ---
            "Peach___Bacterial_spot": {
                "disease_name": "Bacterial Spot",
                "crop": "Peach",
                "symptoms": ["Small water-soaked spots on leaves and fruit", "Fruit scarring"],
                "causes": ["Xanthomonas species", "Warm, wet weather"],
                "prevention": ["Use clean nursery stock", "Avoid overhead irrigation", "Sanitation"],
                "treatment": ["Copper-based bactericides", "Remove infected fruit/foliage"],
                "severity": "Moderate"
            },
            "Peach___healthy": {
                "disease_name": "Healthy",
                "crop": "Peach",
                "symptoms": ["No visible disease"],
                "causes": ["N/A"],
                "prevention": ["Standard care"],
                "treatment": ["None"],
                "severity": "None"
            },

            # --- Pepper (bell) ---
            "Pepper__bell___Bacterial_spot": {
                "disease_name": "Bacterial Spot",
                "crop": "Bell Pepper",
                "symptoms": ["Water-soaked spots on leaves and fruit, brown lesions", "Fruit blemishes"],
                "causes": ["Xanthomonas spp.", "Warm, moist conditions"],
                "prevention": ["Use disease-free seeds", "Avoid overhead irrigation", "Rotate crops"],
                "treatment": ["Copper bactericides", "Remove infected debris"],
                "severity": "Moderate"
            },
            "Pepper__bell___healthy": {
                "disease_name": "Healthy",
                "crop": "Bell Pepper",
                "symptoms": ["No disease symptoms"],
                "causes": ["N/A"],
                "prevention": ["Good cultural practices"],
                "treatment": ["None"],
                "severity": "None"
            },

            # --- Potato ---
            "Potato___Early_blight": {
                "disease_name": "Early Blight",
                "crop": "Potato",
                "symptoms": ["Dark brown concentric lesions on leaves", "Yellowing and defoliation"],
                "causes": ["Alternaria solani (fungus)", "Warm, humid conditions"],
                "prevention": ["Crop rotation", "Certified seed", "Balanced fertilization"],
                "treatment": ["Fungicides (chlorothalonil, mancozeb)", "Remove infected leaves"],
                "severity": "Moderate to High"
            },
            "Potato___healthy": {
                "disease_name": "Healthy",
                "crop": "Potato",
                "symptoms": ["No visible disease"],
                "causes": ["N/A"],
                "prevention": ["Good practices"],
                "treatment": ["None"],
                "severity": "None"
            },
            "Potato___Late_blight": {
                "disease_name": "Late Blight",
                "crop": "Potato",
                "symptoms": ["Water-soaked lesions, white sporulation underside", "Brown tuber rot"],
                "causes": ["Phytophthora infestans (oomycete)", "Cool wet conditions"],
                "prevention": ["Resistant varieties", "Avoid overhead irrigation", "Crop rotation"],
                "treatment": ["Immediate fungicide application (mancozeb, chlorothalonil)", "Destroy infected plants"],
                "severity": "Very High"
            },

            # --- Raspberry / Soybean / Squash / Strawberry ---
            "Raspberry___healthy": {
                "disease_name": "Healthy",
                "crop": "Raspberry",
                "symptoms": ["No visible disease"],
                "causes": ["N/A"],
                "prevention": ["Good practices"],
                "treatment": ["None"],
                "severity": "None"
            },
            "Soybean___healthy": {
                "disease_name": "Healthy",
                "crop": "Soybean",
                "symptoms": ["No visible disease"],
                "causes": ["N/A"],
                "prevention": ["Good practices"],
                "treatment": ["None"],
                "severity": "None"
            },
            "Squash___Powdery_mildew": {
                "disease_name": "Powdery Mildew",
                "crop": "Squash",
                "symptoms": ["White powdery spots on leaves and stems", "Leaf distortion and decreased vigor"],
                "causes": ["Erysiphales fungi", "Warm, humid nights and dry days"],
                "prevention": ["Good spacing and airflow", "Resistant varieties", "Sanitation"],
                "treatment": ["Sulfur or specific fungicides", "Remove heavily infected tissue"],
                "severity": "Moderate"
            },
            "Strawberry___healthy": {
                "disease_name": "Healthy",
                "crop": "Strawberry",
                "symptoms": ["No visible disease"],
                "causes": ["N/A"],
                "prevention": ["Good practices"],
                "treatment": ["None"],
                "severity": "None"
            },
            "Strawberry___Leaf_scorch": {
                "disease_name": "Leaf Scorch",
                "crop": "Strawberry",
                "symptoms": ["Small brown lesions on leaf edges", "Leaf drying under severe infection"],
                "causes": ["Fungal pathogens or environmental stress"],
                "prevention": ["Avoid overhead irrigation", "Sanitation", "Resistant varieties if available"],
                "treatment": ["Fungicide application", "Remove infected leaves"],
                "severity": "Moderate"
            },

            # --- Tomato (many entries) ---
            "Tomato___Bacterial_spot": {
                "disease_name": "Bacterial Spot",
                "crop": "Tomato",
                "symptoms": ["Small water-soaked spots on leaves and fruit", "Angular brown lesions"],
                "causes": ["Xanthomonas spp.", "Warm, wet conditions"],
                "prevention": ["Use disease-free seeds", "Avoid overhead irrigation", "Sanitation"],
                "treatment": ["Copper bactericides", "Remove infected plant parts"],
                "severity": "Moderate to High"
            },
            "Tomato___Early_blight": {
                "disease_name": "Early Blight",
                "crop": "Tomato",
                "symptoms": ["Dark brown spots with concentric rings on older leaves", "Yellowing lower canopy"],
                "causes": ["Alternaria solani", "Crop stress and moist conditions"],
                "prevention": ["Crop rotation", "Mulch, remove debris", "Resistant varieties"],
                "treatment": ["Fungicides (chlorothalonil, mancozeb)", "Remove infected foliage"],
                "severity": "Moderate"
            },
            "Tomato___Late_blight": {
                "disease_name": "Late Blight",
                "crop": "Tomato",
                "symptoms": ["Water-soaked lesions, white sporulation underside", "Rapid collapse and fruit rot"],
                "causes": ["Phytophthora infestans (oomycete)", "Cool, wet weather"],
                "prevention": ["Resistant varieties", "Avoid overhead irrigation", "Remove volunteer plants"],
                "treatment": ["Immediate fungicide application", "Remove/destroy infected plants"],
                "severity": "Very High"
            },
            "Tomato___Leaf_Mold": {
                "disease_name": "Leaf Mold",
                "crop": "Tomato",
                "symptoms": ["Yellow spots above, olive-green to brown fuzzy mold below", "Leaf curling"],
                "causes": ["Passalora fulva (fungus)", "High humidity and poor airflow"],
                "prevention": ["Improve ventilation", "Reduce humidity", "Resistant varieties"],
                "treatment": ["Fungicide application", "Remove infected leaves"],
                "severity": "Moderate"
            },
            "Tomato___Septoria_leaf_spot": {
                "disease_name": "Septoria Leaf Spot",
                "crop": "Tomato",
                "symptoms": ["Small circular spots with dark centers", "Yellow halos then defoliation"],
                "causes": ["Septoria lycopersici (fungus)", "Wet conditions"],
                "prevention": ["Sanitation", "Crop rotation", "Avoid overhead irrigation"],
                "treatment": ["Fungicides", "Remove infected leaves"],
                "severity": "Moderate"
            },
            "Tomato___Two_spotted_spider_mites": {
                "disease_name": "Two-spotted Spider Mites",
                "crop": "Tomato",
                "symptoms": ["Yellow stippling on leaves, fine webbing", "Leaf bronzing and drop"],
                "causes": ["Tetranychus urticae (mite)", "Hot, dry, dusty conditions"],
                "prevention": ["Maintain humidity, monitor regularly, encourage predators"],
                "treatment": ["Miticides (abamectin), insecticidal soaps, predatory mites"],
                "severity": "Moderate"
            },
            "Tomato___Target_Spot": {
                "disease_name": "Target Spot",
                "crop": "Tomato",
                "symptoms": ["Round brown spots with concentric rings", "Leaf drop under severe infection"],
                "causes": ["Corynespora cassiicola (fungus)", "Warm, humid conditions"],
                "prevention": ["Crop rotation", "Sanitation", "Resistant selections if available"],
                "treatment": ["Fungicides (azoxystrobin, chlorothalonil)", "Remove infected tissue"],
                "severity": "Moderate"
            },
            "Tomato___Mosaic_Virus": {
                "disease_name": "Mosaic Virus",
                "crop": "Tomato",
                "symptoms": ["Mottled or mosaic leaf patterns, stunted growth", "Deformed fruits"],
                "causes": ["Plant viruses (e.g., Tobacco mosaic virus) transmitted mechanically or by vectors"],
                "prevention": ["Use virus-free seed, control insect vectors, sanitation"],
                "treatment": ["No cure; remove infected plants, control vectors"],
                "severity": "High"
            },
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
                "disease_name": "Tomato Yellow Leaf Curl Virus (TYLCV)",
                "crop": "Tomato",
                "symptoms": ["Severe leaf curling, yellowing and stunting", "Reduced fruit set"],
                "causes": ["Virus transmitted by whiteflies (Bemisia tabaci)"],
                "prevention": ["Use resistant varieties, control whiteflies, reflective mulches"],
                "treatment": ["No effective cure; remove infected plants and manage vectors"],
                "severity": "Very High"
            },
            "Tomato___healthy": {
                "disease_name": "Healthy",
                "crop": "Tomato",
                "symptoms": ["No disease symptoms; normal growth"],
                "causes": ["N/A"],
                "prevention": ["Maintain good cultural practices"],
                "treatment": ["None"],
                "severity": "None"
            },
        }

# -----------------------------
# CLI quick-check
# -----------------------------
if __name__ == "__main__":
    import sys
    provider = DiseaseSolutionProvider()
    if len(sys.argv) <= 1:
        print("DiseaseSolutionProvider loaded.")
        print("Usage: python disease_solutions.py <class_name> [<class_name> ...]")
        print("\nSample classes (first 20):")
        for k in provider.list_classes()[:20]:
            print("  -", k)
        sys.exit(0)

    for arg in sys.argv[1:]:
        print(f"\n>>> {arg}")
        provider.print_solution(arg)
