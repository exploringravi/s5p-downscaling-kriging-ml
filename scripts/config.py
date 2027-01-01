"""Settings. Edit the first two lines, or set the environment variables."""
import os

PROJECT = os.environ.get("EE_PROJECT", "your-earth-engine-project")   # Earth Engine Cloud project
USER = os.environ.get("EE_ASSET_ROOT", "users/your-name/")            # asset folder, with trailing slash

CITIES = ["Limassol", "Perugia", "Aachen"]
BOUNDARIES = {                          # boundary asset of each city, under USER
    "Limassol": "Limassol",             # Limassol municipality
    "Perugia": "Perugia",               # Comune di Perugia
    "Aachen": "AachenStadt",            # Stadt Aachen
}
DRIVE_FOLDER = "S5P_downscaling"        # Google Drive folder for the exports
CHANGE_YEARS = []                       # extra map years for s5p_pipeline.py, not used in the paper
