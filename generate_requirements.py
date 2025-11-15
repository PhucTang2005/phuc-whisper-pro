print("\n============================")
print("📌 Installed Library Versions")
print("============================")

import importlib.metadata
import pkgutil
import pkg_resources

# ----------------------------------------
# Helper: check pkg version using pkg_resources
# ----------------------------------------
def get_pkg_version(pkg: str):
    try:
        return pkg_resources.get_distribution(pkg).version
    except Exception:
        return None

# ----------------------------------------
# Helper: check if module (local or package) is importable
# ----------------------------------------
def module_exists(name: str):
    return pkgutil.find_loader(name) is not None

modules_to_check = [
    "transformers",
    "pydub",
    "torch",
    "numpy",
    "tqdm",
    "pytube",
    "yt-dlp",
    "requests",
    "google-generativeai",
    "python-dotenv",
    "scipy",
    "torchaudio",
]

# ---------------------------
# 📌 Check pip-installed libs
# ---------------------------
for module in modules_to_check:
    version = get_pkg_version(module)
    if version:
        print(f"{module} == {version}")
    else:
        print(f"{module} -> (not installed as pip package)")

# ---------------------------
# 📌 Check local modules
# ---------------------------
local_modules = ["whisper", "phowhisper"]

for mod in local_modules:
    if module_exists(mod):
        print(f"{mod} -> local module detected")
    else:
        print(f"{mod} -> (not installed as pip package or custom module)")
