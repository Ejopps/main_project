import os

folder_path = os.path.dirname(os.path.abspath(__file__))  # current folder
exclude_dirs = {"venv", "__pycache__"}  # folders to skip

print("adasyn_adult_income/")

for root, dirs, files in os.walk(folder_path):
    # Remove excluded directories in-place so os.walk doesn't go into them
    dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]
    level = root.replace(folder_path, "").count(os.sep)

    if level == 0:
        indent = "    "
    else:
        indent = "    " * (level + 1)

    dir_name = os.path.basename(root)
    if level > 0:
        print(f"{'    ' * level}{dir_name}/")

    for file in files:
        if (file.endswith(".py") or file.endswith(".csv")) and file != "__init__.py":
            print(f"{indent}{file}")
