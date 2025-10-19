import os

#folder_path = "C:/VsCodes/main_project"  # Change if needed
folder_path = os.path.dirname(os.path.abspath(__file__))  # current folder
exclude_dirs = {"venv", "__pycache__"}  # folders to skip

print("adasyn_adult_income/")
for root, dirs, files in os.walk(folder_path):
    # remove excluded directories in-place so os.walk doesn't go into them
    dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]
    
    for file in files:
        if (file.endswith(".py") or file.endswith(".csv")) and file != "__init__.py":
            relative_path = os.path.relpath(os.path.join(root, file), folder_path)
            print(f"    {relative_path.replace(os.sep, '/')}")