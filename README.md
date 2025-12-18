readme_content = """
# RL Parking Project: DDPG vs DDPG+HER

## Structure
- `src/`: Source code for training and evaluation.
- `experiments/`: Logs and saved models.
- `videos/`: Recorded agent performance.

## How to Run
1. Install: `pip install -r requirements.txt`
2. Train: `python src/train.py`
3. Generate Videos: `python src/record_video.py`
4. Plot Results: `python src/evaluate_results.py`
"""

# Dictionary mapping filenames to content
files = {
    "src/train.py": train_py_content,
    "src/record_video.py": record_video_content,
    "src/evaluate_results.py": evaluate_content,
    "requirements.txt": requirements_content,
    "README.md": readme_content,
    "src/__init__.py": "",
    "src/utils/__init__.py": ""
}

def create_project():
    # 1. Create Directories
    print("Creating folder structure...")
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"  Created: {folder}/")

    # 2. Create Files
    print("\nCreating files...")
    for filepath, content in files.items():
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content.strip())
        print(f"  Created: {filepath}")

    print("\n✅ Project setup complete!")
    print("Next step: Run 'pip install -r requirements.txt'")

if __name__ == "__main__":
    create_project()