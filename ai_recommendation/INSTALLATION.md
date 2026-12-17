# Installation Instructions for PASA AI Recommendation System

## Prerequisites

The AI recommendation component requires Python 3.8 or higher.

### Check if Python is installed

```powershell
python --version
```

If Python is not installed, download and install it from:
- https://www.python.org/downloads/
- During installation, check "Add Python to PATH"

### Install Python on Windows

1. Download Python 3.8+ from https://www.python.org/downloads/
2. Run the installer
3. **Important:** Check "Add Python to PATH" during installation
4. Verify installation:
   ```powershell
   python --version
   ```

## Installation Steps

1. Navigate to the ai_recommendation directory:
   ```powershell
   cd c:\Users\HP\OneDrive\Desktop\PROJECTS\PASA-AI\ai_recommendation
   ```

2. Install required dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Verify installation:
   ```powershell
   python -c "import sklearn; import numpy; print('Dependencies installed successfully')"
   ```

## Running the Demo

After installation, run the demonstration:

```powershell
cd c:\Users\HP\OneDrive\Desktop\PROJECTS\PASA-AI\ai_recommendation
python demo.py
```

## Running the Evaluation

To run the evaluation metrics:

```powershell
cd c:\Users\HP\OneDrive\Desktop\PROJECTS\PASA-AI\ai_recommendation
python evaluation.py
```

## Troubleshooting

### "python is not recognized"
- Python is not in your PATH. Reinstall Python with "Add Python to PATH" checked, or add it manually.

### "pip is not recognized"
- Ensure Python is installed with pip included (default in Python 3.4+)
- Try: `python -m pip install -r requirements.txt`

### ModuleNotFoundError
- Ensure you're in the ai_recommendation directory when running scripts
- Install dependencies: `pip install -r requirements.txt`

## Dependencies

- scikit-learn >= 1.3.0 (TF-IDF vectorization, cosine similarity)
- numpy >= 1.24.0 (Numerical operations)
- nltk >= 3.8.0 (Text processing, optional)
- pandas >= 2.0.0 (Data handling, optional)
