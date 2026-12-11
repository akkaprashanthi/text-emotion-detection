# Text Emotion Detection

A machine learning project that analyzes short text, such as tweets, and predicts its emotional category using a neural network built with TensorFlow/Keras. The repository includes a trained model, the raw dataset, a Jupyter training notebook, and a Streamlit application interface.

## Overview

Emotion detection is a text-classification task that attempts to identify the emotional intent or tone of a message. This project follows a typical NLP workflow:

1. Load labeled text data.
2. Split the data into training, validation, and test sets.
3. Convert text into integer sequences with a Keras tokenizer.
4. Pad sequences so every input has the same length.
5. Train a neural network to predict an emotion class.
6. Save the trained model in `.keras` format.
7. Accept text through a Streamlit interface and display the predicted class.

```mermaid
flowchart LR
    A[Input Tweet] --> B[Tokenizer]
    B --> C[Pad Sequences]
    C --> D[Trained Keras Model]
    D --> E[Emotion Class]
```

## Features

- Text preprocessing with TensorFlow/Keras
- Tweet emotion classification
- Fixed-length sequence padding
- Saved Keras model loading
- Browser-based Streamlit interface
- Reproducible training workflow in Jupyter Notebook

## Repository Structure

| File | Description |
|---|---|
| [`app.py`](app.py) | Streamlit application used to load the model and collect text input. |
| [`app1.py`](app1.py) | Alternate copy of the Streamlit application. |
| [`emotion_model.keras`](emotion_model.keras) | Trained TensorFlow/Keras model. |
| [`emotion_dataset_raw.csv`](emotion_dataset_raw.csv) | Raw emotion dataset used by the project. |
| [`Tweet_Emotion_Recognition (1).ipynb`](Tweet_Emotion_Recognition%20(1).ipynb) | Notebook covering dataset loading, preprocessing, model training, evaluation, and model export. |
| [`.gitignore`](.gitignore) | Files and folders that Git should exclude. |

## Dataset

The notebook identifies the dataset as the Tweet Emotion Dataset published on Hugging Face by `dair-ai/emotion`. It contains short messages with corresponding emotion labels.

A usable text row is typically processed as follows:

- Text is converted into lowercase or otherwise normalized forms, if normalization is included in the notebook workflow.
- The tokenizer assigns integer IDs to words.
- Unknown words are represented by the tokenizer's `<UNK>` token.
- Sequences are padded or truncated to a fixed maximum length of 50 words.

The exact emotion labels and their numeric values are determined by the training code and model. Common labels in the dataset include sadness, joy, love, anger, fear, and surprise.

## Model Workflow

The notebook implements the following stages:

1. Import TensorFlow, the Hugging Face datasets package, pandas, and NumPy.
2. Load the Tweet Emotion dataset.
3. Inspect and prepare the text and label columns.
4. Fit a `Tokenizer` with a vocabulary size of up to 10,000 words.
5. Convert tweets to sequences using `texts_to_sequences`.
6. Pad sequences to a consistent length with `pad_sequences`.
7. Build and compile a TensorFlow/Keras neural network.
8. Train the model using training and validation data.
9. Evaluate the model on test data.
10. Save the trained network to `emotion_model.keras`.

The prediction process reverses only the text preparation stage: input text is tokenized, padded, and passed to the trained model. TensorFlow returns a probability or score for each emotion class, and `argmax` selects the highest-scoring class.

## Requirements

### Software

- Python 3.10 or later
- Internet access when the notebook downloads the Hugging Face dataset
- Optional GPU support for faster model training

### Python packages

The project uses packages such as:

- `tensorflow`
- `streamlit`
- `pandas`
- `numpy`
- `datasets`
- `scikit-learn`
- `matplotlib` or `seaborn` for optional training visualization
- `jupyter` or `notebook` for local notebook execution

## Installation

### 1. Clone the Repository

```powershell
git clone https://github.com/anuragh07/textemotion.git
cd textemotion
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks environment activation, allow it for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 3. Install Dependencies

Install the primary runtime and training packages:

```powershell
python -m pip install tensorflow streamlit pandas numpy datasets scikit-learn matplotlib seaborn jupyter
```

TensorFlow support varies by Python version and operating system. Python 3.10 or 3.11 is a practical starting point on Windows.

## Train or Retrain the Model

Open the notebook in VS Code or Jupyter:

```powershell
jupyter notebook "Tweet_Emotion_Recognition (1).ipynb"
```

Run the cells from top to bottom. Retraining will fit the tokenizer and rebuild the model. After a successful training run, the notebook should save `emotion_model.keras` in the project directory.

## Run the Streamlit App

From the project directory:

```powershell
streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. Open that address in a browser, enter a tweet, and select **Predict Emotion**.

## Runtime Integration Status

Both `app.py` and `app1.py` attempt to load `emotion_model.keras`. However, the application must also include the fitted tokenizer and the `get_sequences` helper used during training. Those objects are not currently persisted or imported in the app files.

For the app to predict text correctly, export the fitted tokenizer in the notebook, for example as `tokenizer.pkl` or `tokenizer.json`, and load it in the Streamlit app. The prediction flow should then perform the same preprocessing used during training:

```python
from tensorflow.keras.preprocessing.sequence import pad_sequences

sequences = tokenizer.texts_to_sequences([tweet])
padded_sequences = pad_sequences(sequences, maxlen=50)
prediction = model.predict(padded_sequences)
emotion_class = int(prediction.argmax(axis=1)[0])
```

The same preprocessing parameters must be used during training and inference. Saving only the model does not preserve the vocabulary or text preprocessing configuration.

## Improving the Project

Possible next steps include:

- Persist and load the trained tokenizer.
- Convert numeric labels into readable emotion names.
- Add input validation and a loading indicator.
- Add model confidence percentages to the interface.
- Store preprocessing metadata alongside the model.
- Add unit tests for preprocessing and prediction.
- Add a `requirements.txt` or `pyproject.toml` for reproducible installs.
- Add evaluation plots and a confusion matrix to the notebook.
- Explore embeddings or transformer-based models for improved accuracy.

## Upload to GitHub

Check the repository status:

```powershell
git status
```

Stage the project files and commit:

```powershell
git add .
git commit -m "Add text emotion detection project"
```

Push to GitHub:

```powershell
git push origin main
```

The `.gitignore` excludes Python caches, virtual environments, Jupyter checkpoints, IDE settings, environment variables, logs, and temporary files. The trained model and raw dataset remain tracked.

## Disclaimer

Emotion predictions are probabilistic and may be inaccurate. They should not be used as a substitute for professional psychological or medical advice.
