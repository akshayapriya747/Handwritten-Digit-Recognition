# Handwritten Digit Recognition (CodeAlpha Task 3)

A beginner-friendly handwritten **digit** recognition project using a Convolutional Neural Network (CNN) and the MNIST dataset. It predicts one digit from 0 to 9 from an uploaded image.

## What is included?
- `train_model.py` — downloads MNIST, trains a small CNN, evaluates it, and saves `digit_cnn.keras`.
- `app.py` — a simple Streamlit web app for uploading a handwritten digit and viewing the prediction.
- `requirements.txt` — Python libraries needed.

## Recommended setup
Use **Python 3.11 (64-bit)** for the smoothest TensorFlow installation. Python 3.10 or 3.12 may also work with a compatible TensorFlow build. Avoid Python 3.13 for this pinned setup.

## Run in VS Code (Windows)

1. Extract the ZIP file.
2. Open VS Code → **File → Open Folder** → select the extracted `Handwritten_Digit_Recognition` folder.
3. Open **Terminal → New Terminal**.
4. Check Python:
   ```bash
   python --version
   ```
   If the version is not 3.10–3.12, install Python 3.11 and select it in VS Code using `Ctrl+Shift+P` → `Python: Select Interpreter`.

5. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```

6. Activate it in PowerShell:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, use Command Prompt terminal and run:
   ```cmd
   .venv\Scripts\activate.bat
   ```
   You should see `(.venv)` at the start of the terminal line.

7. Upgrade pip and install the libraries:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   TensorFlow is a relatively large download, so installation can take a while. Keep the internet connection active.

8. Train the model:
   ```bash
   python train_model.py
   ```
   The first run downloads the MNIST dataset automatically. Training for five epochs may take a few minutes. At the end, you should see a test accuracy and a new `digit_cnn.keras` file.

9. Start the website:
   ```bash
   python -m streamlit run app.py
   ```
   A browser tab should open. If it does not, copy the local address printed in the terminal (usually `http://localhost:8501`) into your browser.

10. Upload a PNG/JPG image containing one handwritten digit and click **Predict digit**.

## Libraries used
- **TensorFlow / Keras** — builds and trains the CNN.
- **NumPy** — handles image arrays and model input.
- **Pillow** — opens and preprocesses uploaded images.
- **Streamlit** — creates the simple web interface.

`pathlib` is part of Python's standard library; it does not need to be installed separately.

## Important notes
- This is a digit recognizer (0–9), matching the MNIST dataset mentioned in the CodeAlpha task sheet. The task sheet also mentions EMNIST for characters and CNNs as the model approach.
- It is designed for a single digit per image, not full words or sentences.
- Predictions depend on handwriting and image quality. Use a large, centered digit with a plain background.
- If the model file is missing, run `python train_model.py` first.
- The first run needs internet access to download MNIST and the Python packages.

## Suggested project explanation
"This project recognizes handwritten digits from 0 to 9 using a Convolutional Neural Network. I trained the CNN on the MNIST dataset, normalized the images, evaluated the model on test data, and built a Streamlit interface where users can upload a handwritten digit and view the predicted class and confidence."

## GitHub upload
Create a repository named `CodeAlpha_HandwrittenCharacterRecognition` as specified in the internship instructions. Upload the project source files. You may leave out `.venv/`, `__pycache__/`, and the generated model file if the repository size is a concern; explain in the README that users can generate the model by running `python train_model.py`.
