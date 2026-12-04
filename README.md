# Machine Learning

Machine Learning exercises, organized in challenges that share a single dataset folder:

- `01-kNN&SVM`: multiclass classification on PenDigits with a PCA-SVC pipeline;
- `02-PetClassification`: cat vs dog image classification with HOG features and a multi-resolution SVC ensemble;
- `03-Regression`: next-hour power forecasting for a photovoltaic plant with an ensemble of tree-based regressors;
- `04-Clustering`: speaker recognition from MFCCs with one Gaussian Mixture Model per speaker;
- `05-NeuralNetworks`: spoken digit recognition from MFCCs with an ensemble of MLPs (TensorFlow / Keras);
- `06-CNN`: identification of 12 individual dogs and cats with a fine-tuned MobileNet V1 (TensorFlow / Keras).

## Structure

```
ML-Challenges/
├── DBs/                      # datasets shared by all challenges
│   ├── PenDigits/            # 01-kNN&SVM
│   ├── CaniGatti_ML18/       # 02-PetClassification
│   ├── CaniGatti_ML18_Es8_2020/  # 06-CNN
│   ├── SolarPark/            # 03-Regression
│   └── AudioDigits_ML26_27/  # 04-Clustering, 05-NeuralNetworks
├── NN-Name/                  # one folder per challenge
│   ├── README.md             # task description and constraints
│   ├── src/
│   │   └── main.ipynb        # full solution, helpers included
│   └── *.txt                 # generated predictions (ignored by git)
├── requirements.txt
└── LICENSE
```

Each challenge is a single self-contained notebook in `src/`: it reads the data from `../../DBs/` and writes the predictions to the challenge folder, outside `src/`.

## Requirements

- macOS or Linux;
- Python 3.9, or a version compatible with the dependencies pinned in `requirements.txt`;
- `pip`.

## Creating and activating the `.venv`

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## GPU (optional)

`requirements.txt` installs TensorFlow for the CPU, which works everywhere (Intel, AMD and Apple Silicon processors). To train on a GPU, install the plugin of its vendor in the same `.venv`:

| Hardware | System | Package |
| --- | --- | --- |
| Apple Silicon, AMD GPU on a Mac | macOS | `tensorflow-metal` |
| NVIDIA | Linux, Windows with WSL2 | `tensorflow[and-cuda]` |
| AMD | Linux | `tensorflow-rocm` (from AMD's ROCm repository) |
| Intel GPU | Linux | `intel-extension-for-tensorflow[xpu]` |

Each plugin supports only some TensorFlow versions: check that it is compatible with the one in `requirements.txt` before installing it. The `06-CNN` notebook uses the accelerator automatically if TensorFlow sees one, otherwise the CPU (`device = 'cpu'` in its `Setup` cell forces the CPU). With the same seed, CPU and GPU give slightly different results.

Use `deactivate` to leave the virtual environment; to activate it again, run `source .venv/bin/activate` from the root.

## VS Code setup

1. Open the repository folder in VS Code.
2. Run `Python: Select Interpreter` from the Command Palette (`Cmd+Shift+P`).
3. Choose `./.venv/bin/python`.
4. For the notebooks, select the same interpreter as the kernel in the top-right corner.

If the kernel does not show up, run with the environment active:

```bash
python -m ipykernel install --user \
	--name machine-learning-venv \
	--display-name "Python (Machine Learning .venv)"
```

## Running the challenges

Open `NN-Name/src/main.ipynb` in VS Code with the `.venv` kernel and run all cells in order. To use Jupyter in the browser instead, install it in the environment (`python -m pip install notebook`) and run `jupyter notebook` from the root.

Paths are relative to the notebook's `src/` folder, which is the default working directory in both VS Code and Jupyter. The outputs are written to the challenge folder:

| Challenge | Output |
| --- | --- |
| `01-kNN&SVM` | `Es3Predictions.txt` |
| `02-PetClassification` | `Es4Predictions.txt` |
| `03-Regression` | `Es5Predictions.txt` |
| `04-Clustering` | `Es6Predictions.txt` |
| `05-NeuralNetworks` | `Es7Predictions.txt` |
| `06-CNN` | `Es8Predictions.txt` |

All notebooks share the same structure: `Setup` (imports and configuration), `Helper Functions`, `Data Loading`, `Model`, `Model Evaluation` (cross-validation) and `Prediction and Export`. `06-CNN` adds an `Error Analysis` section (confusion matrix, misclassified images, Grad-CAM) before the export.

In `02-PetClassification` the first run is slower, because the loaded and resized images are cached in `02-PetClassification/Experiments/`.

## Ignored files

- predictions (`*.txt` outside `DBs/`);
- joblib caches and model checkpoints (`Experiments/`, `*.keras`, `*.h5`);
- submission archives (`*.zip`);
- the virtual environment (`.venv/`) and system/editor files.

## Quick environment check

```bash
python -c "import numpy, pandas, sklearn, skimage, matplotlib, joblib, tensorflow; print('Environment ready')"
```
