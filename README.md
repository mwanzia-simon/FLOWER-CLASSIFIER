# Flower Classifier

![Wildflower field banner](assets/flower-banner.jpg)

A wide wildflower-field photo by [Levan Badzgaradze](https://unsplash.com/@levanbadzgaradze), sourced from [Unsplash](https://unsplash.com/photos/yellow-flower-field-under-blue-sky-during-daytime-xoeljsx5CD4).

A TensorFlow/Keras image classification project that trains a convolutional neural network (CNN) to recognize five types of flowers:

- Daisy
- Dandelion
- Rose
- Sunflower
- Tulip

The dataset was obtained from Kaggle. It contains 2,746 JPEG images organized by class in the `dataset/` directory. A trained model is included at `models/flower_classifier_model.keras`, and five sample images are available in `samples/`.

## Project Overview

The project has two scripts:

- `train.py` loads and splits the dataset, builds and trains a CNN, and saves the trained model.
- `predict.py` loads the saved model and predicts the flower category for `samples/test_image_01.jpg`.

The current saved model predicted the first sample as **daisy** with **99.43%** confidence. Confidence can vary if the model is retrained or TensorFlow runtime behavior differs.

## Dataset

The dataset is a supervised image dataset: each folder name is used as the class label.

| Class | Image count |
|---|---:|
| Daisy | 501 |
| Dandelion | 646 |
| Rose | 497 |
| Sunflower | 495 |
| Tulip | 607 |
| **Total** | **2,746** |

```text
dataset/
├── daisy/
├── dandelion/
├── rose/
├── sunflower/
└── tulip/
```

Images are not normalized manually before training. TensorFlow's `Rescaling(1./255)` layer scales pixel values from the original `0–255` range to `0–1` inside the model.

### Dataset split

The training script creates training and validation datasets from the same directory:

- Validation: 20%
- Training: 80%
- Random seed: `123`
- Batch size: `16`
- Target image size: `128 × 128`

The split and loading use:

```python
keras.utils.image_dataset_from_directory(...)
```

TensorFlow infers class names alphabetically: `daisy`, `dandelion`, `rose`, `sunflower`, and `tulip`.

## Folder Structure

```text
FLOWER-CLASSIFIER/
├── dataset/
│   ├── daisy/
│   ├── dandelion/
│   ├── rose/
│   ├── sunflower/
│   └── tulip/
├── models/
│   └── flower_classifier_model.keras
├── samples/
│   ├── test_image_01.jpg
│   ├── test_image_02.jpg
│   ├── test_image_03.jpg
│   ├── test_image_04.jpg
│   └── test_image_05.jpg
├── venv/
├── predict.py
├── train.py
├── requirements.txt
└── README.md
```

`venv/` is the local Python virtual environment and is not required to run the project on a different machine.

## Model Architecture

The model in `train.py` is a sequential CNN:

| Stage | Configuration |
|---|---|
| Input | RGB image with shape `(128, 128, 3)` |
| Normalization | `Rescaling(1./255)` |
| Convolution 1 | 32 filters, `3 × 3`, ReLU |
| Pooling 1 | `MaxPooling2D` |
| Convolution 2 | 64 filters, `3 × 3`, ReLU |
| Pooling 2 | `MaxPooling2D` |
| Flatten | Converts feature maps to a vector |
| Dense 1 | 128 units, ReLU |
| Output | 5 units, Softmax |

### Training configuration

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Metric | Accuracy |
| Epochs | 10 |
| Batch size | 16 |
| Image size | `128 × 128` |

The output Softmax vector contains five probabilities. The class with the largest probability is selected as the prediction.

## Environment

The project environment used for testing is:

- OS: Windows
- Python: 3.13.7
- TensorFlow: 2.22.0
- Keras: 3.16.0
- NumPy: 2.5.5

The project includes a local virtual environment and a frozen `requirements.txt`. TensorFlow package availability can depend on Python version and operating system. For a new environment, use a supported combination of Python and TensorFlow.

## Installation

Run all commands from the project root:

```powershell
cd C:\Users\dell\Desktop\CODING\PYTHON\PROJECTS\FLOWER-CLASSIFIER

py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, enable it for the current user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then activate the environment again:

```powershell
.\venv\Scripts\Activate.ps1
```

The existing environment can also be used directly:

```powershell
.\venv\Scripts\python.exe --version
.\venv\Scripts\python.exe train.py
```

## Training the Model

Ensure the dataset remains in class-specific folders, then run:

```powershell
python train.py
```

During training, TensorFlow prints:

1. The training and validation dataset counts.
2. The discovered class names.
3. Epoch loss and accuracy results.
4. Validation loss and accuracy results.

The script saves the trained model to:

```text
models/flower_classifier_model.keras
```

Training overwrite behavior is not implemented. Running `train.py` replaces the existing model file after training completes.

## Running Inference

The current prediction script uses `samples/test_image_01.jpg`:

```powershell
python predict.py
```

Example output:

```text
Predicted flower: daisy
Confidence: 99.43%
```

To predict one of the other included samples, edit this line in `predict.py`:

```python
image_path = "samples/test_image_01.jpg"
```

For example:

```python
image_path = "samples/test_image_03.jpg"
```

## How Prediction Works

`predict.py` performs these steps:

1. Loads `models/flower_classifier_model.keras`.
2. Uses a fixed class-name list in dataset-alphabetical order.
3. Loads the selected image and resizes it to `128 × 128`.
4. Converts the image to a NumPy array.
5. Adds a batch dimension, producing shape `(1, 128, 128, 3)`.
6. Runs the model and receives a probability for each class.
7. Uses `argmax` to select the highest-probability class.
8. Converts the selected probability to a percentage.

The fixed class list must match the class order learned during training. For the current dataset, the order is:

```python
["daisy", "dandelion", "rose", "sunflower", "tulip"]
```

## Adding a Custom Image

You can add a custom flower image to the `samples/` directory and change `image_path` in `predict.py`:

```python
image_path = "samples/my_flower.jpg"
```

Requirements for a custom image:

- The file must contain an RGB-compatible image.
- The script resizes it to `128 × 128`.
- It should contain a flower visually similar to the training classes.
- TensorFlow can reject or fail to decode unsupported or corrupted image formats.

## Limitations and Considerations

- The script does not provide command-line arguments for image paths or model paths.
- Class-name order is fixed in `predict.py`, although training discovers names dynamically.
- The model has no data augmentation.
- There are no rotation, zoom, flip, color, or brightness transformations.
- The dataset is not exposed as separate train, validation, and test folders.
- Validation data is used without an independent test set.
- Training metrics are not saved or plotted.
- The script does not create a confusion matrix or per-class report.
- No dropout or regularization layer is present.
- The model may misclassify visually similar flower species or backgrounds.

## Suggested Improvements

- Add data augmentation to reduce overfitting.
- Add a separate test dataset.
- Train for more epochs and use early stopping.
- Save training history and plot accuracy/loss curves.
- Generate a confusion matrix and a classification report.
- Use transfer learning with a pre-trained model.
- Replace the fixed prediction path and class list with command-line arguments.
- Automatically derive class names from `train.py` or save them alongside the model.
- Add `main()` functions and input validation.
- Add automated tests for data loading and prediction shapes.

## Rebuilding and Restoring the Environment

The checked-in `requirements.txt` is a package freeze and may include platform-specific transitive dependencies. For a smaller cross-platform setup, a fresh environment can install the main project dependencies explicitly:

```powershell
python -m pip install tensorflow numpy pillow
```

Version compatibility should be validated when TensorFlow is upgraded or when the project is moved to another Python version.