# Student Name CNN and Streamlit Project

## Overview

This project contains two parts in `Manvith_gowda_CNN_Streamlit_Project.py`.

- **Part A:** CNN image classification on the MNIST handwritten-digit dataset.
- **Part B:** Student Marks & Grade Calculator built with Streamlit.

The same Python file selects its mode automatically:

- `python` runs the CNN project.
- `streamlit run` runs the web application.

## Part A: CNN on MNIST

### Dataset

- Dataset: MNIST handwritten digits
- Training images: 60,000
- Test images: 10,000
- Image size: 28 x 28 pixels
- Color mode: grayscale
- Pixel range: 0-255 before preprocessing
- Classes: `0, 1, 2, 3, 4, 5, 6, 7, 8, 9`

### Preprocessing

- Pixel values are converted to floating-point tensors.
- Pixel values are scaled from 0-255 to 0-1.
- The image channel dimension is added.
- Labels remain as integer classes from 0 to 9.

### CNN Architecture

The network uses:

1. `Conv2D`: 32 filters, 3 x 3 kernel, ReLU
2. `MaxPooling2D`: 2 x 2
3. `Conv2D`: 64 filters, 3 x 3 kernel, ReLU
4. `MaxPooling2D`: 2 x 2
5. `Flatten`
6. `Dropout`: 0.3
7. Dense layer: 64 units, ReLU
8. Dense output layer: 10 units, softmax

The original implementation uses Adam, sparse categorical cross-entropy, a batch size of 128, 5 epochs, and a 10% validation split.

### Generated Report Figures

When the CNN runs successfully, it saves the following files under `report_figures/`:

1. `01_sample_images.png`
2. `02_model_summary.png`
3. `03_training_curves.png`
4. `04_confusion_matrix.png`
5. `05_correct_predictions.png`
6. `06_incorrect_predictions.png`

### Execution Result

The CNN could not complete in this Windows environment because the native TensorFlow and PyTorch DLLs are blocked by the Windows Application Control policy.

Observed run error:

```text
ImportError: DLL load failed while importing _pywrap_tf2:
An Application Control policy has blocked this file.
```

The PyTorch fallback was also attempted, but its native `_C` DLL was blocked with the same policy error. Therefore, no verified test accuracy, test loss, confusion matrix, or prediction figures could be generated in this environment.

The script remains ready to run on a machine where TensorFlow or PyTorch native libraries are permitted.

## Part B: Student Marks & Grade Calculator

### Inputs

- Student name
- Number of subjects: 1-8
- Subject names
- Maximum marks per subject
- Marks for each subject
- Pass mark percentage

### Outputs

- Total marks
- Percentage
- Grade
- Pass/fail status
- Marks bar chart
- Strongest subject
- Subject needing the most attention

### Grade Scale

| Percentage | Grade | Remark |
|---:|---|---|
| 90-100 | A+ | Outstanding |
| 80-89 | A | Excellent |
| 70-79 | B | Very good |
| 60-69 | C | Good |
| 50-59 | D | Satisfactory |
| 35-49 | E | Needs improvement |
| Below 35 | F | Fail |

### Invalid-Input Handling

The app checks for:

- Empty student name
- Empty subject name
- Duplicate subject names
- Empty marks
- Non-numeric marks
- Marks below zero
- Marks above the allowed maximum

The app reports each validation problem with a visible error message and does not calculate a result until all inputs are valid.

## Streamlit Result

The Streamlit application was started successfully on port `8501` and verified with an HTTP `200` response.

Local URL:

```text
http://localhost:8501
```

The server was stopped after verification.

## Installation

```powershell
python -m pip install numpy matplotlib scikit-learn streamlit
python -m pip install tensorflow
```

If TensorFlow cannot run due to system policy, use PyTorch:

```powershell
python -m pip install torch torchvision
```

## Running the Project

Run CNN training:

```powershell
cd C:\Users\manvi\OneDrive\Desktop\unlox\miniproject6
$env:MPLBACKEND="Agg"
python .\Manvith_gowda_CNN_Streamlit_Project.py
```

Run the Streamlit app:

```powershell
cd C:\Users\manvi\OneDrive\Desktop\unlox\miniproject6
python -m streamlit run .\Manvith_gowda_CNN_Streamlit_Project.py
```

Open `http://localhost:8501` in a browser.

## Project Files

- `Manvith_gowda_CNN_Streamlit_Project.py`: CNN and Streamlit implementation
- `README.md`: setup, behavior, and execution status
- `report_figures/`: CNN training and prediction charts generated on a permitted runtime
