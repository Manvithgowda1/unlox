"""
CNN Image Classification (MNIST) + Streamlit Application
=========================================================
Part A : CNN on MNIST handwritten digits  -> run with:  python StudentName_CNN_Streamlit_Project.py
Part B : Streamlit "Student Marks & Grade Calculator" -> run with:  streamlit run StudentName_CNN_Streamlit_Project.py

Install once:  pip install tensorflow streamlit matplotlib numpy scikit-learn

The same file does both jobs: when Streamlit runs it, the app (Part B) is shown;
when Python runs it normally, the CNN (Part A) is trained and evaluated.
Charts for the PDF report are saved in the folder "report_figures".
"""

import os
import numpy as np

# =============================================================================
# PART A - CNN IMAGE CLASSIFICATION (MNIST)
# =============================================================================
FIG_DIR = "report_figures"
CLASS_NAMES = [str(i) for i in range(10)]   # digits 0-9
EPOCHS = 5
BATCH_SIZE = 128
SEED = 42


def save_fig(plt, name):
    """Save the current figure for the PDF report and display it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.show()


def run_cnn_project():
    # Imports are inside the function so the Streamlit app starts fast.
    import matplotlib.pyplot as plt
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    os.makedirs(FIG_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # ---- Step 1: Understand the data ---------------------------------------
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    train_full = datasets.MNIST(root=".", train=True, download=True,
                                transform=transform)
    test_dataset = datasets.MNIST(root=".", train=False, download=True,
                                  transform=transform)
    x_train = train_full.data.numpy()
    y_train = train_full.targets.numpy()
    x_test = test_dataset.data.numpy()
    y_test = test_dataset.targets.numpy()
    print("=" * 60)
    print("STEP 1: DATASET DESCRIPTION")
    print("Training images:", x_train.shape, "| Training labels:", y_train.shape)
    print("Test images    :", x_test.shape, "| Test labels    :", y_test.shape)
    print("Image size: 28 x 28 pixels, grayscale (1 channel), pixel values 0-255")
    print("Classes (10):", CLASS_NAMES)
    print("Samples per class (train):", np.bincount(y_train).tolist())

    # Sample images for the report
    plt.figure(figsize=(10, 4))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i], cmap="gray")
        plt.title(f"Label: {y_train[i]}")
        plt.axis("off")
    plt.suptitle("Sample MNIST Training Images")
    save_fig(plt, "01_sample_images.png")

    # ---- Step 2: Preprocess ------------------------------------------------
    # ToTensor scales pixels from 0-255 to 0-1 and adds a channel dimension.
    train_tensor_shape = (len(train_full), *train_full[0][0].shape)
    test_tensor_shape = (len(test_dataset), *test_dataset[0][0].shape)
    print("\nSTEP 2: PREPROCESSING DONE ->",
          train_tensor_shape, test_tensor_shape)

    # ---- Step 3: Build and train the CNN -----------------------------------
    class MNISTCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(64 * 5 * 5, 64),
                nn.ReLU(),
                nn.Linear(64, 10),
            )

        def forward(self, x):
            x = self.features(x)
            return self.classifier(x)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MNISTCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())

    print("\nSTEP 3: MODEL SUMMARY")
    print(model)

    plt.figure(figsize=(9, 6))
    summary_lines = [
        "MNIST CNN (PyTorch)",
        str(model),
        f"Device: {device}",
        "Optimizer: Adam",
        "Loss: CrossEntropyLoss",
        f"Epochs: {EPOCHS}",
        f"Batch size: {BATCH_SIZE}",
    ]
    plt.text(0, 1, "\n".join(summary_lines), family="monospace",
             fontsize=7, va="top")
    plt.axis("off")
    save_fig(plt, "02_model_summary.png")

    train_size = int(0.9 * len(train_full))
    val_size = len(train_full) - train_size
    train_dataset, val_dataset = random_split(
        train_full, [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            shuffle=False)

    history = {"accuracy": [], "val_accuracy": [],
               "loss": [], "val_loss": []}
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        history["accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)
        history["loss"].append(train_loss / train_total)
        history["val_loss"].append(val_loss / val_total)
        print(f"Epoch {epoch + 1}/{EPOCHS} "
              f"- loss: {history['loss'][-1]:.4f} "
              f"- accuracy: {train_acc:.4f} "
              f"- val_loss: {history['val_loss'][-1]:.4f} "
              f"- val_accuracy: {val_acc:.4f}")

    # Training vs validation curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["accuracy"], marker="o", label="Training")
    ax[0].plot(history["val_accuracy"], marker="o", label="Validation")
    ax[0].set_title("Accuracy per Epoch")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Accuracy")
    ax[0].legend()
    ax[1].plot(history["loss"], marker="o", label="Training")
    ax[1].plot(history["val_loss"], marker="o", label="Validation")
    ax[1].set_title("Loss per Epoch")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")
    ax[1].legend()
    save_fig(plt, "03_training_curves.png")

    # ---- Step 4: Evaluate on the unseen test data --------------------------
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False)
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    y_pred = []
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item() * labels.size(0)
            test_correct += (outputs.argmax(1) == labels).sum().item()
            test_total += labels.size(0)
            y_pred.extend(outputs.argmax(1).cpu().numpy())
    test_loss /= test_total
    test_acc = test_correct / test_total
    y_pred = np.array(y_pred)
    print("\nSTEP 4: TEST PERFORMANCE")
    print(f"Test accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Test loss    : {test_loss:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(cmap="Blues",
                                                                colorbar=False)
    plt.title("Confusion Matrix (Test Data)")
    save_fig(plt, "04_confusion_matrix.png")

    # ---- Step 5: Actual vs predicted ---------------------------------------
    def show_predictions(indices, title, filename):
        plt.figure(figsize=(10, 4.5))
        for k, idx in enumerate(indices[:10]):
            plt.subplot(2, 5, k + 1)
            plt.imshow(x_test[idx].squeeze(), cmap="gray")
            ok = y_pred[idx] == y_test[idx]
            plt.title(f"Actual: {y_test[idx]}\nPred: {y_pred[idx]}",
                      color="green" if ok else "red", fontsize=9)
            plt.axis("off")
        plt.suptitle(title)
        save_fig(plt, filename)

    correct = np.where(y_pred == y_test)[0]
    wrong = np.where(y_pred != y_test)[0]
    show_predictions(correct, "Correct Predictions (green)", "05_correct_predictions.png")
    if len(wrong) > 0:
        show_predictions(wrong, "Incorrect Predictions (red)", "06_incorrect_predictions.png")

    # ---- Step 6: Result in simple words ------------------------------------
    print("\nSTEP 6: RESULT IN SIMPLE WORDS")
    print(f"The CNN looked at {len(y_test)} handwritten digits it had never seen "
          f"and got {len(correct)} right ({test_acc * 100:.2f}%), "
          f"and {len(wrong)} wrong.")
    if len(wrong) > 0:
        worst = np.unravel_index(np.argmax(cm - np.diag(np.diag(cm))), cm.shape)
        print(f"Its most common mistake was reading a {worst[0]} as a {worst[1]} "
              f"({cm[worst]} times). Messy or unusual handwriting causes most errors.")
    gap = history["accuracy"][-1] - history["val_accuracy"][-1]
    print(f"Training vs validation accuracy gap: {gap:.4f} "
          "(a small gap means the model is not badly overfitting).")
    print(f"\nFigures for your PDF report are saved in the folder '{FIG_DIR}'.")


# =============================================================================
# PART B - STREAMLIT APP: STUDENT MARKS & GRADE CALCULATOR
# =============================================================================
def grade_from_percentage(pct):
    """Return (grade, remark) for a percentage."""
    if pct >= 90:
        return "A+", "Outstanding"
    if pct >= 80:
        return "A", "Excellent"
    if pct >= 70:
        return "B", "Very good"
    if pct >= 60:
        return "C", "Good"
    if pct >= 50:
        return "D", "Satisfactory"
    if pct >= 35:
        return "E", "Needs improvement"
    return "F", "Fail"


def parse_marks(text, max_marks):
    """Convert text to a number. Returns (value, error_message)."""
    text = text.strip()
    if text == "":
        return None, "is empty"
    try:
        value = float(text)
    except ValueError:
        return None, "is not a number"
    if value < 0 or value > max_marks:
        return None, f"must be between 0 and {max_marks:g}"
    return value, None


def run_streamlit_app():
    import streamlit as st

    st.set_page_config(page_title="Student Marks Calculator", page_icon="🎓")
    st.title("🎓 Student Marks & Grade Calculator")
    st.write("**How to use:** enter the student's name, choose how many subjects, "
             "type the marks for each subject and press **Calculate**. "
             "The app shows total, percentage, grade and pass/fail status.")

    # ---- Inputs ----
    col1, col2 = st.columns(2)
    name = col1.text_input("Student name")
    max_marks = col2.number_input("Maximum marks per subject", min_value=1.0,
                                  max_value=1000.0, value=100.0, step=1.0)
    n_subjects = st.slider("Number of subjects", min_value=1, max_value=8, value=5)
    pass_mark_pct = st.number_input("Pass mark per subject (%)", min_value=0.0,
                                    max_value=100.0, value=35.0, step=1.0)

    st.subheader("Enter marks")
    subjects, marks_text = [], []
    for i in range(n_subjects):
        c1, c2 = st.columns([2, 1])
        subjects.append(c1.text_input(f"Subject {i + 1} name",
                                      value=f"Subject {i + 1}", key=f"sub{i}"))
        marks_text.append(c2.text_input(f"Marks (out of {max_marks:g})", key=f"m{i}"))

    # ---- Processing ----
    if st.button("Calculate", type="primary"):
        errors = []
        if not name.strip():
            errors.append("Please enter the student's name.")
        clean_names = [s.strip() for s in subjects]
        if any(s == "" for s in clean_names):
            errors.append("Every subject needs a name.")
        elif len(set(s.lower() for s in clean_names)) != len(clean_names):
            errors.append("Subject names must be different from each other.")

        marks = []
        for s, t in zip(clean_names, marks_text):
            value, err = parse_marks(t, max_marks)
            if err:
                errors.append(f"Marks for '{s or 'subject'}' {err}.")
            marks.append(value)

        if errors:                       # invalid-input handling
            for e in errors:
                st.error(e)
            return

        total = sum(marks)
        max_total = max_marks * n_subjects
        pct = total / max_total * 100
        grade, remark = grade_from_percentage(pct)
        failed = [s for s, m in zip(clean_names, marks)
                  if m / max_marks * 100 < pass_mark_pct]

        # ---- Output ----
        st.subheader(f"Result for {name.strip()}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total", f"{total:g} / {max_total:g}")
        m2.metric("Percentage", f"{pct:.2f}%")
        m3.metric("Grade", grade)

        if failed:
            st.error(f"Status: FAIL - below the pass mark in: {', '.join(failed)}")
        else:
            st.success(f"Status: PASS - {remark}")

        st.bar_chart({"Marks": dict(zip(clean_names, marks))})
        best = clean_names[int(np.argmax(marks))]
        weakest = clean_names[int(np.argmin(marks))]
        st.info(f"Strongest subject: **{best}** | Needs most attention: **{weakest}**")


# =============================================================================
# ENTRY POINT - decides which part to run
# =============================================================================
def _running_inside_streamlit():
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if _running_inside_streamlit():
    run_streamlit_app()                 # streamlit run <this file>
elif __name__ == "__main__":
    run_cnn_project()                   # python <this file>