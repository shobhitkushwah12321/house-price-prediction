from pathlib import Path
from django.shortcuts import render
from joblib import load
from .forms import BostonForm

BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model
model = load(BASE_DIR / "model.joblib")


def predict(request):
    prediction = None

    # Create the form first
    form = BostonForm()

    if request.method == "POST":
        form = BostonForm(request.POST)

        if form.is_valid():
            data = [
                form.cleaned_data["CRIM"],
                form.cleaned_data["ZN"],
                form.cleaned_data["INDUS"],
                form.cleaned_data["CHAS"],
                form.cleaned_data["NOX"],
                form.cleaned_data["RM"],
                form.cleaned_data["AGE"],
                form.cleaned_data["DIS"],
                form.cleaned_data["RAD"],
                form.cleaned_data["TAX"],
                form.cleaned_data["PTRATIO"],
                form.cleaned_data["B"],
                form.cleaned_data["LSTAT"],
            ]

            prediction = model.predict([data])[0]

    return render(
        request,
        "predictor/form.html",
        {
            "form": form,
            "prediction": prediction,
        },
    )