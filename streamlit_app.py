import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

# --- Load model (ensure mnist_model.h5 is in same folder) ---
@st.cache_resource
def load_mnist_model(path="mnist_model.h5"):
    return load_model(path)

model = load_mnist_model()

st.set_page_config(page_title="MNIST Digit Classifier", layout="centered")
st.title("🖊️ MNIST Handwritten Digit Classifier")

st.markdown("Upload a grayscale/colored image of a handwritten digit (28×28 or larger). The app will resize it and show the predicted digit with probabilities.")

uploaded_file = st.file_uploader("Upload image (PNG/JPG)", type=["png", "jpg", "jpeg"])

def preprocess_image(image: Image.Image):
    # convert to grayscale, resize to 28x28, invert colors if needed, normalize
    image = image.convert("L")
    image = ImageOps.invert(image) if np.mean(image) > 127 else image  # attempt to auto-handle white bg vs black bg
    image = image.resize((28, 28))
    arr = np.array(image).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)
    return arr, image

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded image", use_column_width=False)
    X, preview = preprocess_image(img)

    preds = model.predict(X)
    pred_class = np.argmax(preds, axis=1)[0]
    pred_probs = preds[0]

    st.markdown(f"## Predicted digit: **{int(pred_class)}**")
    st.write("Probabilities for each class (0–9):")

    # Show bar chart of probabilities
    fig, ax = plt.subplots()
    ax.bar(range(10), pred_probs)
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit")
    ax.set_ylabel("Probability")
    st.pyplot(fig)

    # Optionally show the resized 28x28 preview
    st.image(preview, caption="Model input (28x28, grayscale)", width=120)

else:
    st.info("Upload an image to get a prediction. You can also draw a digit and save or use sample images.")
