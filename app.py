import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image

# ----------------------------
# 1️⃣ Load Trained Model (Cached)
# ----------------------------
@st.cache_resource
def load_model():
    try:
        checkpoint = torch.load("breed_model.pth", map_location=torch.device("cpu"))
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = torch.nn.Linear(model.last_channel, len(checkpoint['class_names']))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model, checkpoint['class_names']
    except FileNotFoundError:
        st.error("❌ Model file not found! Place 'breed_model.pth' in the same folder as this app.")
        st.stop()

model, class_names = load_model()

# ----------------------------
# 2️⃣ Streamlit UI
# ----------------------------
st.set_page_config(page_title="Breed Recognition", page_icon="🐄", layout="centered")
st.title("🐄 Cattle & Buffalo Breed Recognition")
st.caption("Upload an image of a cow or buffalo and get the predicted breed with confidence score.")

uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except:
        st.error("❌ Unable to read image. Please upload a valid file.")
        st.stop()

    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        with st.spinner("🔎 Analyzing breed..."):
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            img_tensor = transform(image).unsqueeze(0)

            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                top_probs, top_indices = torch.topk(probabilities, k=3)

            # ✅ FIXED: First prediction index extraction
            predicted_idx = top_indices[0][0].item()
            st.success(f"✅ Predicted Breed: **{class_names[predicted_idx]}**")
            st.progress(float(top_probs[0][0].item()))

            st.markdown("### 📊 Confidence Scores (Top 3)")
            for prob, idx in zip(top_probs[0], top_indices[0]):
                st.write(f"**{class_names[idx.item()]}:** {prob.item()*100:.2f}%")

else:
    st.info("👆 Please upload an image to get started.")
