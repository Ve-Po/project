from pathlib import Path
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from semguard.data import pad_to_square, IMAGENET_MEAN, IMAGENET_STD
from semguard.evaluate import load_checkpoint

st.set_page_config(page_title="SEMGuard", layout="wide")
st.title("SEMGuard — классификация стандартных ячеек")
st.caption("Демонстрация классификатора отдельной ячейки. Не является доказательством аппаратной закладки.")
checkpoint_path = st.text_input("Путь к checkpoint", "runs/demo_resnet/best.pt")
upload = st.file_uploader("Загрузите изображение отдельной ячейки", type=["png", "jpg", "jpeg", "tif", "tiff"])
if upload is not None:
    image = Image.open(upload).convert("L")
    st.image(image, caption="Загруженное изображение", width=320)
    if st.button("Классифицировать"):
        if not Path(checkpoint_path).is_file():
            st.error("Checkpoint не найден. Сначала запустите обучение по README.")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model, ckpt = load_checkpoint(checkpoint_path, device)
            size = ckpt.get("image_size", 128)
            x = transforms.ToTensor()(pad_to_square(image, size).convert("RGB"))
            x = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(x).unsqueeze(0).to(device)
            with torch.inference_mode():
                probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}
            order = probs.argsort()[::-1]
            st.subheader(f"Предсказание: {idx_to_class[int(order[0])]}")
            st.metric("Уверенность", f"{probs[order[0]]:.1%}")
            st.dataframe([{"Класс": idx_to_class[int(i)], "Вероятность": float(probs[i])} for i in order])
