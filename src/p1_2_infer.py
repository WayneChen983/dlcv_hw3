import os
import sys
import json
from tqdm import tqdm
from PIL import Image, ImageFilter, ImageOps
import torch

# === 模組搜尋路徑修正 ===
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../llava'))

from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token
from llava.utils import disable_torch_init


def distort_image(img: Image.Image) -> Image.Image:
    """產生失真圖（模糊 + 均衡化），用於 VCD"""
    img = img.filter(ImageFilter.GaussianBlur(radius=5))
    img = ImageOps.equalize(img)
    return img


def main():
    # -----------------------------
    # 指令列參數
    # -----------------------------
    ann_path = sys.argv[1]      # e.g. hw3_data/p1_data/val.json
    img_root = sys.argv[2]      # e.g. hw3_data/p1_data/images/val
    llava_dir = sys.argv[3]     # e.g. llava-v1.5-7b
    output_path = sys.argv[4]   # e.g. output_p1_2/pred.json

    disable_torch_init()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -----------------------------
    # 載入 LLaVA 模型
    # -----------------------------
    model_name = "liuhaotian/llava-v1.5-7b"
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=llava_dir,
        model_base=None,
        model_name=model_name
    )
    model.eval()

    # -----------------------------
    # 讀取資料
    # -----------------------------
    with open(ann_path, "r") as f:
        dataset = json.load(f)

    results = []

    # -----------------------------
    # 推論迴圈（使用 VCD）
    # -----------------------------
    for idx, sample in enumerate(tqdm(dataset, desc="Running VCD inference")):
        if "image" in sample:
            image_name = sample["image"]
        elif "image_source" in sample:
            image_name = sample["image_source"] + ".jpg"
        else:
            print(f"[WARN] Sample {idx} missing image info, skip")
            continue

        image_path = os.path.join(img_root, image_name)
        question = sample.get("question", "")

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"[ERROR] Cannot open image {image_name}: {e}")
            continue

        # 生成失真圖
        distorted = distort_image(image)

        # 預處理
        image_tensor = process_images([image], image_processor, model.config).to(device).to(dtype=model.dtype)
        image_cd_tensor = process_images([distorted], image_processor, model.config).to(device).to(dtype=model.dtype)

        # 準備 prompt
        prompt = f"USER: <image>\n{question}\nASSISTANT:"
        input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).to(device)

        # === 使用你在 llava_llama.py 實作的 VCD 函式 ===
        with torch.no_grad():
            pred = model.visual_contrastive_generate(
                input_ids=input_ids,
                images=image_tensor,
                images_cd=image_cd_tensor,
                tokenizer=tokenizer,
                max_new_tokens=20,
                temperature=0.2,
            )

        results.append({"question_id": idx, "answer": pred})

    # -----------------------------
    # 儲存輸出
    # -----------------------------
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"[INFO] Saved VCD results to {output_path}")


if __name__ == "__main__":
    main()
