import os
import sys
import json
from tqdm import tqdm
from PIL import Image
import torch

# === 修正模組匯入路徑 ===
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../llava'))

from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token
from llava.utils import disable_torch_init


def main():
    # -----------------------------
    # 讀取指令列參數
    # -----------------------------
    ann_path = sys.argv[1]      # e.g. hw3_data/p1_data/val.json
    img_root = sys.argv[2]      # e.g. hw3_data/p1_data/images/val
    llava_dir = sys.argv[3]     # e.g. llava-v1.5-7b
    output_path = sys.argv[4]   # e.g. output_p1/pred.json

    disable_torch_init()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -----------------------------
    # 載入預訓練模型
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
    # 推論迴圈
    # -----------------------------
    for idx, sample in enumerate(tqdm(dataset, desc="Running inference")):
        # 嘗試取出圖片名稱欄位
        if "image" in sample:
            image_name = sample["image"]
        elif "image_source" in sample:
            image_name = sample["image_source"] + ".jpg"
        else:
            print(f"[WARN] Sample {idx} missing image info, skip")
            continue

        image_path = os.path.join(img_root, image_name)
        question = sample.get("question", "")

        # 讀取圖片
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"[ERROR] Cannot open image {image_name}: {e}")
            continue

        # -----------------------------
        # 處理圖片與 dtype
        # -----------------------------
        image_tensor = process_images([image], image_processor, model.config)
        image_tensor = image_tensor.to(device).to(dtype=model.dtype)

        # -----------------------------
        # 建立 prompt
        # -----------------------------
        prompt = f"USER: <image>\n{question}\nASSISTANT:"
        input_ids = tokenizer_image_token(
            prompt, tokenizer, return_tensors="pt"
        ).unsqueeze(0).to(device)

        # -----------------------------
        # 生成答案
        # -----------------------------
        with torch.no_grad():
            output_ids = model.generate(
                input_ids=input_ids,
                images=image_tensor,
                max_new_tokens=20,
                temperature=0.2,
                pad_token_id=tokenizer.eos_token_id,  # 防止非法 token
            )

        # -----------------------------
        # 安全解碼區段（防止 IndexError）
        # -----------------------------
        ids = output_ids[0].tolist()
        vocab_size = len(tokenizer)
        ids = [i for i in ids if 0 <= i < vocab_size]

        try:
            output_text = tokenizer.decode(ids, skip_special_tokens=True)
        except Exception as e:
            print(f"[WARN] Decode failed on sample {idx}: {e}")
            output_text = ""

        output_text = output_text.strip().lower()

        # -----------------------------
        # 只保留 yes / no
        # -----------------------------
        if "yes" in output_text:
            pred = "yes"
        elif "no" in output_text:
            pred = "no"
        else:
            pred = "no"  # fallback，避免空輸出

        results.append({"question_id": idx, "answer": pred})

    # -----------------------------
    # 儲存結果
    # -----------------------------
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"[INFO] Saved results to {output_path}")


if __name__ == "__main__":
    main()
