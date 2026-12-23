# Chạy bằng nn.DataParallel

import sys
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import h5py

# Đảm bảo import được src
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.shared.encoder import CLIPImageEmbeddingEncoder


# Đảm bảo import được src
from src.shared.config import (
    TRAIN_DF_PATH, VAL_CAPTION_DF_PATH, TEST_DF_PATH,
    TRAIN_IMAGE_EMBEDDINGS_PATH, VAL_IMAGE_EMBEDDINGS_PATH, TEST_IMAGE_EMBEDDINGS_PATH,
    IMAGES_DIR,
    RETRIEVAL_OPENCLIP_MODEL_ID,
    RETRIEVAL_IMAGE_BATCH_SIZE,
    NUM_WORKERS
)
from src.shared.dataset import RawImageDataset

def process_and_save(df_path, output_h5_path, model, transform, device, batch_size=64):
    print(f"\nĐang xử lý {df_path.name}...")
        
    df = pd.read_parquet(df_path)
    df_unique = df.drop_duplicates(subset=["imgid"]).reset_index(drop=True)
    dataset = RawImageDataset(df_unique, IMAGES_DIR, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=NUM_WORKERS, shuffle=False)
    
    output_h5_path.parent.mkdir(parents=True, exist_ok=True)
    
    with h5py.File(output_h5_path, 'w') as h5f:
        h5f.create_dataset("imgids", data=df_unique["imgid"].to_numpy(dtype="int64"))
        h5f.attrs["feature_layout"] = "features[i] belongs to imgids[i]"
        h5f.attrs["chunk_rows"] = 1
        h5f.attrs["model_id"] = RETRIEVAL_OPENCLIP_MODEL_ID

        feature_store = None
        current_idx = 0

        pbar = tqdm(dataloader, desc=f"Extracting {df_path.name}", leave=False)

        for batch_tensors, batch_imgids in pbar:
            pixel_values = batch_tensors.to(device)
            batch_len = pixel_values.shape[0]
            
            # Verify order
            expected_imgids = df_unique["imgid"].iloc[current_idx:current_idx + batch_len].values
            if not (batch_imgids.numpy() == expected_imgids).all():
                raise ValueError(f"Lỗi: Thứ tự imgid từ DataLoader không khớp tại index {current_idx}!")
            
            with torch.no_grad():
                if device.type == 'cuda':
                    with torch.autocast(device_type=device.type):
                        # Trích xuất image embeddings (đã qua lớp projection)
                        features = model(pixel_values)
                else:
                    features = model(pixel_values)

                if features.shape[0] != len(batch_imgids):
                    raise ValueError(
                        f"Số embedding ({features.shape[0]}) không khớp số imgid "
                        f"({len(batch_imgids)}) tại index {current_idx}!"
                    )
                    
                # Ép kiểu chuẩn về float16 để ghi H5
                features = features.to(torch.float16).cpu().numpy()

            if feature_store is None:
                feature_shape = tuple(features.shape[1:])
                feature_store = h5f.create_dataset(
                    "features",
                    shape=(len(df_unique), *feature_shape),
                    dtype="float16",
                    chunks=(1, *feature_shape),
                )

            batch_len = features.shape[0]
            feature_store[current_idx:current_idx + batch_len] = features
            current_idx += batch_len

    print(f"Đã lưu đặc trưng tại {output_h5_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count()
    
    print("Khởi động môi trường...")
    print(f"Đang tải OpenCLIP ({RETRIEVAL_OPENCLIP_MODEL_ID})...")
        
    model = CLIPImageEmbeddingEncoder(device=device).eval()
    transform = model.preprocess
    
    if num_gpus > 1:
        model = nn.DataParallel(model)
    
    datasets = [
        (TRAIN_DF_PATH, TRAIN_IMAGE_EMBEDDINGS_PATH),
        (VAL_CAPTION_DF_PATH, VAL_IMAGE_EMBEDDINGS_PATH),
        (TEST_DF_PATH, TEST_IMAGE_EMBEDDINGS_PATH)
    ]
    
    for df_path, h5_path in datasets:
        if df_path.exists():
            process_and_save(df_path, h5_path, model, transform, device, batch_size=RETRIEVAL_IMAGE_BATCH_SIZE)
        else:
            print(f"Cảnh báo: Không tìm thấy {df_path}")

if __name__ == "__main__":
    main()
