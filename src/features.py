import os
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from skimage import color, filters
from skimage.measure import moments_hu, moments
import pickle
import fitz
import io
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

IMG_SIZE = (128, 128)

def svg_to_array(svg_path):
    doc = fitz.open(svg_path)
    page = doc[0]
    mat = fitz.Matrix(1, 1)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    img_data = pix.tobytes("png")
    doc.close()
    img = Image.open(io.BytesIO(img_data)).resize(IMG_SIZE).convert("RGB")
    return np.array(img)

def extract_features(img_np):
    gray = color.rgb2gray(img_np)
    gray_int = (gray * 255).astype(np.uint8)

    hog_feat = hog(gray, orientations=6, pixels_per_cell=(16,16),
                   cells_per_block=(2,2), feature_vector=True)

    m = moments(gray)
    hu = moments_hu(m)
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)

    lbp = local_binary_pattern(gray_int, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=64, range=(0,256), density=True)

    color_hist = []
    for ch in range(3):
        hist, _ = np.histogram(img_np[:,:,ch], bins=32, range=(0,256), density=True)
        color_hist.extend(hist)

    edges = filters.sobel(gray)
    edge_density = np.array([edges.mean()])

    return np.concatenate([hog_feat, hu, lbp_hist, np.array(color_hist), edge_density])

def process_batch(svg_paths):
    results = []
    for svg_path in svg_paths:
        try:
            img_np = svg_to_array(svg_path)
            feat = extract_features(img_np)
            results.append((svg_path, feat))
        except:
            results.append((svg_path, None))
    return results

def build_features(svg_root="data/svg", feature_out="outputs/features"):  # ← FIXED PATH
    os.makedirs(feature_out, exist_ok=True)

    all_svgs = []
    for folder in os.listdir(svg_root):
        folder_path = os.path.join(svg_root, folder)
        if os.path.isdir(folder_path):
            for file in os.listdir(folder_path):
                if file.endswith(".svg"):
                    all_svgs.append(os.path.join(folder_path, file))

    print(f"Total SVGs: {len(all_svgs)}")
    cores = cpu_count()
    print(f"Using {cores} cores")

    batch_size = 50
    batches = [all_svgs[i:i+batch_size] for i in range(0, len(all_svgs), batch_size)]

    all_features, all_paths = [], []
    failed = 0

    with Pool(processes=cores) as pool:
        for batch_results in tqdm(pool.imap(process_batch, batches),
                                  total=len(batches),
                                  desc="Extracting Features"):
            for path, feat in batch_results:
                if feat is not None:
                    all_features.append(feat)
                    all_paths.append(path)
                else:
                    failed += 1

    all_features = np.array(all_features)
    np.save(os.path.join(feature_out, "features.npy"), all_features)
    with open(os.path.join(feature_out, "paths.pkl"), "wb") as f:
        pickle.dump(all_paths, f)

    print(f"Failed: {failed}")
    return all_features.shape, failed