import os
import fitz  # PyMuPDF
from tqdm import tqdm

def convert_all_svgs(svg_root="data/svg", png_root="outputs/png"):
    all_svgs = []
    for folder in os.listdir(svg_root):
        folder_path = os.path.join(svg_root, folder)
        if os.path.isdir(folder_path):
            for file in os.listdir(folder_path):
                if file.endswith(".svg"):
                    all_svgs.append((folder, file))

    print(f"Total SVGs found: {len(all_svgs)}")
    success, failed = 0, 0

    for folder, filename in tqdm(all_svgs, desc="Converting SVGs"):
        svg_path = os.path.join(svg_root, folder, filename)
        out_folder = os.path.join(png_root, folder)
        os.makedirs(out_folder, exist_ok=True)

        png_path = os.path.join(out_folder, filename.replace(".svg", ".png"))
        if os.path.exists(png_path):
            success += 1
            continue

        try:
            doc = fitz.open(svg_path)
            page = doc[0]
            mat = fitz.Matrix(1, 1)
            pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
            pix.save(png_path)
            doc.close()
            success += 1
        except Exception as e:
            failed += 1

    return success, failed