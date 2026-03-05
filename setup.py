if __name__ == "__main__":
    from src.features import build_features
    from src.index import build_index

    print("="*50)
    print("STEP 1: Extracting Features from SVGs...")
    shape, failed = build_features()
    print(f"Feature matrix: {shape} | Failed: {failed}")

    print("\nSTEP 2: Building Index...")
    total = build_index()
    print(f"Index built for {total} logos!")

    print("\nAll done! Run: streamlit run app.py")