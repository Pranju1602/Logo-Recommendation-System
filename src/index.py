import numpy as np
import pickle
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

def build_index(feature_out="outputs/features", index_out="outputs/index"):
    os.makedirs(index_out, exist_ok=True)

    features = np.load(os.path.join(feature_out, "features.npy"))
    with open(os.path.join(feature_out, "paths.pkl"), "rb") as f:
        paths = pickle.load(f)

    print(f"Loaded features: {features.shape}")

    pca = PCA(n_components=128, random_state=42)
    reduced = pca.fit_transform(features)
    reduced = normalize(reduced)

    with open(os.path.join(index_out, "pca.pkl"), "wb") as f:
        pickle.dump(pca, f)
    np.save(os.path.join(index_out, "reduced_features.npy"), reduced)
    with open(os.path.join(index_out, "paths.pkl"), "wb") as f:
        pickle.dump(paths, f)

    return len(paths)

def load_index(index_out="outputs/index"):
    reduced = np.load(os.path.join(index_out, "reduced_features.npy"))
    with open(os.path.join(index_out, "pca.pkl"), "rb") as f:
        pca = pickle.load(f)
    with open(os.path.join(index_out, "paths.pkl"), "rb") as f:
        paths = pickle.load(f)
    return pca, reduced, paths

def find_similar(query_feat, pca, reduced_features, paths, top_k=6):
    query_feat = query_feat.reshape(1, -1)
    reduced = pca.transform(query_feat)
    reduced = normalize(reduced)
    scores = np.dot(reduced_features, reduced.T).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(paths[i], float(scores[i])) for i in top_indices]