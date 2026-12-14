"""The obvious port: float64 everywhere. Every step looks right, yet a few predictions change: scikit-learn's trees compare float32 values."""
import rust_version


def predict_proba(X):
    return rust_version.predict_proba(X, float32=False)


def predict(X):
    return (predict_proba(X)[:, 1] > 0.5).astype(int)
