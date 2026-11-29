"""
Bản scikit-learn / scipy để đối chiếu và làm backend tạm cho thực nghiệm.

HỢP ĐỒNG GIAO DIỆN (để thay bằng mã tự viết khi các module khác merge):
  - bộ điền khuyết:   .fit(X) -> self ;  .transform(X) -> ndarray không còn NaN
  - bộ chuẩn hoá:     .fit(X) -> self ;  .transform(X)   (fit bỏ qua NaN, giữ NaN khi transform)
  - PCA:              .fit(X) -> self ;  .transform(X) ; thuộc tính components_ (k x d)
  - bộ phân lớp:      .fit(X, y) -> self ;  .predict(X)
  - X luôn là ndarray float64, cột sắp theo data.nap.FEATURE_COLS (11 số trước, 13 danh mục sau).

scikit-learn chỉ xuất hiện ở file này; mã tự viết không được import file này.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from data.nap import CATEGORICAL_COLS, FEATURE_COLS, LABEL_COL, NUMERIC_COLS

# ----------------------------------------------------------------------
# Mã hoá cố định (không học gì từ dữ liệu -> không gây rò rỉ)
# ----------------------------------------------------------------------
_NHI_PHAN = {
    "rbc": {"normal": 0.0, "abnormal": 1.0},
    "pc": {"normal": 0.0, "abnormal": 1.0},
    "pcc": {"notpresent": 0.0, "present": 1.0},
    "ba": {"notpresent": 0.0, "present": 1.0},
    "htn": {"no": 0.0, "yes": 1.0},
    "dm": {"no": 0.0, "yes": 1.0},
    "cad": {"no": 0.0, "yes": 1.0},
    "appet": {"good": 0.0, "poor": 1.0},
    "pe": {"no": 0.0, "yes": 1.0},
    "ane": {"no": 0.0, "yes": 1.0},
}


def ma_hoa(df: pd.DataFrame):
    """DataFrame từ data.nap.load_ckd -> (X float64 [n x 24], y {0,1} với ckd = 1, tên cột).

    sg/al/su là thang thứ bậc -> giữ nguyên giá trị số; 10 cột còn lại là nhị phân -> 0/1.
    Ô thiếu giữ là NaN. Việc điền khuyết và chuẩn hoá làm sau, trong từng fold.
    """
    cot = []
    for c in FEATURE_COLS:
        if c in NUMERIC_COLS:
            cot.append(df[c].astype("float64").to_numpy())
        elif c in _NHI_PHAN:
            cot.append(df[c].map(_NHI_PHAN[c]).astype("float64").to_numpy())
        else:  # sg, al, su
            cot.append(pd.to_numeric(df[c], errors="coerce").astype("float64").to_numpy())
    X = np.column_stack(cot)
    y = (df[LABEL_COL] == "ckd").astype(int).to_numpy()
    return X, y, list(FEATURE_COLS)


# ----------------------------------------------------------------------
# Thành phần pipeline
# ----------------------------------------------------------------------
class TrungViTanSuat:
    """Median cho n_so cột đầu (cột số), mode cho các cột còn lại (cột thứ bậc / nhị phân)."""

    def __init__(self, n_so: int):
        self.n_so = n_so

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        gt = np.empty(X.shape[1])
        for j in range(X.shape[1]):
            v = X[~np.isnan(X[:, j]), j]
            if v.size == 0:
                raise ValueError(f"Cột {j} toàn NaN trong tập fit")
            if j < self.n_so:
                gt[j] = np.median(v)
            else:
                u, dem = np.unique(v, return_counts=True)
                gt[j] = u[np.argmax(dem)]   # hoà -> giá trị nhỏ nhất
        self.gia_tri_ = gt
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        vi_tri = np.isnan(X)
        X[vi_tri] = np.broadcast_to(self.gia_tri_, X.shape)[vi_tri]
        return X


def tao_chuan_hoa():
    return StandardScaler()          # fit bỏ qua NaN, transform giữ NaN


def tao_dien_khuyet(ten: str, n_so: int, k_knn: int):
    if ten in ("median_mode", "drop"):   # "drop" dùng bộ này làm dự phòng cho hàng test còn thiếu
        return TrungViTanSuat(n_so)
    if ten == "knn":
        return KNNImputer(n_neighbors=k_knn)
    raise ValueError(f"Nhánh điền khuyết lạ: {ten}")


def tao_pca():
    return PCA(svd_solver="full")    # giữ đủ thành phần; chọn k bằng cách cắt cột


def tao_phan_lop(k_knn: int):
    return KNeighborsClassifier(n_neighbors=k_knn)


def goc_chinh_do(W1, W2) -> np.ndarray:
    """Góc chính (độ) giữa hai không gian con sinh bởi các hàng của W1 và W2 (k x d)."""
    return np.degrees(subspace_angles(np.asarray(W1).T, np.asarray(W2).T))


# ----------------------------------------------------------------------
# Mô hình đã fit sẵn cho web (fit MỘT lần trên toàn bộ 400 bệnh nhân, lưu ra đĩa;
# web chỉ nạp và dự đoán, không huấn luyện trong request)
# ----------------------------------------------------------------------
_CHO_PHEP = {c: set(m) for c, m in _NHI_PHAN.items()}
_CHO_PHEP_THU_BAC = {"sg": {1.005, 1.010, 1.015, 1.020, 1.025},
                     "al": {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}, "su": {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}}


def ma_hoa_dict(d: dict) -> np.ndarray:
    """Một bệnh nhân dạng {tên feature: giá trị} -> vector float [24], ô thiếu là NaN.

    Giá trị thiếu: None, "" hoặc "?". Cột nhị phân nhận chuỗi như trong dữ liệu ("yes", "normal"...).
    Giá trị ngoài miền hợp lệ -> ValueError (để web hiện trạng thái error, không đoán bừa).
    """
    la = set(d) - set(FEATURE_COLS)
    if la:
        raise ValueError(f"Feature lạ: {sorted(la)}")
    x = np.full(len(FEATURE_COLS), np.nan)
    for j, c in enumerate(FEATURE_COLS):
        v = d.get(c)
        if v is None or (isinstance(v, str) and v.strip() in ("", "?")):
            continue
        if c in _NHI_PHAN:
            v = str(v).strip().lower()
            if v not in _NHI_PHAN[c]:
                raise ValueError(f"{c}: '{v}' không hợp lệ, chỉ nhận {sorted(_NHI_PHAN[c])}")
            x[j] = _NHI_PHAN[c][v]
        else:
            try:
                x[j] = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{c}: '{v}' không phải số")
            if c in _CHO_PHEP_THU_BAC and round(x[j], 3) not in _CHO_PHEP_THU_BAC[c]:
                raise ValueError(f"{c}: {v} ngoài thang đo {sorted(_CHO_PHEP_THU_BAC[c])}")
    return x


class MoHinhWeb:
    """Chuẩn hoá -> KNN Imputer -> PCA (k thành phần) -> KNN, đã fit sẵn trên toàn bộ dữ liệu.

    Lưu dạng mảng .npz + .json (không dùng pickle) nên đọc lại được ở mọi máy và mọi phiên bản.
    Số liệu đánh giá (F1, p-value) lấy từ Repeated CV ở results/csv/, KHÔNG lấy từ mô hình này
    vì nó đã thấy toàn bộ dữ liệu.
    """
    TEN_FILE = "mo_hinh_web"

    def __init__(self, k_pca: int, k_knn: int, k_dien_khuyet: int):
        self.k_pca, self.k_knn, self.k_dien_khuyet = k_pca, k_knn, k_dien_khuyet

    # ---- huấn luyện (chỉ chạy ngoài web, bởi experiments/chay.py) ----
    def fit(self, X, y, ten_cot, meta: dict | None = None):
        X = np.asarray(X, dtype=float)
        sc = StandardScaler().fit(X)
        A = sc.transform(X)
        Z = KNNImputer(n_neighbors=self.k_dien_khuyet).fit(A).transform(A)
        pca = PCA(svd_solver="full").fit(Z)
        k = min(self.k_pca, Z.shape[1])
        self.ten_cot = list(ten_cot)
        self.mean_, self.scale_ = sc.mean_, sc.scale_
        self.A_ = A                                     # ma trận chuẩn hoá còn NaN: dữ liệu tham chiếu của imputer
        self.y_ = np.asarray(y, dtype=int)
        self.pca_mean_ = pca.mean_
        self.thanh_phan_ = pca.components_[:k]
        self.ti_le_pt_ = pca.explained_variance_ratio_[:k]
        self.diem_ = (Z - pca.mean_) @ self.thanh_phan_.T     # điểm PCA 400 x k của dữ liệu huấn luyện
        self.meta_ = {"k_pca": k, "k_knn": self.k_knn, "k_dien_khuyet": self.k_dien_khuyet,
                      "n_benh_nhan": int(len(y)), "n_feature": int(X.shape[1]), **(meta or {})}
        self._dung_bo_dien_khuyet()
        return self

    def _dung_bo_dien_khuyet(self):
        self._imp = KNNImputer(n_neighbors=self.k_dien_khuyet).fit(self.A_)

    # ---- dự đoán (chạy trong web: chỉ đọc, không đổi trạng thái) ----
    def du_doan(self, X) -> list[dict]:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != len(self.ten_cot):
            raise ValueError(f"Cần {len(self.ten_cot)} cột, nhận {X.shape[1]}")
        A = (X - self.mean_) / self.scale_
        Z = self._imp.transform(A)
        S = (Z - self.pca_mean_) @ self.thanh_phan_.T
        ra = []
        for i in range(len(X)):
            kc = np.linalg.norm(self.diem_ - S[i], axis=1)
            gan = np.argsort(kc, kind="stable")[: self.k_knn]
            p = float(self.y_[gan].mean())
            ra.append({"nhan": "ckd" if p >= 0.5 else "notckd", "p_ckd": p,
                       "diem_pca": S[i].tolist(), "hang_xom": gan.tolist(),
                       "so_o_thieu": int(np.isnan(X[i]).sum()),
                       "gia_tri_da_dien": (Z[i] * self.scale_ + self.mean_).tolist()})
        return ra

    # ---- lưu / nạp ----
    def luu(self, thu_muc) -> list[Path]:
        thu_muc = Path(thu_muc); thu_muc.mkdir(parents=True, exist_ok=True)
        npz, js = thu_muc / f"{self.TEN_FILE}.npz", thu_muc / f"{self.TEN_FILE}.json"
        np.savez_compressed(npz, mean=self.mean_, scale=self.scale_, A=self.A_, y=self.y_,
                            pca_mean=self.pca_mean_, thanh_phan=self.thanh_phan_,
                            ti_le_pt=self.ti_le_pt_, diem=self.diem_, ten_cot=np.array(self.ten_cot))
        js.write_text(json.dumps(self.meta_, ensure_ascii=False, indent=2), encoding="utf-8")
        return [npz, js]

    @classmethod
    def nap(cls, thu_muc) -> "MoHinhWeb":
        thu_muc = Path(thu_muc)
        meta = json.loads((thu_muc / f"{cls.TEN_FILE}.json").read_text(encoding="utf-8"))
        z = np.load(thu_muc / f"{cls.TEN_FILE}.npz", allow_pickle=False)
        m = cls(meta["k_pca"], meta["k_knn"], meta["k_dien_khuyet"])
        m.mean_, m.scale_, m.A_, m.y_ = z["mean"], z["scale"], z["A"], z["y"]
        m.pca_mean_, m.thanh_phan_, m.ti_le_pt_, m.diem_ = z["pca_mean"], z["thanh_phan"], z["ti_le_pt"], z["diem"]
        m.ten_cot, m.meta_ = [str(c) for c in z["ten_cot"]], meta
        m._dung_bo_dien_khuyet()
        return m
