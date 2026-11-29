"""Kiểm thử mô hình lưu cho web: lưu/nạp, dự đoán, không huấn luyện trong request, kiểm tra đầu vào."""
import json

import numpy as np
import pytest

from experiments import cau_hinh as ch
from experiments import chay
from models import doi_chieu as dc


@pytest.fixture(scope="module")
def mh(du_lieu_gia):
    X, y, ten = du_lieu_gia
    return dc.MoHinhWeb(ch.K_PCA_MAC_DINH, ch.K_KNN_PHAN_LOP, ch.K_KNN_DIEN_KHUYET).fit(
        X, y, ten, {"nhanh": "knn"})


def test_khop_pipeline_thuc_nghiem(du_lieu_gia, mh):
    """Dự đoán của mô hình lưu == pipeline thực nghiệm (cùng nhánh KNN, cùng k) trên cùng dữ liệu."""
    X, y, ten = du_lieu_gia
    Z, y_fit, Z_te, _ = chay.chuan_bi_nhanh("knn", X, y, X, chay.so_cot_so(ten))
    (_, (y_dd, _, _)), = chay.pca_phan_lop(Z, y_fit, Z_te, [ch.K_PCA_MAC_DINH]).items()
    nhan = np.array([r["nhan"] == "ckd" for r in mh.du_doan(X)], dtype=int)
    assert np.array_equal(nhan, y_dd)


def test_luu_nap_cho_ket_qua_y_het(du_lieu_gia, mh, tmp_path):
    X, _, _ = du_lieu_gia
    mh.luu(tmp_path)
    m2 = dc.MoHinhWeb.nap(tmp_path)
    a, b = mh.du_doan(X[:40]), m2.du_doan(X[:40])
    assert [r["nhan"] for r in a] == [r["nhan"] for r in b]
    assert np.allclose([r["p_ckd"] for r in a], [r["p_ckd"] for r in b])
    assert np.allclose([r["diem_pca"] for r in a], [r["diem_pca"] for r in b])
    meta = json.loads((tmp_path / "mo_hinh_web.json").read_text(encoding="utf-8"))
    assert meta["k_pca"] == ch.K_PCA_MAC_DINH and meta["n_benh_nhan"] == 400


def test_chi_luu_mang_khong_pickle(du_lieu_gia, mh, tmp_path):
    mh.luu(tmp_path)
    z = np.load(tmp_path / "mo_hinh_web.npz", allow_pickle=False)     # sẽ lỗi nếu có object/pickle
    assert z["thanh_phan"].shape == (ch.K_PCA_MAC_DINH, 24) and z["diem"].shape == (400, ch.K_PCA_MAC_DINH)


def test_du_doan_khong_doi_trang_thai_va_doc_lap_tung_hang(du_lieu_gia, mh):
    X, _, _ = du_lieu_gia
    truoc = (mh.A_.copy(), mh.diem_.copy(), mh.y_.copy())
    r1 = mh.du_doan(X[5])[0]
    X_lon = np.vstack([X[5], np.full(24, 1e6)])       # thêm một hàng cực đoan phía sau
    r2 = mh.du_doan(X_lon)[0]
    assert r1["p_ckd"] == r2["p_ckd"] and np.allclose(r1["diem_pca"], r2["diem_pca"])
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(truoc, (mh.A_, mh.diem_, mh.y_)))


def test_hang_thieu_nhieu_o_van_du_doan_duoc(du_lieu_gia, mh):
    X, _, _ = du_lieu_gia
    x = X[0].copy(); x[:20] = np.nan
    r = mh.du_doan(x)[0]
    assert r["so_o_thieu"] >= 20 and 0.0 <= r["p_ckd"] <= 1.0 and not np.isnan(r["gia_tri_da_dien"]).any()
    r_het = mh.du_doan(np.full(24, np.nan))[0]        # không có ô nào: vẫn trả lời, không sập
    assert r_het["nhan"] in ("ckd", "notckd")


def test_sai_so_cot(mh):
    with pytest.raises(ValueError):
        mh.du_doan(np.zeros(5))


def test_ma_hoa_dict_dung_va_bao_loi():
    x = dc.ma_hoa_dict({"age": 48, "htn": "yes", "rbc": None, "sg": "1.020", "al": 1})
    j = dc.FEATURE_COLS.index
    assert x[j("age")] == 48 and x[j("htn")] == 1 and x[j("sg")] == 1.02 and x[j("al")] == 1
    assert np.isnan(x[j("rbc")]) and np.isnan(x[j("hemo")])
    for xau in ({"htn": "maybe"}, {"age": "abc"}, {"sg": 1.5}, {"abc": 1}, {"al": 9}):
        with pytest.raises(ValueError):
            dc.ma_hoa_dict(xau)


def test_ma_hoa_dict_khop_ma_hoa_dataframe():
    from tests.conftest import tao_df_gia
    df = tao_df_gia(n=30, seed=3)
    X, _, ten = dc.ma_hoa(df)
    for i in range(10):
        d = {c: (None if (isinstance(v, float) and np.isnan(v)) else v) for c, v in df.iloc[i].items() if c != "class"}
        assert np.array_equal(dc.ma_hoa_dict(d), X[i], equal_nan=True)


def test_luu_mo_hinh_web_ghi_ca_hai_noi(du_lieu_gia, tmp_path):
    X, y, ten = du_lieu_gia
    csv = tmp_path / "gia.csv"; csv.write_text("x")
    a, b = tmp_path / "ket_qua_models", tmp_path / "app_models"
    p = chay.luu_mo_hinh_web(X, y, ten, csv, dich=[a, b])
    assert len(p) == 4 and all(f.exists() for f in p)
    assert (a / "mo_hinh_web.npz").read_bytes()[:4] == (b / "mo_hinh_web.npz").read_bytes()[:4]
    meta = json.loads((a / "mo_hinh_web.json").read_text(encoding="utf-8"))
    assert meta["hat_giong"] == 20262027 and len(meta["du_lieu_sha256"]) == 64
