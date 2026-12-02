import numpy as np
import streamlit as st

from modules.preprocess import load_image, binarize, read_software_tag
from modules.reference_store import (
    PROVIDER_CONFIGS, MIN_REFS, RECOMMENDED_REFS,
    list_references, save_reference, delete_reference, build_model,
)
from modules.hamming import forensic_compare
from modules.field_forensics import (build_field_model, check_fields, check_amounts,
                                     final_verdict, FINAL_TITLES)
from modules.patch_detector import analyze_patches

# ---------------------------------------------------------------- Konfigurasi
PROVIDER = "SeaBank"      # aplikasi ini khusus resi m-Banking SeaBank
TOLERANCE = 1.0           # pengali ambang batas (tetap, tanpa sidebar)

st.set_page_config(
    page_title="VerifyID - Deteksi Resi SeaBank",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

UPLOAD_ICON = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='56' height='56' viewBox='0 0 24 24' fill='none' "
    "stroke='%230b57d0' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z'/>"
    "<path d='M14 3v5h5'/><path d='M9 13h6'/><path d='M9 17h4'/></svg>"
)

st.markdown(f"""
<style>
    /* Tampilan terang bergradasi biru, sebaris dengan contoh */
    .stApp {{ background: linear-gradient(120deg, #cfdcf5 0%, #f4f7fd 28%, #ffffff 60%); color: #1f2937; }}
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"], #MainMenu, footer {{ display: none !important; }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    .block-container {{ max-width: 760px; padding-top: 2.5rem; }}

    .brand {{ display:flex; align-items:center; gap:8px; font-weight:700; color:#0b57d0; font-size:18px; margin-bottom:28px; }}
    .brand .logo {{ width:30px; height:30px; border-radius:8px; background:linear-gradient(135deg,#0b57d0,#38a3f5); }}
    .hero-title {{ text-align:center; color:#0b57d0; font-weight:800; font-size:34px; line-height:1.3; margin:8px 0 18px; }}
    .hero-sub {{ text-align:center; color:#374151; font-size:15px; line-height:1.6; margin-bottom:28px; }}
    .powered {{ text-align:center; color:#9ca3af; font-size:15px; margin-top:14px; }}

    /* Kotak unggah bergaya garis putus-putus */
    [data-testid="stFileUploaderDropzone"] {{
        flex-direction: column; justify-content: center; align-items: center; gap: 14px;
        border: 1.5px dashed #2f6fd6; border-radius: 16px; padding: 36px 20px;
        background: rgba(255,255,255,.55);
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] {{
        display:flex; flex-direction:column; align-items:center; text-align:center;
        padding-top: 72px; background: url("{UPLOAD_ICON}") no-repeat top center;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] * {{ display: none !important; }}
    [data-testid="stFileUploaderDropzoneInstructions"]::before {{
        content: "Letakkan resi SeaBank Anda atau klik untuk mengunggah";
        color:#0b57d0; font-size:24px; font-weight:600; line-height:1.35; margin-bottom:8px;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"]::after {{
        content: "Jenis file yang didukung: .jpg, .jpeg, .png";
        color:#9ca3af; font-size:14px;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background:#0b57d0; border:none; border-radius:8px; padding:10px 28px; min-width:150px;
    }}
    [data-testid="stFileUploaderDropzone"] button > * {{ display:none !important; }}
    [data-testid="stFileUploaderDropzone"] button::after {{
        content: "⬆  Pilih File"; color:#fff; font-size:16px; font-weight:600;
    }}

    /* Tombol utama */
    .stButton > button[kind="primary"] {{
        background:#0b57d0; border:none; border-radius:10px; font-weight:600; padding:.6rem 1.2rem; width:100%;
    }}
    .stButton > button[kind="primary"]:hover {{ background:#0947ad; }}

    /* Lencana hasil */
    .badge {{ color:white; padding:18px 24px; border-radius:14px; font-weight:700;
             font-size:24px; text-align:center; margin: 8px 0 16px; }}
    .badge-asli  {{ background: linear-gradient(135deg,#059669,#10b981); box-shadow: 0 4px 20px rgba(16,185,129,.35); }}
    .badge-warn  {{ background: linear-gradient(135deg,#d97706,#f59e0b); box-shadow: 0 4px 20px rgba(245,158,11,.35); }}
    .badge-palsu {{ background: linear-gradient(135deg,#dc2626,#ef4444); box-shadow: 0 4px 20px rgba(239,68,68,.35); }}
    .result-note {{ text-align:center; color:#374151; font-size:16px; margin-bottom:18px; }}
</style>
""", unsafe_allow_html=True)

BADGE_CLASS = {"VALID_ASLI": "badge-asli", "MENCURIGAKAN": "badge-warn", "PALSU": "badge-palsu"}

SUMMARY = {
    "VALID_ASLI": "Resi ini sesuai dengan pola resi asli SeaBank. "
                  "Tidak ditemukan tanda-tanda penyuntingan pada gambar.",
    "MENCURIGAKAN": "Ada bagian pada resi yang belum sepenuhnya sesuai dengan pola resi asli SeaBank. "
                    "Sebaiknya lakukan pengecekan lebih lanjut sebelum mempercayai resi ini.",
    "PALSU": "Ditemukan tanda-tanda bahwa resi ini kemungkinan telah diedit atau bukan resi asli SeaBank. "
             "Jangan langsung dipercaya sebelum dicek ke sumber resmi.",
}

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0


def admin_ok() -> bool:
    """Proteksi opsional: set ADMIN_PASSWORD di .streamlit/secrets.toml."""
    try:
        pwd = st.secrets.get("ADMIN_PASSWORD", "")
    except Exception:
        pwd = ""
    if not pwd:
        return True
    return st.text_input("Password admin", type="password") == pwd


# ---------------------------------------------------------------- Header
st.markdown('<div class="brand"><div class="logo"></div>VerifyID</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Deteksi Pemalsuan Resi SeaBank<br>Cepat, Gratis & Instan.</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">VerifyID membantu kamu memastikan apakah resi transfer SeaBank sudah '
    'dimanipulasi atau masih asli.<br>Cukup unggah resi, sistem kami akan menganalisis dan '
    'menampilkan hasilnya dalam hitungan detik.</div>',
    unsafe_allow_html=True)

# ---------------------------------------------------------------- Verifikasi
model = build_model(PROVIDER)
n_refs = len(list_references(PROVIDER))
if model is None:
    st.warning(f"Sistem belum siap: referensi resi asli SeaBank baru {n_refs} (minimal {MIN_REFS}). "
               f"Tambahkan lewat menu *Kelola referensi* di bagian bawah halaman.")

uploaded = st.file_uploader("Unggah resi SeaBank", type=["png", "jpg", "jpeg"],
                            key="verify_upload", label_visibility="collapsed")
st.markdown('<div class="powered">Powered by VerifyID</div>', unsafe_allow_html=True)

img = None
y = None
software = None
if uploaded:
    software = read_software_tag(uploaded)
    uploaded.seek(0)
    img = load_image(uploaded)
    y = binarize(img)
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.image(img, caption="Resi yang diunggah", use_container_width=True)

analyze = st.button("🚀 Verifikasi Keaslian Resi", type="primary",
                    disabled=(model is None or uploaded is None))

if analyze and model is not None and y is not None:
    st.markdown("---")
    st.header("📋 Hasil Evaluasi Integritas Data")

    cfg = PROVIDER_CONFIGS[PROVIDER]
    thr = model["threshold"] * TOLERANCE
    res = forensic_compare(model["consensus"], y, model["mask"], thr)

    fmodel = build_field_model(list_references(PROVIDER), cfg)
    fres = check_fields(img, cfg, fmodel)
    pres = analyze_patches(img, cfg)
    ares = check_amounts(img, cfg)
    final = final_verdict(res["verdict"],
                          fres["verdict"] if fres["available"] else None,
                          pres["verdict"] if pres["available"] else None,
                          ares["verdict"] if ares["available"] else None)

    st.markdown(f'<div class="badge {BADGE_CLASS[final]}">{FINAL_TITLES[final]}</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="result-note">{SUMMARY[final]}</div>', unsafe_allow_html=True)

    if software:
        st.warning(f"Gambar ini memuat jejak aplikasi penyunting (**{software}**). "
                   f"Screenshot asli biasanya tidak memilikinya.")

    st.info("ℹ️ Suntingan yang bersih tanpa jejak latar dan meniru posisi, warna tinta, serta font aslinya "
            "dengan sempurna masih bisa lolos. Untuk transaksi penting, cocokkan juga dengan mutasi rekening.")
    st.caption("Hasil ini berupa indikasi kesesuaian dengan pola resi asli, bukan bukti hukum.")
elif uploaded is None and model is not None:
    st.caption("👆 Unggah gambar resi SeaBank (JPG/PNG) lalu tekan tombol verifikasi.")

# ---------------------------------------------------------------- Admin: database referensi
st.markdown("<br><br>", unsafe_allow_html=True)
with st.expander("🔒 Kelola referensi resi asli SeaBank (admin)"):
    if not admin_ok():
        st.warning("Masukkan password admin untuk mengelola database referensi.")
    else:
        st.write("Unggah **hanya resi yang pasti asli**. Resi palsu yang ikut tersimpan akan merusak model. "
                 f"Gunakan variasi transaksi dan perangkat (minimal {MIN_REFS}, disarankan {RECOMMENDED_REFS}+).")

        files = st.file_uploader("Unggah resi asli (boleh banyak)", type=["png", "jpg", "jpeg"],
                                 accept_multiple_files=True,
                                 key=f"ref_upload_{st.session_state.uploader_key}")
        if st.button("💾 Simpan sebagai referensi asli", disabled=not files):
            for f in files:
                save_reference(PROVIDER, f)
            st.session_state.uploader_key += 1
            st.rerun()

        refs = list_references(PROVIDER)
        if refs:
            st.markdown(f"**{len(refs)} referensi tersimpan**")
            cols = st.columns(4)
            for i, path in enumerate(refs):
                with cols[i % 4]:
                    st.image(path)
                    if st.button("🗑️ Hapus", key=f"del_{path}"):
                        delete_reference(path)
                        st.rerun()
        else:
            st.info("Belum ada referensi tersimpan.")

        st.caption("Catatan: di Streamlit Cloud penyimpanan bersifat sementara. "
                   "Commit folder data/references ke GitHub agar referensi tidak hilang saat restart.")
