"""Programmatically build all 8 research Jupyter Notebooks in notebooks/."""

from pathlib import Path
from typing import List, Tuple
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_ROOT / "notebooks"


def make_notebook(cells: List[Tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    for ctype, source in cells:
        if ctype == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(source.strip()))
        else:
            nb.cells.append(nbf.v4.new_code_cell(source.strip()))
    return nb


COMMON_SETUP = """
import sys
from pathlib import Path
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Image, display
from src.utils import load_config, load_json, resolve_path, set_global_seed

cfg = load_config()
set_global_seed(cfg['project']['random_seed'])
pd.set_option('display.max_columns', 25)
print('Project root:', PROJECT_ROOT.name)
"""


def build_all_notebooks() -> List[Path]:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    specs = {
        "01_data_analysis.ipynb": [
            ("md", "# 01. Khám phá và Phân tích dữ liệu (EDA) – Dry Bean Dataset (UCI)\n\nNotebook kiểm tra chất lượng dữ liệu gốc, xác minh toán học công thức 16 đặc trưng, thống kê mô tả, đánh giá mất cân bằng lớp và hiển thị các biểu đồ EDA (300 DPI)."),
            ("code", COMMON_SETUP + "\nfrom src.preprocessing.loader import load_raw_dataset, inspect_data_integrity, FEATURE_METADATA\ndf = load_raw_dataset(cfg)\nprint('Kích thước tập dữ liệu gốc:', df.shape)\ndisplay(df.head())"),
            ("code", "feature_cols = cfg['data']['expected_features']\nintegrity = inspect_data_integrity(df, feature_cols, 'Class')\nprint('Tổng giá trị thiếu:', integrity['total_missing'])\nprint('Số bản ghi trùng lặp hoàn toàn:', integrity['exact_duplicates'])\nprint('Số nhóm trùng đặc trưng khác nhãn:', integrity['conflicting_label_groups'])\nprint('Tỷ lệ mất cân bằng (Max/Min):', round(integrity['imbalance_ratio_max_to_min'], 2))\nprint('\\nKiểm chứng công thức toán học (max abs error):')\nfor k, v in integrity['formula_verification'].items():\n    print(f'  {k}: {v:.3e}')"),
            ("code", "desc_df = pd.read_csv(resolve_path(cfg['paths']['tables_dir']) / 'eda_descriptive_stats.csv')\ndisplay(desc_df)\ndisc_df = pd.read_csv(resolve_path(cfg['paths']['tables_dir']) / 'eda_feature_discriminability.csv')\nprint('\\nXếp hạng khả năng phân biệt (ANOVA F-score & Mutual Info):')\ndisplay(disc_df.head(10))"),
            ("code", "fig_dir = resolve_path(cfg['paths']['figures_dir'])\nfor fn in ['eda_class_distribution.png', 'eda_correlation_heatmap.png', 'eda_pca_2d_3d.png']:\n    print('Biểu đồ:', fn)\n    display(Image(filename=str(fig_dir / fn), width=850))"),
            ("md", "## Nhận xét chính từ EDA\n- Dữ liệu gồm **13.611 mẫu**, 16 đặc trưng số, 7 giống đậu, **không có giá trị thiếu** và **không có xung đột nhãn**, nhưng tồn tại **68 dòng trùng lặp hoàn toàn** cần loại bỏ trước khi chia Train/Test.\n- Mức độ mất cân bằng giữa `DERMASON` (26,05%) và `BOMBAY` (3,84%) là **6,79:1**, vì vậy ưu tiên **Macro-F1**.\n- PCA 2D giữ lại ~81,9% và PCA 3D giữ lại ~89,9% phương sai tổng thể; `BOMBAY`, `SEKER`, `HOROZ` tách khá rõ trong khi `SIRA–DERMASON` và `BARBUNYA–CALI` có vùng giao thoa."),
        ],
        "02_preprocessing.ipynb": [
            ("md", "# 02. Tiền xử lý dữ liệu và Kiểm chứng chống Data Leakage\n\nNotebook kiểm tra pipeline tiền xử lý thống nhất: loại 68 dòng trùng lặp, mã hóa nhãn, chia Stratified 80/20, tạo 5-Fold Stratified CV cố định và chuẩn hóa `StandardScaler` chỉ `fit` trên tập huấn luyện."),
            ("code", COMMON_SETUP + "\nfrom src.preprocessing import DataPreprocessor\nX_tr_r, X_te_r, X_tr_s, X_te_s, y_tr, y_te, folds, prep = DataPreprocessor.load_processed_data(cfg)\nprint(f'Train shape: {X_tr_r.shape} | Test shape: {X_te_r.shape} | Folds: {len(folds)}')\nprint('Classes mapping:', {c: i for i, c in enumerate(prep.classes_)})"),
            ("code", "# Kiểm chứng tuyệt đối không trùng lặp giữa Train và Test\ntr_set = set(map(tuple, np.round(X_tr_r, 8)))\nte_set = set(map(tuple, np.round(X_te_r, 8)))\nprint('Số mẫu chung giữa Train và Test:', len(tr_set.intersection(te_set)))\n\n# Kiểm chứng bảo toàn tỷ lệ phân tầng\ndist_df = pd.DataFrame({\n    'Giống đậu': prep.classes_,\n    'Train Count': np.bincount(y_tr),\n    'Train %': np.bincount(y_tr) / len(y_tr) * 100,\n    'Test Count': np.bincount(y_te),\n    'Test %': np.bincount(y_te) / len(y_te) * 100,\n})\ndisplay(dist_df.round(2))"),
            ("code", "# Kiểm chứng StandardScaler chỉ fit trên tập Train\nprint('Max |mean(X_train_scaled)|:', np.max(np.abs(X_tr_s.mean(axis=0))))\nprint('Max |std(X_train_scaled) - 1|:', np.max(np.abs(X_tr_s.std(axis=0) - 1.0)))\nprint('Mean |mean(X_test_scaled)| (khác 0 chứng tỏ không fit trên Test):', np.mean(np.abs(X_te_s.mean(axis=0))))"),
        ],
        "03_knn.ipynb": [
            ("md", "# 03. Thực nghiệm thuật toán K-Nearest Neighbors (KNN – Tự cài đặt bằng NumPy)\n\nPhân tích kết quả 5-Fold Stratified CV trên 32 cấu hình chuẩn hóa + 3 cấu hình ablation không chuẩn hóa, kiểm chứng đối chiếu với Scikit-learn và đánh giá trên tập Test độc lập."),
            ("code", COMMON_SETUP + "\nknn_cv = pd.read_csv(resolve_path(cfg['paths']['experiments_dir']) / 'knn_cv_results.csv')\nfinal_res = load_json(resolve_path(cfg['paths']['metrics_dir']) / 'final_experiment_results.json')\nprint('Top 10 cấu hình KNN theo 5-Fold CV Macro-F1:')\ndisplay(knn_cv[knn_cv['experiment_group']=='grid_scaled'].sort_values('cv_macro_f1_mean', ascending=False).head(10))"),
            ("code", "print('Thực nghiệm Ablation – Ảnh hưởng của chuẩn hóa dữ liệu (Scaled vs Unscaled):')\nabl = knn_cv[knn_cv['experiment_group']=='ablation_unscaled'][['n_neighbors','metric','weights','cv_acc_mean','cv_macro_f1_mean']]\nsc_match = knn_cv[(knn_cv['experiment_group']=='grid_scaled') & (knn_cv['metric']=='euclidean') & (knn_cv['weights']=='distance') & (knn_cv['n_neighbors'].isin([5,7,11]))][['n_neighbors','cv_acc_mean','cv_macro_f1_mean']]\ncomp = abl.merge(sc_match, on='n_neighbors', suffixes=('_unscaled', '_scaled'))\ndisplay(comp)"),
            ("code", "print('Bộ tham số KNN tốt nhất:', final_res['best_hyperparameters']['KNN'])\nkm = final_res['tuned_test_results']['KNN']\nprint(f\"Test Accuracy: {km['accuracy']*100:.2f}% | Macro-F1: {km['macro_f1']*100:.2f}% | Train: {km['train_time_sec']:.4f}s | Infer: {km['inference_time_sec']:.4f}s\")\ndisplay(Image(filename=str(resolve_path(cfg['paths']['figures_dir']) / '08_knn_k_effect.png'), width=900))"),
        ],
        "04_svm.ipynb": [
            ("md", "# 04. Thực nghiệm thuật toán Support Vector Machine (SVM – Tự cài đặt SMO Dual + OvR)\n\nPhân tích ảnh hưởng của loại Kernel (`linear`, `poly`, `rbf`), tham số điều chuẩn `C`, tham số `gamma` và bậc đa thức `degree` qua 5-Fold Stratified CV."),
            ("code", COMMON_SETUP + "\nsvm_cv = pd.read_csv(resolve_path(cfg['paths']['experiments_dir']) / 'svm_cv_results.csv')\nfinal_res = load_json(resolve_path(cfg['paths']['metrics_dir']) / 'final_experiment_results.json')\nprint('Tổng số cấu hình SVM đã thử nghiệm:', len(svm_cv))\nprint('Top 10 cấu hình SVM theo 5-Fold CV Macro-F1:')\ndisplay(svm_cv.sort_values('cv_macro_f1_mean', ascending=False).head(10))"),
            ("code", "print('Bộ tham số SVM tốt nhất:', final_res['best_hyperparameters']['SVM'])\nsm = final_res['tuned_test_results']['SVM']\nprint(f\"Test Accuracy: {sm['accuracy']*100:.2f}% | Macro-F1: {sm['macro_f1']*100:.2f}% | ROC-AUC: {sm['roc_auc_ovr_macro']:.4f}\")\nprint('Chẩn đoán nội bộ SMO:', final_res['extra_diagnostics']['SVM'])\ndisplay(Image(filename=str(resolve_path(cfg['paths']['figures_dir']) / '09_svm_hyperparams_effect.png'), width=950))"),
        ],
        "05_decision_tree.ipynb": [
            ("md", "# 05. Thực nghiệm thuật toán Decision Tree (CART – Tự cài đặt từ đầu)\n\nPhân tích ảnh hưởng của độ sâu cây (`max_depth`), so sánh Gini vs Entropy, hiện tượng Overfitting, kiểm chứng bất biến chuẩn hóa, trực quan hóa cây và Feature Importance."),
            ("code", COMMON_SETUP + "\ndt_cv = pd.read_csv(resolve_path(cfg['paths']['experiments_dir']) / 'decision_tree_cv_results.csv')\nfinal_res = load_json(resolve_path(cfg['paths']['metrics_dir']) / 'final_experiment_results.json')\nprint('Top 10 cấu hình Decision Tree:')\ndisplay(dt_cv.sort_values('cv_macro_f1_mean', ascending=False).head(10))"),
            ("code", "print('Kiểm chứng bất biến chuẩn hóa (Raw vs Scaled):')\ndisplay(dt_cv[dt_cv['experiment_group']=='scaling_invariance_check'])\nprint('\\nCấu trúc top-3 tầng của Cây Quyết Định tốt nhất:')\nprint(final_res['extra_diagnostics']['Decision Tree']['tree_text_preview'])"),
            ("code", "fig_dir = resolve_path(cfg['paths']['figures_dir'])\ndisplay(Image(filename=str(fig_dir / '10_decision_tree_depth_effect.png'), width=900))\ndisplay(Image(filename=str(fig_dir / '10b_decision_tree_structure.png'), width=950))"),
        ],
        "06_random_forest.ipynb": [
            ("md", "# 06. Thực nghiệm thuật toán Random Forest (Tự cài đặt trên nền Decision Tree)\n\nPhân tích ảnh hưởng của số lượng cây (`n_estimators`), `max_depth`, `max_features`, đánh giá Out-of-Bag (OOB), Feature Importance và sự đánh đổi giữa độ chính xác với chi phí tính toán."),
            ("code", COMMON_SETUP + "\nrf_cv = pd.read_csv(resolve_path(cfg['paths']['experiments_dir']) / 'random_forest_cv_results.csv')\nfinal_res = load_json(resolve_path(cfg['paths']['metrics_dir']) / 'final_experiment_results.json')\nprint('Top 10 cấu hình Random Forest:')\ndisplay(rf_cv.sort_values('cv_macro_f1_mean', ascending=False).head(10))"),
            ("code", "rm = final_res['tuned_test_results']['Random Forest']\nprint('Best Random Forest params:', final_res['best_hyperparameters']['Random Forest'])\nprint(f\"Test Accuracy: {rm['accuracy']*100:.2f}% | Macro-F1: {rm['macro_f1']*100:.2f}% | OOB Acc: {final_res['extra_diagnostics']['Random Forest']['oob_score']*100:.2f}%\")\nfig_dir = resolve_path(cfg['paths']['figures_dir'])\ndisplay(Image(filename=str(fig_dir / '11_random_forest_estimators_effect.png'), width=900))\ndisplay(Image(filename=str(fig_dir / '14_feature_importance.png'), width=900))"),
        ],
        "07_mlp.ipynb": [
            ("md", "# 07. Thực nghiệm mô hình Deep Learning – Multi-Layer Perceptron (PyTorch)\n\nThử nghiệm 4 kiến trúc (`MLP-1` đến `MLP-4`), learning rate, batch size, optimizer (`Adam`, `SGD`, `AdamW`), hàm kích hoạt (`ReLU`, `Tanh`, `LeakyReLU`), Dropout, Early Stopping và Model Checkpoint. Mô hình tự chọn CUDA nếu khả dụng, nếu không sẽ chạy trên CPU. Trong mỗi fold, MLP lấy một phần validation phân tầng từ dữ liệu train để Early Stopping; fold bên ngoài chỉ dùng chấm điểm CV."),
            ("code", COMMON_SETUP + "\nmlp_cv = pd.read_csv(resolve_path(cfg['paths']['experiments_dir']) / 'mlp_cv_results.csv')\nfinal_res = load_json(resolve_path(cfg['paths']['metrics_dir']) / 'final_experiment_results.json')\nprint('Top 10 cấu hình MLP theo 5-Fold CV Macro-F1:')\ndisplay(mlp_cv.sort_values('cv_macro_f1_mean', ascending=False).head(10))"),
            ("code", "mm = final_res['tuned_test_results']['MLP']\ndm = final_res['extra_diagnostics']['MLP']\nprint('Best MLP params:', final_res['best_hyperparameters']['MLP'])\nprint(f\"Device: {dm['device']} | Params: {dm['n_parameters']:,} | Best Epoch: {dm['best_epoch']}/{dm['total_epochs_ran']}\")\nprint(f\"Test Accuracy: {mm['accuracy']*100:.2f}% | Macro-F1: {mm['macro_f1']*100:.2f}% | ROC-AUC: {mm['roc_auc_ovr_macro']:.4f}\")\nfig_dir = resolve_path(cfg['paths']['figures_dir'])\nfor fn in ['12_mlp_loss_curves.png', '13_mlp_accuracy_curves.png', '13b_mlp_hyperparams_ablation.png']:\n    display(Image(filename=str(fig_dir / fn), width=880))"),
        ],
        "08_model_comparison.ipynb": [
            ("md", "# 08. Tổng hợp So sánh Hiệu suất 5 Mô hình và Phân tích Sai số\n\nSo sánh toàn diện 5 thuật toán trên tập Test độc lập (`N = 2.709`): bảng tổng hợp, trước vs sau tối ưu, đối chiếu Scikit-learn, hiệu suất từng giống đậu, ma trận nhầm lẫn, ROC-AUC đa lớp và Learning Curve."),
            ("code", COMMON_SETUP + "\ntab_dir = resolve_path(cfg['paths']['tables_dir'])\nprint('=== BẢNG TỔNG HỢP HIỆU SUẤT 5 MÔ HÌNH ===')\ndisplay(pd.read_csv(tab_dir / 'model_comparison_summary.csv'))\nprint('=== SO SÁNH TRƯỚC VÀ SAU TỐI ƯU ===')\ndisplay(pd.read_csv(tab_dir / 'before_after_tuning.csv'))\nprint('=== ĐỐI CHIẾU THUẬT TOÁN TỰ CÀI ĐẶT VỚI SCIKIT-LEARN ===')\ndisplay(pd.read_csv(tab_dir / 'sklearn_verification.csv'))"),
            ("code", "pc_df = pd.read_csv(tab_dir / 'per_class_performance.csv')\npiv = pc_df.pivot(index='Giống đậu', columns='Thuật toán', values='F1-Score')[['KNN','SVM','Decision Tree','Random Forest','MLP']]\nprint('=== F1-SCORE THEO TỪNG GIỐNG ĐẬU ===')\ndisplay((piv * 100).round(2))"),
            ("code", "fig_dir = resolve_path(cfg['paths']['figures_dir'])\nfor fn in ['01_model_accuracy_comparison.png', '02_model_metrics_comparison.png', '04_confusion_matrices_normalized.png', '05_roc_curves_ovr.png', '15_learning_curves.png', '16_per_class_f1_scores.png']:\n    print('Biểu đồ:', fn)\n    display(Image(filename=str(fig_dir / fn), width=920))"),
        ],
    }

    written: List[Path] = []
    for name, cells in specs.items():
        path = NB_DIR / name
        nb = make_notebook(cells)
        with open(path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        written.append(path)
    print(f"Built {len(written)} notebooks in {NB_DIR}")
    return written


if __name__ == "__main__":
    build_all_notebooks()
