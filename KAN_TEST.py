# Converted from KAN_TEST.ipynb
# %%
# %%
from kan import *
import ast
import os
import re
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# =========================================================
# 1. 基础配置
# =========================================================
FILE_PATH = "raw_conditions_3.xlsx"
SAVE_MODEL_PATH = "best_pykan_delta_derivative_md.pth"
PREPROCESSED_CSV_PATH = "preprocessed_kan_input_dataset_3.csv"
PREPROCESSED_CSV_PATH_MATLAB = "preprocessed_kan_input_dataset_3_matlab.csv"  # MATLAB 导出的预处理后 CSV 文件路径
TRAIN_HISTORY_CSV_PATH = "kan_training_history.csv"
TRAIN_CURVE_FIG_PATH = "kan_training_curves.png"
PRED_SCATTER_FIG_PATH = "kan_test_prediction_scatter.png"
GRID_SEARCH_RESULTS_CSV_PATH = "kan_grid_search_results.csv"
RELATIVE_ERROR_ACCURACY_CSV_PATH = "kan_test_relative_error_accuracy.csv"
CSV_PATH_MATLAB = "preprocessed_raw_dataset_matlab.csv"  #  MATLAB 导出的 CSV 文件路径
RESULTS_PATH = "results5/"

SEED = 42
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15

# 阈值：
# 若 8 个输入量（4个变化量 + 4个导数量）都很接近0，则剔除该样本
EPS_DELTA = 1e-3
EPS_DERIV = 1e-3
# =========================================================
# 恢复稳态后的截断参数
# 当以下 8 个量连续 RECOVER_CONSEC_POINTS 个点都足够小，
# 就认为从该处开始进入恢复稳态区，后面的数据全部剔除
# =========================================================
REMOVE_RECOVERED_STEADY = False
RECOVER_CONSEC_POINTS = 20   # 连续多少个点满足条件才算恢复稳态

# 对变化量的阈值（可按你的量级再调）
RECOVER_THRESH = {
    "ddf_dt": 0.001,
    "ddV_dt": 0.001,
    "ddP_dt": 0.001,
    "ddQ_dt": 1e-6,
}

# 标幺基准值
# 若 sheet 内有 *_base 列，则优先使用列里的值
# 若没有，则使用这里的固定值
BASE_VALUES = {
    "f": 1.0,
    "V": 1.0,
    "P": 1.0,
    "Q": 0.0,
}

# pykan 参数
WIDTH = [8, 32, 32, 16, 8, 2]     # 8输入 -> 16隐藏 -> 32隐藏 -> 16隐藏 -> 8隐藏 -> 8隐藏 -> 2输出
# WIDTH = [8, 64, 32, 16, 8, 2]
# WIDTH = [8, 16, 8, 2]
GRID = 7
K = 3

# 训练参数
OPT = "Adam"          # "Adam" 或 "LBFGS"
STEPS = 2000
LR = 1e-2
# BATCH = 9216
BATCH = 4608
LAMB = 0.0

# 网格搜索参数
GRID_SEARCH_ENABLED = False
GRID_SEARCH_STEPS = 7000
GRID_SEARCH_LOG = 100
GRID_SEARCH_PARAM_GRID = {
    "width": [
        [8, 16, 8, 2],
        [8, 16, 16, 8, 2],
    ],
    "grid": [5, 7],
    "k": [3],
    "lr": [6e-3, 1e-2, 2e-2, 3e-2],
    "batch": [8192],
    "lamb": [1e-4],
}

PLOT_FIGURES = True
SAVE_FIGURES = True
SHOW_FIGURES = False
PLOT_RAW_DATA = True

# 修改2026/05/19：改为原始值，不再求变化量（delta），模型学习的就是从原始量到 M,D 的映射关系
FEATURE_COLUMNS = ["f", "V", "P", "Q", "df_dt", "dV_dt", "dP_dt", "dQ_dt"]
FEATURE_COLUMNS_NO_DERIV = ["f", "V", "P", "Q"]
LABEL_COLUMNS = ["M", "D"]
EXPORT_COLUMNS = ["case_name", "time"] + FEATURE_COLUMNS + LABEL_COLUMNS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device =", device)


# =========================================================
# 2. dtype / seed / device
# =========================================================
torch.set_default_dtype(torch.float64)
np.random.seed(SEED)
torch.manual_seed(SEED)



def log_progress(message):
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


# =========================================================
# 3. 列名映射
# =========================================================
COLUMN_ALIASES = {
    "time": ["time", "t", "时间", "采样时间"],

    "f": ["f", "freq", "frequency", "频率"],
    "V": ["V", "v", "voltage", "电压"],
    "P": ["P", "p", "active_power", "有功", "有功功率"],
    "Q": ["Q", "q", "reactive_power", "无功", "无功功率"],

    "f_base": ["f_base", "f_ref", "freq_base", "频率基准"],
    "V_base": ["V_base", "V_ref", "voltage_base", "电压基准"],
    "P_base": ["P_base", "P_ref", "active_power_base", "有功基准"],
    "Q_base": ["Q_base", "Q_ref", "reactive_power_base", "无功基准"],

    "M": ["M", "m", "inertia", "惯量", "等效惯量"],
    "D": ["D", "d", "damping", "阻尼", "阻尼系数"],
}


# =========================================================
# 4. 标准化器
# =========================================================
class StandardScalerTorch:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x: torch.Tensor):
        self.mean = x.mean(dim=0, keepdim=True)
        self.std = x.std(dim=0, keepdim=True)
        self.std[self.std < 1e-12] = 1.0
        return self

    def transform(self, x: torch.Tensor):
        return (x - self.mean) / self.std

    def inverse_transform(self, x: torch.Tensor):
        return x * self.std + self.mean


# =========================================================
# 5. 工具函数：找列
# =========================================================
def find_column(df_columns, alias_list):
    lower_map = {str(c).strip().lower(): c for c in df_columns}
    for alias in alias_list:
        key = alias.strip().lower()
        if key in lower_map:
            return lower_map[key]
    return None


# =========================================================
# 6. 从 sheet 名解析 M 和 D
#    支持：
#    M_2.5_D_0.8
#    case_M=2.5_D=0.8
# =========================================================
def parse_md_from_sheet_name(sheet_name):
    text = str(sheet_name)

    pattern_m = r"[Mm]\s*[_=]?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
    pattern_d = r"[Dd]\s*[_=]?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"

    m_match = re.search(pattern_m, text)
    d_match = re.search(pattern_d, text)

    if m_match and d_match:
        M = float(m_match.group(1))
        D = float(d_match.group(1))
        return M, D
    return None, None


# =========================================================
# 7. 提取标签 M, D
#    优先从列里取，失败后从 sheet 名取
# =========================================================
def extract_labels(df, sheet_name):
    col_M = find_column(df.columns, COLUMN_ALIASES["M"])
    col_D = find_column(df.columns, COLUMN_ALIASES["D"])

    M = None
    D = None

    if col_M is not None:
        s = pd.to_numeric(df[col_M], errors="coerce").dropna()
        if len(s) > 0:
            M = float(s.iloc[0])

    if col_D is not None:
        s = pd.to_numeric(df[col_D], errors="coerce").dropna()
        if len(s) > 0:
            D = float(s.iloc[0])

    if M is None or D is None:
        m2, d2 = parse_md_from_sheet_name(sheet_name)
        if M is None:
            M = m2
        if D is None:
            D = d2

    if M is None or D is None:
        raise ValueError(
            f"sheet '{sheet_name}' 无法提取标签 M,D。\n"
            f"请确保：\n"
            f"1) sheet里有 M/D 列；或\n"
            f"2) sheet名里有类似 M_2.5_D_0.8 的信息。"
        )

    return M, D

def find_recovered_steady_start(raw, recover_thresh, consec_points):
    """
    找到“恢复稳态区”的起始索引。
    条件：4个微分量连续 consec_points 个点都低于阈值。
    返回：
        idx_start : 恢复稳态区起点索引；若没找到则返回 None
    """

    steady_mask = (
        (raw["df_dt"].abs() < recover_thresh["df_dt"]) &
        (raw["dV_dt"].abs() < recover_thresh["dV_dt"]) &
        (raw["dP_dt"].abs() < recover_thresh["dP_dt"]) &
        (raw["dQ_dt"].abs() < recover_thresh["dQ_dt"])
    ).to_numpy()

    run_len = 0
    for i, flag in enumerate(steady_mask):
        if flag:
            run_len += 1
        else:
            run_len = 0

        # 一旦连续满足 consec_points 个点，
        # 恢复稳态区起点 = 当前点往前推 consec_points-1
        if run_len >= consec_points:
            return i - consec_points + 1

    return None

# =========================================================
# 8. 提取变化量和导数样本
#    每个保留时刻作为一个样本
# =========================================================
def extract_delta_derivative_samples_from_sheet(
    df,
    sheet_name,
    eps_delta=1e-3,
    eps_deriv=1e-3
):
    # 找输入列
    col_time = find_column(df.columns, COLUMN_ALIASES["time"])
    col_f = find_column(df.columns, COLUMN_ALIASES["f"])
    col_V = find_column(df.columns, COLUMN_ALIASES["V"])
    col_P = find_column(df.columns, COLUMN_ALIASES["P"])
    col_Q = find_column(df.columns, COLUMN_ALIASES["Q"])

    # 找输出列
    col_M = find_column(df.columns, COLUMN_ALIASES["M"])
    col_D = find_column(df.columns, COLUMN_ALIASES["D"])

    # 找基准列（可选）
    col_f_base = find_column(df.columns, COLUMN_ALIASES["f_base"])
    col_V_base = find_column(df.columns, COLUMN_ALIASES["V_base"])
    col_P_base = find_column(df.columns, COLUMN_ALIASES["P_base"])
    col_Q_base = find_column(df.columns, COLUMN_ALIASES["Q_base"])

    # 找case_id列（可选，MATLAB CSV专用）
    col_case_id = find_column(df.columns, ["case_id", "case", "工况ID"])

    missing = []
    if col_f is None:
        missing.append("f")
    if col_V is None:
        missing.append("V")
    if col_P is None:
        missing.append("P")
    if col_Q is None:
        missing.append("Q")

    if missing:
        raise ValueError(
            f"sheet '{sheet_name}' 缺少输入列: {missing}\n"
            f"当前列名: {list(df.columns)}"
        )

    # 时间列，若没有则用索引代替
    if col_time is None:
        time_series = np.arange(len(df), dtype=np.float64)
    else:
        time_series = pd.to_numeric(df[col_time], errors="coerce").to_numpy(dtype=np.float64)

    # 输入列
    raw = pd.DataFrame({
        "time": time_series,
        "f": pd.to_numeric(df[col_f], errors="coerce"),
        "V": pd.to_numeric(df[col_V], errors="coerce"),
        "P": pd.to_numeric(df[col_P], errors="coerce"),
        "Q": pd.to_numeric(df[col_Q], errors="coerce"),
    })

    # 基准列优先；没有就用固定基准
    if col_f_base is not None:
        raw["f_base"] = pd.to_numeric(df[col_f_base], errors="coerce")
    else:
        raw["f_base"] = BASE_VALUES["f"]

    if col_V_base is not None:
        raw["V_base"] = pd.to_numeric(df[col_V_base], errors="coerce")
    else:
        raw["V_base"] = BASE_VALUES["V"]

    if col_P_base is not None:
        raw["P_base"] = pd.to_numeric(df[col_P_base], errors="coerce")
    else:
        raw["P_base"] = BASE_VALUES["P"]

    if col_Q_base is not None:
        raw["Q_base"] = pd.to_numeric(df[col_Q_base], errors="coerce")
    else:
        raw["Q_base"] = BASE_VALUES["Q"]
    
    raw = raw.dropna().reset_index(drop=True)

    if len(raw) < 3:
        raise ValueError(f"sheet '{sheet_name}' 有效数据点太少，无法求导。")

    # 时间排序 + 去重
    # raw = raw.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

    if len(raw) < 3:
        raise ValueError(f"sheet '{sheet_name}' 去重后有效点太少，无法求导。")

    t = raw["time"].to_numpy(dtype=np.float64)

    # 如果时间不严格递增，就退化为等步长索引
    if np.any(np.diff(t) <= 0):
        t = np.arange(len(raw), dtype=np.float64)

    # 1) 变化量
    # 修改：直接把原始量当作变化量，后续模型学习的就是从原始量到 M,D 的映射关系

    f_arr = raw["f"].to_numpy(dtype=np.float64)
    V_arr = raw["V"].to_numpy(dtype=np.float64)
    P_arr = raw["P"].to_numpy(dtype=np.float64)
    Q_arr = raw["Q"].to_numpy(dtype=np.float64)

    # 2) 对变化量求导，使用safe_derivative_savgol函数求导
    if os.path.exists(CSV_PATH_MATLAB):
        raw["case_id"] = pd.to_numeric(df[col_case_id], errors="coerce")
        # 在一个csv文件中有多个case，每个case有一个case_id，求导时按case_id分开使用safe_derivative_savgol求导，最后再拼接起来
        df_cases = raw["case_id"].to_numpy(dtype=np.float64)
        df_dt_list = []
        dV_dt_list = []
        dP_dt_list = []
        dQ_dt_list = []
        for case_id in np.unique(df_cases):
            mask = df_cases == case_id
            t_case = t[mask]
            f_case = f_arr[mask]
            V_case = V_arr[mask]
            P_case = P_arr[mask]
            Q_case = Q_arr[mask]

            _, _, df_dt_case = safe_derivative_savgol(t_case, f_case)
            _, _, dV_dt_case = safe_derivative_savgol(t_case, V_case)
            _, _, dP_dt_case = safe_derivative_savgol(t_case, P_case)
            _, _, dQ_dt_case = safe_derivative_savgol(t_case, Q_case)

            df_dt_list.append(df_dt_case)
            dV_dt_list.append(dV_dt_case)
            dP_dt_list.append(dP_dt_case)
            dQ_dt_list.append(dQ_dt_case)
        df_dt = np.concatenate(df_dt_list)
        dV_dt = np.concatenate(dV_dt_list)
        dP_dt = np.concatenate(dP_dt_list)
        dQ_dt = np.concatenate(dQ_dt_list)
    else:
        t, _, df_dt = safe_derivative_savgol(t, f_arr)
        _, _, dV_dt = safe_derivative_savgol(t, V_arr)
        _, _, dP_dt = safe_derivative_savgol(t, P_arr)
        _, _, dQ_dt = safe_derivative_savgol(t, Q_arr)

    raw["df_dt"] = df_dt
    raw["dV_dt"] = dV_dt
    raw["dP_dt"] = dP_dt
    raw["dQ_dt"] = dQ_dt

    # 3) 过滤：若8个输入全都接近0，则剔除
    keep_mask = ~(
        ((raw["f"]-raw["f_base"]).abs() < eps_delta) &
        ((raw["V"]-raw["V_base"]).abs() < eps_delta) &
        ((raw["P"]-raw["P_base"]).abs() < eps_delta) &
        ((raw["Q"]-raw["Q_base"]).abs() < eps_delta) &
        (raw["df_dt"].abs() < eps_deriv) &
        (raw["dV_dt"].abs() < eps_deriv) &
        (raw["dP_dt"].abs() < eps_deriv) &
        (raw["dQ_dt"].abs() < eps_deriv)
    )

    raw_kept = raw.loc[keep_mask].reset_index(drop=True)

    # 3.5) 若检测到系统已恢复稳态，则把后面的数据全部截掉
    if REMOVE_RECOVERED_STEADY:
        steady_start_idx = find_recovered_steady_start(
            raw,
            recover_thresh=RECOVER_THRESH,
            consec_points=RECOVER_CONSEC_POINTS
        )

        if steady_start_idx is not None:
            raw_kept = raw.iloc[:steady_start_idx].reset_index(drop=True)

    M, D = extract_labels(df, sheet_name)

    X_sheet = raw_kept[FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    if os.path.exists(CSV_PATH_MATLAB):
        y_sheet = df[["M", "D"]].to_numpy(dtype=np.float64)
    else:
        y_sheet = np.tile(np.array([[M, D]], dtype=np.float64), (len(raw_kept), 1))

    # 增加工况信息，方便后面保存表格检查
    export_df = raw_kept[["time"] + FEATURE_COLUMNS].copy()

    export_df["case_name"] = sheet_name
    if os.path.exists(CSV_PATH_MATLAB):
        export_df["M"] = pd.to_numeric(df[col_M], errors="coerce")
        export_df["D"] = pd.to_numeric(df[col_D], errors="coerce")
    else:
        export_df["M"] = M
        export_df["D"] = D
    if col_case_id is not None:
        export_df["case_id"] = pd.to_numeric(df[col_case_id], errors="coerce")

    info = {
        "sheet_name": sheet_name,
        "raw_count": len(raw),
        "kept_count": len(raw_kept),
        "removed_count": len(raw) - len(raw_kept),
        "preview": raw_kept[FEATURE_COLUMNS].head(10),
        "source": "excel",
    }

    return X_sheet, y_sheet, info, export_df


# =========================================================
# 9. 从整个工作簿提取全部样本
# =========================================================
def build_dataset_from_workbook(file_path, eps_delta=1e-3, eps_deriv=1e-3):
    start_time = time.time()
    log_progress(f"开始读取工作簿结构: {file_path}")
    xls = pd.ExcelFile(file_path)
    sheet_names = xls.sheet_names
    total_sheets = len(sheet_names)
    log_progress(f"发现 {total_sheets} 个 sheet，开始逐个提取 8维样本")

    X_all = []
    y_all = []
    infos = []
    export_tables = []

    total_raw_count = 0
    total_kept_count = 0
    total_removed_count = 0

    for sheet_idx, sheet_name in enumerate(sheet_names, start=1):
        sheet_start_time = time.time()
        log_progress(f"[{sheet_idx}/{total_sheets}] 开始读取 sheet: {sheet_name}")
        df = pd.read_excel(xls, sheet_name=sheet_name)
        log_progress(
            f"[{sheet_idx}/{total_sheets}] 读取完成: {sheet_name}, "
            f"shape={df.shape}, 用时 {time.time() - sheet_start_time:.1f}s"
        )

        if df.shape[0] == 0 or df.shape[1] == 0:
            log_progress(f"[跳过] 空sheet: {sheet_name}")
            continue

        try:
            extract_start_time = time.time()
            log_progress(f"[{sheet_idx}/{total_sheets}] 开始提取样本: {sheet_name}")
            X_sheet, y_sheet, info, export_df = extract_delta_derivative_samples_from_sheet(
                df,
                sheet_name,
                eps_delta=eps_delta,
                eps_deriv=eps_deriv
            )
            infos.append(info)
            export_tables.append(export_df)

            if len(X_sheet) > 0:
                X_all.append(X_sheet)
                y_all.append(y_sheet)

            total_raw_count += info["raw_count"]
            total_kept_count += info["kept_count"]
            total_removed_count += info["removed_count"]

            log_progress(
                f"[成功] {sheet_name}: "
                f"原始 {info['raw_count']} 行, "
                f"保留 {info['kept_count']} 行, "
                f"剔除 {info['removed_count']} 行, "
                f"提取用时 {time.time() - extract_start_time:.1f}s, "
                f"累计保留 {total_kept_count} 行"
            )

        except Exception as e:
            log_progress(f"[跳过] {sheet_name} 提取失败: {e}")

    if len(X_all) == 0:
        raise ValueError("没有成功提取到任何有效样本。")

    log_progress("开始合并所有 sheet 的样本")
    X = torch.tensor(np.vstack(X_all), dtype=torch.float64)
    y = torch.tensor(np.vstack(y_all), dtype=torch.float64)

    log_progress("开始合并导出表")
    export_df_all = pd.concat(export_tables, axis=0, ignore_index=True)
    log_progress(
        "数据处理完成: "
        f"总原始 {total_raw_count} 行, "
        f"总保留 {total_kept_count} 行, "
        f"总剔除 {total_removed_count} 行, "
        f"总用时 {(time.time() - start_time) / 60:.1f} min"
    )

    return X, y, infos, export_df_all


def build_infos_from_preprocessed_table(export_df_all):
    infos = []
    for case_name, case_df in export_df_all.groupby("case_name", sort=False):
        infos.append({
            "sheet_name": case_name,
            "raw_count": len(case_df),
            "kept_count": len(case_df),
            "removed_count": 0,
            "preview": case_df[FEATURE_COLUMNS].head(10),
            "source": "cache",
        })
    return infos


def load_dataset_from_cache(cache_path):
    log_progress(f"发现预处理缓存，直接读取: {cache_path}")
    export_df_all = pd.read_csv(cache_path)

    missing_columns = [col for col in EXPORT_COLUMNS if col not in export_df_all.columns]
    if missing_columns:
        raise ValueError(
            f"缓存文件缺少必要列: {missing_columns}。"
            f"请删除 {cache_path} 后重新运行，以从 Excel 重建缓存。"
        )

    export_df_all = export_df_all[EXPORT_COLUMNS].copy()
    # X = torch.tensor(export_df_all[FEATURE_COLUMNS].to_numpy(dtype=np.float64), dtype=torch.float64)
    # 尝试不加求导数据，看看效果
    X = torch.tensor(export_df_all[FEATURE_COLUMNS].to_numpy(dtype=np.float64), dtype=torch.float64)
    y = torch.tensor(export_df_all[LABEL_COLUMNS].to_numpy(dtype=np.float64), dtype=torch.float64)
    infos = build_infos_from_preprocessed_table(export_df_all)

    log_progress(f"缓存读取完成: X={tuple(X.shape)}, y={tuple(y.shape)}")
    # 如果不存在CSV_PATH_MATLAB路径，且PLOT_RAW_DATA为True，则绘制从Excel预处理得到的原始数据曲线
    if PLOT_RAW_DATA and not os.path.exists(CSV_PATH_MATLAB):
        log_progress("开始绘制从 Excel 预处理得到的原始数据曲线")
        plot_raw_data_curves(infos, export_df_all)
    return X, y, infos, export_df_all

# ========================================================
#    从 MATLAB 导出的 CSV 文件读取数据,将读取到的数据保存为与从 Excel 预处理得到的数据格式完全一样，这样后续的流程完全一样
# ========================================================
def load_dataset_from_matlab_csv(csv_path, eps_delta=1e-3, eps_deriv=1e-3):
    log_progress(f"从 MATLAB 导出的 CSV 文件读取数据: {csv_path}")
    df = pd.read_csv(csv_path)
    log_progress(f"CSV 文件读取完成: shape={df.shape}")

    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError(f"CSV 文件 '{csv_path}' 是空的。")

    try:
        X, y, infos, export_df_all = extract_delta_derivative_samples_from_sheet(
            df,
            sheet_name="MATLAB_CSV",
            eps_delta=eps_delta,
            eps_deriv=eps_deriv
        )
        log_progress(f"从 MATLAB CSV 提取完成: X={X.shape}, y={y.shape}")

        # 保存为与 Excel 预处理完全一样的格式，方便后续流程使用
        export_df_all = export_df_all[EXPORT_COLUMNS + ["case_id"]].copy()

        log_progress(f"开始写入预处理缓存: {PREPROCESSED_CSV_PATH_MATLAB}")
        export_df_all.to_csv(PREPROCESSED_CSV_PATH_MATLAB, index=False)
        log_progress(f"预处理缓存已保存: {PREPROCESSED_CSV_PATH_MATLAB}")

        if PLOT_RAW_DATA:
            log_progress("开始绘制从 MATLAB CSV 提取的原始数据曲线")
            plot_raw_data_curves_from_matlab_csv(export_df_all)
        return PREPROCESSED_CSV_PATH_MATLAB
    except Exception as e:
        raise ValueError(f"从 MATLAB CSV 提取样本失败: {e}")


def load_or_build_dataset(file_path, cache_path, cache_path_2, eps_delta=1e-3, eps_deriv=1e-3):
    if os.path.exists(cache_path_2):
        matlab_csv_path = load_dataset_from_matlab_csv(cache_path_2, eps_delta, eps_deriv)
        return load_dataset_from_cache(matlab_csv_path)
    else:
        if os.path.exists(cache_path):
            return load_dataset_from_cache(cache_path)

    log_progress(f"未发现预处理缓存，将从 Excel 构建: {file_path}")
    X, y, infos, export_df_all = build_dataset_from_workbook(
        file_path,
        eps_delta=eps_delta,
        eps_deriv=eps_deriv
    )

    log_progress("开始整理预处理结果表")
    export_df_all = export_df_all[EXPORT_COLUMNS].copy()
    log_progress(f"预处理结果表整理完成: shape={export_df_all.shape}")

    log_progress(f"开始写入预处理缓存: {cache_path}")
    export_df_all.to_csv(cache_path, index=False)
    log_progress(f"预处理缓存已保存: {cache_path}")

    return X, y, infos, export_df_all

# ========================================================
# 9.5. 绘制原始数据的变化量和导数曲线
#       选取第一个sheet,中间的sheet,和最后一个sheet进行绘制，检查数据质量和预处理效果
# ========================================================
def plot_raw_data_curves(infos, export_df_all):
    if not PLOT_RAW_DATA:
        return

    if len(infos) == 0:
        log_progress("没有可用的样本信息来绘制原始数据曲线")
        return

    selected_infos = []
    if len(infos) >= 1:
        selected_infos.append(infos[0])  # 第一个sheet
    if len(infos) >= 3:
        selected_infos.append(infos[len(infos) // 2])  # 中间的sheet
    if len(infos) >= 2:
        selected_infos.append(infos[-1])  # 最后一个sheet

    for info in selected_infos:
        sheet_name = info["sheet_name"]
        case_df = export_df_all[export_df_all["case_name"] == sheet_name]

        # 绘制变化量和导数曲线,每个sheet单独一张图，这张图中有八个子图
        plt.figure(figsize=(30, 8))
        for col in FEATURE_COLUMNS:
            plt.subplot(2, 4, FEATURE_COLUMNS.index(col) + 1)
            plt.plot(case_df["time"], case_df[col], label=col)
            plt.title(f"{col}")
            plt.xlabel("Time")
            plt.ylabel("Value")
            plt.legend()
            plt.grid()
        plt.tight_layout()

        fig_path = f"raw_curves_{sheet_name}.png"
        if SAVE_FIGURES:
            plt.savefig(RESULTS_PATH + fig_path)
            log_progress(f"原始数据曲线已保存: {fig_path}")

        if SHOW_FIGURES:
            plt.show()
        else:
            plt.close()

# =========================================================
# 9.6. 绘制从matlab的csv文件中提取的原始数据的变化量和导数曲线
#      这部分数据只有一个sheet, 每个工况有一个case_id,选取case_id最小，中间和最大的那个工况绘制
def plot_raw_data_curves_from_matlab_csv(export_df_all):
    if not PLOT_RAW_DATA:
        return

    if export_df_all.shape[0] == 0:
        log_progress("没有可用的数据来绘制原始数据曲线")
        return

    case_ids = export_df_all["case_id"].unique()
    selected_case_ids = []
    if len(case_ids) >= 1:
        selected_case_ids.append(case_ids[0])  # 最小的case_id
    if len(case_ids) >= 3:
        selected_case_ids.append(case_ids[len(case_ids) // 2])  # 中间的case_id
    if len(case_ids) >= 2:
        selected_case_ids.append(case_ids[-1])  # 最大的case_id

    for case_id in selected_case_ids:
        case_df = export_df_all[export_df_all["case_id"] == case_id]

        # 绘制变化量和导数曲线,每个case单独一张图，这张图中有八个子图
        plt.figure(figsize=(30, 8))
        for col in FEATURE_COLUMNS:
            plt.subplot(2, 4, FEATURE_COLUMNS.index(col) + 1)
            plt.plot(case_df["time"], case_df[col], label=col)
            plt.title(f"{col}")
            plt.xlabel("Time")
            plt.ylabel("Value")
            plt.legend()
            plt.grid()
        plt.tight_layout()

        fig_path = f"raw_curves_case_{case_id}.png"
        if SAVE_FIGURES:
            plt.savefig(RESULTS_PATH + fig_path)
            log_progress(f"原始数据曲线已保存: {fig_path}")

        if SHOW_FIGURES:
            plt.show()
        else:
            plt.close()




# =========================================================
# 10. 数据集划分
# =========================================================
def split_dataset(X: torch.Tensor, y: torch.Tensor):
    n = X.shape[0]
    idx = torch.randperm(n)
    X = X[idx]
    y = y[idx]

    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    X_train = X[:n_train]
    y_train = y[:n_train]

    X_val = X[n_train:n_train + n_val]
    y_val = y[n_train:n_train + n_val]

    X_test = X[n_train + n_val:]
    y_test = y[n_train + n_val:]

    return X_train, y_train, X_val, y_val, X_test, y_test


# =========================================================
# 11. 指标
# =========================================================
def regression_metrics(y_true: torch.Tensor, y_pred: torch.Tensor, names=("M", "D")):
    results = {}
    for i, name in enumerate(names):
        yt = y_true[:, i]
        yp = y_pred[:, i]

        mae = torch.mean(torch.abs(yp - yt)).item()
        mse = torch.mean((yp - yt) ** 2).item()
        rmse = np.sqrt(mse)

        ss_res = torch.sum((yt - yp) ** 2)
        ss_tot = torch.sum((yt - torch.mean(yt)) ** 2)
        r2 = (1 - ss_res / (ss_tot + 1e-12)).item()

        results[name] = {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        }
    return results


def relative_error_accuracy_by_threshold(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    thresholds,
    names=("M", "D"),
):
    rows = []
    eps = 1e-12

    for i, name in enumerate(names):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        relative_error = torch.abs(yp - yt) / torch.clamp(torch.abs(yt), min=eps)
        total_count = yt.numel()

        for threshold in thresholds:
            correct_count = torch.sum(relative_error <= threshold).item()
            accuracy = correct_count / total_count if total_count > 0 else np.nan
            rows.append({
                "target": name,
                "threshold": threshold,
                "threshold_percent": threshold * 100,
                "correct_count": int(correct_count),
                "total_count": int(total_count),
                "accuracy": accuracy,
                "accuracy_percent": accuracy * 100 if not np.isnan(accuracy) else np.nan,
            })

    return pd.DataFrame(rows)


def result_value_to_float(value):
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    if isinstance(value, np.ndarray):
        return float(value.item())
    return float(value)


def save_training_history(results, csv_path):
    sequence_keys = [
        key
        for key, value in results.items()
        if isinstance(value, (list, tuple)) and len(value) > 0
    ]
    if not sequence_keys:
        log_progress("训练结果中没有可保存的逐步历史数据")
        return None

    max_len = max(len(results[key]) for key in sequence_keys)
    history = pd.DataFrame({"step": np.arange(max_len)})

    for key in sequence_keys:
        values = [result_value_to_float(value) for value in results[key]]
        history[key] = pd.Series(values)

    history.to_csv(RESULTS_PATH + csv_path, index=False)
    log_progress(f"训练过程数据已保存: {csv_path}")

    display_columns = [col for col in ["step", "train_loss", "test_loss", "reg"] if col in history.columns]
    if display_columns:
        print("\n========== Training History Preview ==========")
        print(history[display_columns].head(10))
        print("\n========== Training History Tail ==========")
        print(history[display_columns].tail(10))

    return history


def iter_grid_search_configs(param_grid):
    keys = list(param_grid.keys())

    def build_configs(index, current):
        if index == len(keys):
            yield current.copy()
            return

        key = keys[index]
        for value in param_grid[key]:
            current[key] = value
            yield from build_configs(index + 1, current)

    yield from build_configs(0, {})


def last_metric(results, key):
    if key not in results or len(results[key]) == 0:
        return np.nan
    return result_value_to_float(results[key][-1])


def train_kan_once(
    dataset,
    config,
    steps,
    log,
    run_name,
):
    log_progress(
        f"{run_name}: 初始化 KAN, "
        f"width={config['width']}, grid={config['grid']}, k={config['k']}, "
        f"lr={config['lr']}, batch={config['batch']}, lamb={config['lamb']}"
    )
    model = KAN(
        width=config["width"],
        grid=config["grid"],
        k=config["k"],
        seed=SEED,
        device=device,
        auto_save=False,
    )

    train_start_time = time.time()
    results = model.fit(
        dataset,
        opt=OPT,
        steps=steps,
        log=log,
        lr=config["lr"],
        batch=config["batch"],
        lamb=config["lamb"],
        loss_fn=nn.MSELoss(),
        update_grid=False,   # 先不更新 grid，避免 pykan 内部 lstsq 失败
    )
    elapsed_min = (time.time() - train_start_time) / 60
    log_progress(
        f"{run_name}: 训练完成, 用时 {elapsed_min:.1f} min, "
        f"train_loss={last_metric(results, 'train_loss'):.6g}, "
        f"val_loss={last_metric(results, 'test_loss'):.6g}"
    )
    return model, results, elapsed_min


def run_grid_search(dataset, param_grid, steps, results_csv_path):
    configs = list(iter_grid_search_configs(param_grid))
    total = len(configs)
    if total == 0:
        raise ValueError("GRID_SEARCH_PARAM_GRID 没有生成任何参数组合。")

    log_progress(f"开始网格搜索，共 {total} 组参数，每组训练 {steps} 步")
    search_rows = []
    best_row = None

    for index, config in enumerate(configs, start=1):
        run_name = f"GridSearch[{index}/{total}]"
        try:
            model, results, elapsed_min = train_kan_once(
                dataset=dataset,
                config=config,
                steps=steps,
                log=GRID_SEARCH_LOG,
                run_name=run_name,
            )
            row = {
                "rank_order": index,
                "status": "ok",
                "width": repr(config["width"]),
                "grid": config["grid"],
                "k": config["k"],
                "lr": config["lr"],
                "batch": config["batch"],
                "lamb": config["lamb"],
                "steps": steps,
                "train_loss": last_metric(results, "train_loss"),
                "val_loss": last_metric(results, "test_loss"),
                "reg": last_metric(results, "reg"),
                "elapsed_min": elapsed_min,
                "error": "",
            }
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            row = {
                "rank_order": index,
                "status": "failed",
                "width": repr(config["width"]),
                "grid": config["grid"],
                "k": config["k"],
                "lr": config["lr"],
                "batch": config["batch"],
                "lamb": config["lamb"],
                "steps": steps,
                "train_loss": np.nan,
                "val_loss": np.nan,
                "reg": np.nan,
                "elapsed_min": np.nan,
                "error": str(e),
            }
            log_progress(f"{run_name}: 失败，错误: {e}")

        search_rows.append(row)
        pd.DataFrame(search_rows).to_csv(results_csv_path, index=False)
        log_progress(f"网格搜索进度已保存: {results_csv_path}")

        if row["status"] == "ok" and not np.isnan(row["val_loss"]):
            if best_row is None or row["val_loss"] < best_row["val_loss"]:
                best_row = row
                log_progress(
                    f"当前最优参数更新: val_loss={row['val_loss']:.6g}, "
                    f"width={row['width']}, grid={row['grid']}, lr={row['lr']}"
                )

    if best_row is None:
        raise RuntimeError("所有网格搜索参数组合都训练失败。")

    search_df = pd.DataFrame(search_rows).sort_values(
        by=["status", "val_loss"],
        ascending=[False, True],
        na_position="last",
    )
    search_df.to_csv(results_csv_path, index=False)

    best_config = {
        "width": ast.literal_eval(best_row["width"]),
        "grid": int(best_row["grid"]),
        "k": int(best_row["k"]),
        "lr": float(best_row["lr"]),
        "batch": int(best_row["batch"]),
        "lamb": float(best_row["lamb"]),
    }

    print("\n========== Grid Search Top Results ==========")
    print(search_df[["width", "grid", "k", "lr", "batch", "lamb", "train_loss", "val_loss"]].head(10))
    log_progress(f"网格搜索完成，最优参数: {best_config}")
    return best_config, search_df


# =========================================================
# 12. 可选：生成演示工作簿
# =========================================================
def create_demo_workbook(file_path="demo_delta_derivative.xlsx"):
    writer = pd.ExcelWriter(file_path, engine="openpyxl")

    df1 = pd.DataFrame({
        "time": np.arange(8, dtype=np.float64),
        "f": [1.0000, 1.0002, 0.9980, 0.9960, 0.9975, 0.9992, 1.0001, 1.0000],
        "V": [1.0000, 0.9998, 0.9975, 0.9940, 0.9955, 0.9987, 0.9999, 1.0000],
        "P": [1.0000, 1.0001, 1.0150, 1.0300, 1.0220, 1.0080, 1.0003, 1.0000],
        "Q": [1.0000, 1.0000, 1.0060, 1.0120, 1.0090, 1.0035, 1.0002, 1.0000],
        "M": [2.50] * 8,
        "D": [0.80] * 8
    })
    df1.to_excel(writer, sheet_name="M_2.5_D_0.8", index=False)

    df2 = pd.DataFrame({
        "time": np.arange(10, dtype=np.float64),
        "f": [1.0000, 1.0001, 0.9995, 0.9970, 0.9955, 0.9962, 0.9978, 0.9990, 1.0000, 1.0000],
        "V": [1.0000, 1.0000, 0.9997, 0.9965, 0.9940, 0.9948, 0.9968, 0.9986, 1.0000, 1.0000],
        "P": [1.0000, 1.0002, 1.0040, 1.0180, 1.0280, 1.0220, 1.0120, 1.0045, 1.0000, 1.0000],
        "Q": [1.0000, 1.0001, 1.0025, 1.0080, 1.0115, 1.0090, 1.0055, 1.0020, 1.0000, 1.0000],
        "M": [3.20] * 10,
        "D": [1.10] * 10
    })
    df2.to_excel(writer, sheet_name="M_3.2_D_1.1", index=False)

    writer.close()
    print(f"\n演示数据已生成: {file_path}")

# ========================================================
# 13. 可选：使用 Savitzky-Golay 滤波器计算安全的导数，避免 np.gradient 在时间不均匀或数据噪声较大时产生异常值
# ======================================================== 
def safe_derivative_savgol(t, x, window_length=11, polyorder=3):
    """
    t: 时间数组，要求基本等间隔
    x: 信号
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)

    # 去除重复时间点
    t_unique, idx = np.unique(t, return_index=True)
    x_unique = x[idx]

    if len(t_unique) < window_length:
        raise ValueError("数据点太少，无法使用当前窗口长度。")

    # 检查时间步长是否基本均匀
    dt = np.mean(np.diff(t_unique))

    # 0阶：平滑后的信号
    x_smooth = savgol_filter(
        x_unique,
        window_length=window_length,
        polyorder=polyorder,
        deriv=0
    )

    # 1阶：导数
    dx_dt = savgol_filter(
        x_unique,
        window_length=window_length,
        polyorder=polyorder,
        deriv=1,
        delta=dt
    )

    return t_unique, x_smooth, dx_dt

# %%
# 主函数
def main():
    # 第一次测试可以取消注释
    # create_demo_workbook()
    # 然后把 FILE_PATH 改成 "demo_delta_derivative.xlsx"

    if os.path.exists(RESULTS_PATH):
        raise FileExistsError(
            f"结果目录 {RESULTS_PATH} 已存在。"
            f"请先检查里面的内容，确认没有重要数据后再删除该目录，以允许程序继续运行。"
        )
    else:
        os.makedirs(RESULTS_PATH, exist_ok=True)

    log_progress("开始构建训练数据集")
    X, y, infos, export_df_all = load_or_build_dataset(
        FILE_PATH,
        PREPROCESSED_CSV_PATH,
        CSV_PATH_MATLAB,
        eps_delta=EPS_DELTA,
        eps_deriv=EPS_DERIV
    )
    log_progress(f"训练数据集构建完成: X={tuple(X.shape)}, y={tuple(y.shape)}")

    print(f"\n预处理数据缓存文件: {PREPROCESSED_CSV_PATH}")
    print("\n预处理数据前10行预览：")
    print(export_df_all.head(10))

    print("\n========== 预处理效果预览 ==========")
    # for info in infos:
    #     print(f"\nSheet: {info['sheet_name']}")
    #     print(f"原始行数: {info['raw_count']}")
    #     print(f"保留行数: {info['kept_count']}")
    #     print(f"剔除行数: {info['removed_count']}")
    #     print("前几行 8维样本：")
    #     print(info["preview"])

    print("\n总样本数 =", X.shape[0])
    print("输入维度 =", X.shape[1])
    print("输出维度 =", y.shape[1])

    # 划分
    log_progress("开始划分 train/val/test")
    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(X, y)
    log_progress("数据集划分完成")

    print(f"\ntrain size = {len(X_train)}")
    print(f"val size   = {len(X_val)}")
    print(f"test size  = {len(X_test)}")
    # %%
    # 标准化
    log_progress("开始标准化数据")
    x_scaler = StandardScalerTorch().fit(X_train)
    y_scaler = StandardScalerTorch().fit(y_train)

    X_train_s = x_scaler.transform(X_train)
    X_val_s = x_scaler.transform(X_val)
    X_test_s = x_scaler.transform(X_test)

    y_train_s = y_scaler.transform(y_train)
    y_val_s = y_scaler.transform(y_val)
    y_test_s = y_scaler.transform(y_test)
    log_progress("标准化完成")

    # pykan 数据字典
    log_progress(f"开始把训练/验证数据移动到 {device}")
    dataset = {
        "train_input": X_train_s.to(device),
        "train_label": y_train_s.to(device),
        "test_input": X_val_s.to(device),    # fit过程里作为验证集监控
        "test_label": y_val_s.to(device),
    }
    log_progress("训练/验证数据已准备完成")

    default_config = {
        "width": WIDTH,
        "grid": GRID,
        "k": K,
        "lr": LR,
        "batch": BATCH,
        "lamb": LAMB,
    }

    if GRID_SEARCH_ENABLED:
        final_config, grid_search_df = run_grid_search(
            dataset=dataset,
            param_grid=GRID_SEARCH_PARAM_GRID,
            steps=GRID_SEARCH_STEPS,
            results_csv_path=GRID_SEARCH_RESULTS_CSV_PATH,
        )
    else:
        final_config = default_config
        grid_search_df = None
        log_progress("未启用网格搜索，使用默认训练参数")

    log_progress(f"开始使用最终参数训练模型: {final_config}")
    model, results, final_train_elapsed_min = train_kan_once(
        dataset=dataset,
        config=final_config,
        steps=STEPS,
        log=1,
        run_name="FinalTrain",
    )
    log_progress(f"最终训练完成，用时 {final_train_elapsed_min:.1f} min")
    training_history = save_training_history(results, TRAIN_HISTORY_CSV_PATH)
    # %%
    # 真正 test 集评估
    log_progress("开始 test 集评估")
    model.eval()
    with torch.no_grad():
        y_test_pred_s = model(X_test_s.to(device)).cpu()
    log_progress("test 集预测完成")

    y_test_pred = y_scaler.inverse_transform(y_test_pred_s)
    y_test_true = y_test

    metrics = regression_metrics(y_test_true, y_test_pred, names=("M", "D"))

    print("\n========== Final Test Metrics ==========")
    for name, vals in metrics.items():
        print(
            f"{name}: "
            f"MAE={vals['MAE']:.6f}, "
            f"RMSE={vals['RMSE']:.6f}, "
            f"R2={vals['R2']:.6f}"
        )

    relative_error_thresholds = [0.01, 0.02, 0.05, 0.10, 0.20]
    relative_error_accuracy_df = relative_error_accuracy_by_threshold(
        y_test_true,
        y_test_pred,
        relative_error_thresholds,
        names=("M", "D"),
    )
    relative_error_accuracy_df.to_csv(RESULTS_PATH + RELATIVE_ERROR_ACCURACY_CSV_PATH, index=False)

    print("\n========== Relative Error Accuracy ==========")
    print("target threshold accuracy correct/total")
    for _, row in relative_error_accuracy_df.iterrows():
        print(
            f"{row['target']:<6} "
            f"{row['threshold_percent']:>5.1f}% "
            f"{row['accuracy_percent']:>8.2f}% "
            f"{int(row['correct_count'])}/{int(row['total_count'])}"
        )
    log_progress(f"相对误差正确率已保存: {RESULTS_PATH + RELATIVE_ERROR_ACCURACY_CSV_PATH}")
    # %%
    # 画训练曲线
    if PLOT_FIGURES and "train_loss" in results and "test_loss" in results:
        fig, ax = plt.subplots(figsize=(8, 5))
        plt.plot(results["train_loss"], label="train_loss")
        plt.plot(results["test_loss"], label="val_loss")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        plt.title("pykan training curves")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        if SAVE_FIGURES:
            fig.savefig(RESULTS_PATH + TRAIN_CURVE_FIG_PATH, dpi=200, bbox_inches="tight")
            log_progress(f"训练曲线图已保存: {RESULTS_PATH + TRAIN_CURVE_FIG_PATH}")
        if SHOW_FIGURES:
            plt.show()
        plt.close(fig)

    # 画预测散点
    if PLOT_FIGURES:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for i, name in enumerate(["M", "D"]):
            axes[i].scatter(
                y_test_true[:, i].numpy(),
                y_test_pred[:, i].numpy(),
                alpha=0.7
            )
            axes[i].set_xlabel(f"True {name}")
            axes[i].set_ylabel(f"Predicted {name}")
            axes[i].set_title(f"{name}: True vs Predicted")
            axes[i].grid(True)
        plt.tight_layout()
        if SAVE_FIGURES:
            fig.savefig(RESULTS_PATH + PRED_SCATTER_FIG_PATH, dpi=200, bbox_inches="tight")
            log_progress(f"测试集预测散点图已保存: {RESULTS_PATH + PRED_SCATTER_FIG_PATH}")
        if SHOW_FIGURES:
            plt.show()
        plt.close(fig)
    # %%
    # 保存模型
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "x_mean": x_scaler.mean,
        "x_std": x_scaler.std,
        "y_mean": y_scaler.mean,
        "y_std": y_scaler.std,
        "config": {
            "width": final_config["width"],
            "grid": final_config["grid"],
            "k": final_config["k"],
            "lr": final_config["lr"],
            "batch": final_config["batch"],
            "lamb": final_config["lamb"],
            "steps": STEPS,
            "eps_delta": EPS_DELTA,
            "eps_deriv": EPS_DERIV,
            "base_values": BASE_VALUES,
            "seed": SEED,
            "grid_search_enabled": GRID_SEARCH_ENABLED,
            "grid_search_results_csv": GRID_SEARCH_RESULTS_CSV_PATH if GRID_SEARCH_ENABLED else None,
        }
    }
    torch.save(checkpoint, RESULTS_PATH + SAVE_MODEL_PATH)
    print(f"\n模型已保存到: {RESULTS_PATH + SAVE_MODEL_PATH}")

if __name__ == "__main__":
    main()