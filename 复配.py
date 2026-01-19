import streamlit as st
import pandas as pd
import numpy as np
import itertools
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import curve_fit
import io

# ==========================================
# 0. 基础配置与字体修复 (解决问题一：乱码)
# ==========================================
st.set_page_config(page_title="蛋白复配优化系统 Pro", layout="wide")


def set_chinese_font():
    """自动寻找可用的中文字体，解决绘图乱码"""
    # 常见中文字体列表 (Windows, Mac, Linux)
    candidates = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS', 'PingFang SC', 'Heiti TC',
                  'Noto Sans CJK SC']

    # 获取系统所有字体
    available_fonts = set([f.name for f in font_manager.fontManager.ttflist])

    found_font = None
    for font in candidates:
        if font in available_fonts:
            found_font = font
            break

    if found_font:
        plt.rcParams['font.sans-serif'] = [found_font]
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        return found_font
    else:
        # 如果实在没找到，回退到默认，并尝试手动指定字体路径(通常云端部署才需要)
        return None


# 初始化字体
font_used = set_chinese_font()


# ==========================================
# 1. 核心数学模型 (固定)
# ==========================================
def model_single(t, y0, a, b):
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    return y0 + a * (1.0 - np.exp(-b * t))


def model_double(t, y0, a1, b1, a2, b2):
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    return y0 + a1 * (1.0 - np.exp(-b1 * t)) + a2 * (1.0 - np.exp(-b2 * t))


def model_weibull(t, y0, a, k, n):
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    kt = np.maximum(k * t, 0.0)
    return y0 + a * (1.0 - np.exp(-np.power(kt, n)))


def fit_phase_data(t_data, y_data, model_func):
    try:
        y_min = np.min(y_data)
        y_max = np.max(y_data)
        amp = max(y_max - y_min, 0.1)

        if model_func == model_double:
            p0 = [y_min, amp * 0.7, 0.1, amp * 0.3, 0.01]
            bounds = ([0, 0, 0, 0, 0], [np.inf, np.inf, 5.0, np.inf, 5.0])
        elif model_func == model_weibull:
            p0 = [y_min, amp, 0.02, 1.0]
            bounds = ([0, 0, 0, 0.1], [np.inf, np.inf, 1.0, 10.0])
        else:
            p0 = [y_min, amp, 0.05]
            bounds = ([0, 0, 0], [np.inf, np.inf, 5.0])

        popt, pcov = curve_fit(model_func, t_data, y_data, p0=p0, bounds=bounds, maxfev=5000)
        return popt
    except:
        return None


# ==========================================
# 2. 数据加载
# ==========================================
@st.cache_data
def load_data(file):
    try:
        df = pd.read_csv(file, header=1)
        df = df.rename(columns={df.columns[0]: 'time'})
        df = df.dropna(subset=['time'])
        df['time'] = pd.to_numeric(df['time'], errors='coerce')

        protein_curves = {}
        cols = df.columns
        i = 1
        while i < len(cols):
            name = str(cols[i])
            if name.strip() != "" and "Unnamed" not in name:
                replicates = []
                for k in range(3):
                    if i + k < len(cols): replicates.append(cols[i + k])
                mean_curve = df[replicates].apply(pd.to_numeric, errors='coerce').mean(axis=1)
                if len(mean_curve) == len(df['time']):
                    protein_curves[name] = mean_curve.values
                i += 3
            else:
                i += 1
        return df['time'].values, protein_curves
    except:
        return None, None


# ==========================================
# 3. 侧边栏：设置与加权 (解决问题三：恢复加权)
# ==========================================
st.sidebar.title("🛠️ 参数设置面板")

# 3.1 数据上传
uploaded_file = st.sidebar.file_uploader("1. 上传CSV数据", type=["csv"])
default_file = "童志胜+水解度.csv"

if uploaded_file:
    time_x, all_proteins = load_data(uploaded_file)
else:
    try:
        time_x, all_proteins = load_data(default_file)
        if time_x is not None:
            st.sidebar.success(f"已加载默认数据")
    except:
        st.warning("👈 请先上传数据文件")
        st.stop()

# 3.2 蛋白黑名单
st.sidebar.markdown("---")
st.sidebar.caption("2. 蛋白筛选 (取消勾选以剔除)")
all_names = list(all_proteins.keys())
selected_names = st.sidebar.multiselect("参与计算的蛋白:", all_names, default=all_names)
active_proteins = {k: v for k, v in all_proteins.items() if k in selected_names}

if not active_proteins:
    st.error("请至少选择一种蛋白")
    st.stop()

# 3.3 权重设置 (恢复功能)
st.sidebar.markdown("---")
st.sidebar.caption("3. 评分权重设置 (用于综合排序)")
w_g = st.sidebar.slider("胃期权重 (Gastric 120min)", 0.0, 1.0, 0.3, 0.1)
w_i = st.sidebar.slider("肠期权重 (Intestinal Gain)", 0.0, 1.0, 0.3, 0.1)
w_f = st.sidebar.slider("终点权重 (Final 240min)", 0.0, 1.0, 0.4, 0.1)


# ==========================================
# 4. 计算逻辑 (含加权分)
# ==========================================
def run_screening(protein_dict, time_axis, w_g, w_i, w_f):
    results = []
    names = list(protein_dict.keys())

    try:
        idx_120 = np.where(time_axis == 120)[0][0]
        idx_125 = np.where(time_axis == 125)[0][0] if 125 in time_axis else idx_120 + 1
        idx_240 = np.where(time_axis == 240)[0][0]
    except:
        return pd.DataFrame()

    def calc_score(curve):
        return curve[idx_120], curve[idx_240] - curve[idx_125], curve[idx_240]

    # Single
    for p in names:
        g, i, f = calc_score(protein_dict[p])
        results.append(["Single", p, "100%", g, i, f])

    # 2-Mix (步长0.1)
    for p1, p2 in itertools.combinations(names, 2):
        for r1 in np.arange(0.1, 1.0, 0.1):
            r2 = 1.0 - r1
            curve = r1 * protein_dict[p1] + r2 * protein_dict[p2]
            g, i, f = calc_score(curve)
            results.append(["2-Mix", f"{p1} + {p2}", f"{r1:.1f}:{r2:.1f}", g, i, f])

    # 3-Mix (步长0.2)
    if len(names) >= 3:
        for p1, p2, p3 in itertools.combinations(names, 3):
            for r1 in np.arange(0.2, 1.0, 0.2):
                for r2 in np.arange(0.2, 1.0 - r1, 0.2):
                    r3 = 1.0 - r1 - r2
                    if r3 < 0.05: continue
                    curve = r1 * protein_dict[p1] + r2 * protein_dict[p2] + r3 * protein_dict[p3]
                    g, i, f = calc_score(curve)
                    results.append(["3-Mix", f"{p1} + {p2} + {p3}", f"{r1:.1f}:{r2:.1f}:{r3:.1f}", g, i, f])

    df = pd.DataFrame(results, columns=["Type", "Recipe", "Ratio", "Gastric_DH", "Intestinal_Gain", "Final_DH"])

    # 计算加权分
    df['Norm_G'] = df['Gastric_DH'] / df['Gastric_DH'].max()
    df['Norm_I'] = df['Intestinal_Gain'] / df['Intestinal_Gain'].max()
    df['Norm_F'] = df['Final_DH'] / df['Final_DH'].max()
    df['Total_Score'] = (w_g * df['Norm_G'] + w_i * df['Norm_I'] + w_f * df['Norm_F'])

    return df


with st.spinner("正在计算所有组合并评分..."):
    df_res = run_screening(active_proteins, time_x, w_g, w_i, w_f)

# ==========================================
# 5. 主界面：智能检索与筛选 (解决问题二：检索垃圾)
# ==========================================
st.title("🧪 蛋白复配优化系统")

# --- 筛选区 (Filter Section) ---
st.markdown("### 🔍 1. 智能筛选与查找")
col_f1, col_f2, col_f3 = st.columns([1, 1, 1])

with col_f1:
    # 筛选包含特定蛋白的配方
    filter_protein = st.selectbox("包含成分:", ["全部"] + sorted(all_names), help="只看包含这种蛋白的配方")

with col_f2:
    # 筛选最低总分
    min_score = st.slider("最低综合评分:", 0.0, 1.0, 0.0, 0.05)

with col_f3:
    # 排序方式
    sort_by = st.selectbox("排序依据:", ["Total_Score", "Final_DH", "Gastric_DH", "Intestinal_Gain"])

# 应用筛选
df_display = df_res.copy()
if filter_protein != "全部":
    df_display = df_display[df_display['Recipe'].str.contains(filter_protein)]
df_display = df_display[df_display['Total_Score'] >= min_score]
df_display = df_display.sort_values(sort_by, ascending=False).reset_index(drop=True)

# 展示数据表
st.caption(f"共找到 {len(df_display)} 个符合条件的配方 (已按 {sort_by} 排序)")
st.dataframe(
    df_display.style.background_gradient(subset=["Total_Score"], cmap="RdYlGn"),
    use_container_width=True,
    height=250
)

st.markdown("---")

# ==========================================
# 6. 绘图与拟合 (基于筛选结果)
# ==========================================
st.markdown("### 📈 2. 方案对比与拟合曲线")

# 准备绘图选项 (只从筛选后的结果中选，解决“几千个找不到”的问题)
# 限制显示数量，防止下拉框卡死，取前100个
top_options = df_display.head(100)
top_options['Label'] = top_options.apply(
    lambda x: f"#{x.name + 1} | {x['Recipe']} ({x['Ratio']}) | 分:{x['Total_Score']:.3f}", axis=1
)
options_map = dict(zip(top_options['Label'], top_options.index))

# 多选框
selected_labels = st.multiselect(
    "从上方筛选结果中选择方案进行作图 (最多10个):",
    options=top_options['Label'].tolist(),
    max_selections=10,
    help="列表仅显示上方表格中的前100名，请使用上方筛选器缩小范围"
)

if selected_labels:
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, len(selected_labels)))

    for idx, label in enumerate(selected_labels):
        row_idx = options_map[label]
        row = df_display.loc[row_idx]

        recipe_name = row['Recipe']
        ratio_str = row['Ratio']

        # 重建混合曲线
        if " + " in recipe_name:
            parts = recipe_name.split(" + ")
            ratios = [float(x) for x in ratio_str.split(":")]
            mix_curve = np.zeros_like(time_x)
            for p_name, r in zip(parts, ratios):
                mix_curve += active_proteins[p_name] * r
        else:
            mix_curve = active_proteins[recipe_name]

        # 分期拟合
        # 胃期 (0-120)
        mask_g = (time_x >= 0) & (time_x <= 120)
        t_g, y_g = time_x[mask_g], mix_curve[mask_g]

        # 肠期 (125-240)
        mask_i = (time_x >= 125) & (time_x <= 240)
        t_i, y_i = time_x[mask_i], mix_curve[mask_i]

        c = colors[idx]

        # 散点 (原始)
        ax.scatter(t_g, y_g, color=c, alpha=0.3, s=15)
        ax.scatter(t_i, y_i, color=c, alpha=0.3, s=15)

        # 拟合 - 胃期 (Double)
        popt_g = fit_phase_data(t_g, y_g, model_double)
        if popt_g is not None:
            t_smooth_g = np.linspace(0, 120, 100)
            y_smooth_g = model_double(t_smooth_g, *popt_g)
            ax.plot(t_smooth_g, y_smooth_g, color=c, linestyle='--', label=f"{recipe_name} ({ratio_str})")

        # 拟合 - 肠期 (Weibull) - 相对时间
        t_i_rel = t_i - 120
        popt_i = fit_phase_data(t_i_rel, y_i, model_weibull)
        if popt_i is not None:
            t_smooth_i_rel = np.linspace(5, 120, 100)
            y_smooth_i = model_weibull(t_smooth_i_rel, *popt_i)
            ax.plot(t_smooth_i_rel + 120, y_smooth_i, color=c, linestyle='-')

    # 美化图表
    ax.axvline(120, color='gray', linestyle=':', alpha=0.8)
    if font_used:
        ax.set_xlabel("时间 Time (min)", fontsize=12)
        ax.set_ylabel("水解度 DH (%)", fontsize=12)
        ax.set_title("动力学拟合对比 (虚线=胃期Double, 实线=肠期Weibull)", fontsize=14)
    else:
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("DH (%)")
        ax.set_title("Kinetics Fitting (Dash=Gastric, Solid=Intestinal)")

    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    ax.grid(True, alpha=0.2)
    st.pyplot(fig)
else:
    st.info("👈 请在左侧勾选方案以生成图表")