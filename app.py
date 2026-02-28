import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from PIL import Image
import io

# --- 页面配置 ---
st.set_page_config(page_title="小鼠创面分析系统", layout="wide")
st.title("🧬 糖尿病小鼠创面自动化分析平台")
st.markdown("本工具模拟 ImageJ 统计方法，自动计算创面面积、愈合率并生成统计图表。")

# --- 初始化 Session State ---
if 'results_df' not in st.session_state:
    st.session_state.results_df = pd.DataFrame(columns=['Group', 'Day', 'Area_cm2', 'Closure_Rate', 'Diameter_cm'])

# --- 侧边栏：参数设置 ---
with st.sidebar:
    st.header("⚙️ 图像处理参数")
    px_per_cm = st.number_input("标尺校准 (Pixels per cm)", value=100.0, help="请参考带标尺的照片计算：像素数/厘米数")
    
    st.subheader("颜色分割阈值 (HSV)")
    h_min = st.slider("Hue Min (色调最小值)", 0, 180, 0)
    h_max = st.slider("Hue Max (色调最大值)", 0, 180, 20)
    s_min = st.slider("Saturation Min (饱和度最小值)", 0, 255, 50)
    v_min = st.slider("Value Min (亮度最小值)", 0, 255, 50)
    
    st.info("提示：创面通常呈红色/褐色，Hue值较低(0-20)。")

# --- 函数定义：图像处理 ---
def process_wound_image(img_array, hsv_bounds, p_cm):
    # 转换颜色空间
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    lower = np.array([hsv_bounds[0], hsv_bounds[2], hsv_bounds[3]])
    upper = np.array([hsv_bounds[1], 255, 255])
    
    # 创建掩膜
    mask = cv2.inRange(hsv, lower, upper)
    # 降噪处理
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 轮廓检测
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, mask
    
    # 获取最大轮廓（创面）
    main_contour = max(contours, key=cv2.contourArea)
    pixel_area = cv2.contourArea(main_contour)
    
    # 物理计算
    real_area = pixel_area / (p_cm ** 2)
    # 等效直径 (cm) = 2 * sqrt(Area/pi)
    diameter = 2 * np.sqrt(real_area / np.pi)
    
    # 绘制预览图
    preview = img_array.copy()
    cv2.drawContours(preview, [main_contour], -1, (0, 255, 0), 3)
    
    return real_area, diameter, preview

# --- 主界面：数据录入 ---
tab1, tab2 = st.tabs(["📸 图像分析与上传", "📊 统计结果 (图bcd)"])

with tab1:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("数据输入")
        group_name = st.selectbox("选择/输入组名", ["Control", "GA/DAP", "GA/DAP-FGF", "GA/DAP-FGF-Mg"], index=0)
        day = st.selectbox("选择天数", [0, 3, 7, 10, 14])
        uploaded_file = st.file_uploader("上传创面照片", type=['jpg', 'png', 'jpeg'])

    if uploaded_file:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        
        area, diameter, preview_img = process_wound_image(img_array, (h_min, h_max, s_min, v_min), px_per_cm)
        
        with col2:
            st.subheader("识别预览")
            st.image(preview_img, caption=f"识别结果: {area:.4f} cm²", use_column_width=True)
            
            if st.button("确认并添加数据"):
                # 计算愈合率 (逻辑：同一组Day0作为基准)
                day0_area = st.session_state.results_df[(st.session_state.results_df['Group'] == group_name) & 
                                                       (st.session_state.results_df['Day'] == 0)]['Area_cm2']
                
                closure_rate = 0
                if day > 0 and not day0_area.empty:
                    d0 = day0_area.values[0]
                    closure_rate = ((d0 - area) / d0) * 100
                
                new_data = {
                    'Group': group_name,
                    'Day': day,
                    'Area_cm2': area,
                    'Closure_Rate': closure_rate,
                    'Diameter_cm': diameter
                }
                st.session_state.results_df = pd.concat([st.session_state.results_df, pd.DataFrame([new_data])], ignore_index=True)
                st.success("已添加到结果库")

    st.divider()
    st.subheader("当前原始数据表")
    st.dataframe(st.session_state.results_df)

# --- 主界面：图表展示 ---
with tab2:
    if st.session_state.results_df.empty:
        st.warning("请先在 Tab1 上传照片并点击确认。")
    else:
        # 准备绘图样式
        sns.set_theme(style="whitegrid")
        fig_bcd, axes = plt.subplots(1, 2, figsize=(15, 6))

        # --- 图c：愈合率折线图 (Wound Closure %) ---
        ax_c = axes[0]
        sns.lineplot(data=st.session_state.results_df, x='Day', y='Closure_Rate', hue='Group', 
                     marker='o', ax=ax_c, palette='viridis')
        ax_c.set_title("Wound Closure (%) over Time", fontsize=14)
        ax_c.set_ylabel("Wound Closure (%)")
        ax_c.set_ylim(0, 110)

        # --- 图d：第10天伤口长度柱状图 ---
        ax_d = axes[1]
        day10_data = st.session_state.results_df[st.session_state.results_df['Day'] == 10]
        
        if not day10_data.empty:
            sns.barplot(data=day10_data, x='Group', y='Diameter_cm', ax=ax_d, palette='muted')
            ax_d.set_title("Wound Length (cm) on Day 10", fontsize=14)
            ax_d.set_ylabel("Length (cm)")
            
            # 简单的统计学标注逻辑 (示例：Control vs Others)
            # 实际科研需多重比较，这里演示流程
            groups = day10_data['Group'].unique()
            if len(groups) > 1:
                st.info("注：统计学标注 (**, NS) 需要每组至少3个样本重复。")
        else:
            ax_d.text(0.5, 0.5, "缺乏 Day 10 数据", ha='center')

        plt.tight_layout()
        st.pyplot(fig_bcd)

        # --- 图b：模拟轮廓图 (示意性文字说明) ---
        st.divider()
        st.subheader("图b：创面轮廓演变示意 (Wound Area Outlines)")
        st.info("此功能建议将同一组不同日期的 Mask 叠加处理。在当前版本中，你可以手动导出上述预览图进行拼图。")

# --- 底部导出 ---
if not st.session_state.results_df.empty:
    csv = st.session_state.results_df.to_csv(index=False).encode('utf-8')
    st.download_button("📥 导出原始统计结果 (CSV)", data=csv, file_name='wound_results.csv', mime='text/csv')
