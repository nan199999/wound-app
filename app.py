import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from PIL import Image
import io
from streamlit_cropper import st_cropper # 新增插件

# --- 页面配置 ---
st.set_page_config(page_title="小鼠创面分析系统", layout="wide")
st.title("🧬 糖尿病小鼠创面分析平台 (带手动框选)")

# --- 初始化数据 ---
if 'results_df' not in st.session_state:
    st.session_state.results_df = pd.DataFrame(columns=['Group', 'Day', 'Area_cm2', 'Closure_Rate', 'Diameter_cm'])

# --- 侧边栏设置 ---
with st.sidebar:
    st.header("⚙️ 参数设置")
    px_per_cm = st.number_input("标尺校准 (Pixels per cm)", value=100.0)
    
    st.subheader("1. 识别区域控制")
    use_cropper = st.checkbox("启用手动框选区域", value=True, help="开启后可以用鼠标在图上画框")
    
    st.subheader("2. 颜色过滤 (HSV)")
    h_min = st.slider("Hue Min", 0, 180, 0)
    h_max = st.slider("Hue Max", 0, 180, 25)
    s_min = st.slider("Saturation Min", 0, 255, 60) # 提高饱和度过滤尾巴
    v_min = st.slider("Value Min", 0, 255, 40)

# --- 核心分析函数 ---
def process_wound_image(img_array, hsv_bounds, p_cm):
    # 转换颜色空间
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    lower = np.array([hsv_bounds[0], hsv_bounds[2], hsv_bounds[3]])
    upper = np.array([hsv_bounds[1], 255, 255])
    
    # 掩膜处理
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 寻找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, img_array
    
    # 取面积最大的轮廓
    main_contour = max(contours, key=cv2.contourArea)
    pixel_area = cv2.contourArea(main_contour)
    
    # 计算物理数值
    real_area = pixel_area / (p_cm ** 2)
    diameter = 2 * np.sqrt(real_area / np.pi)
    
    # 绘制预览
    preview = img_array.copy()
    cv2.drawContours(preview, [main_contour], -1, (0, 255, 0), 3)
    
    return real_area, diameter, preview

# --- 主界面 ---
tab1, tab2 = st.tabs(["📸 图像上传与框选", "📊 统计结果 (图bcd)"])

with tab1:
    col_input, col_preview = st.columns([1, 1])
    
    with col_input:
        group_name = st.selectbox("组别", ["Control", "GA/DAP", "GA/DAP-FGF", "GA/DAP-FGF-Mg"])
        day = st.selectbox("天数", [0, 3, 7, 10, 14])
        uploaded_file = st.file_uploader("上传创面照片", type=['jpg', 'png', 'jpeg', 'heic'])

    if uploaded_file:
        # 读取图片支持 HEIC
        from pillow_heif import register_heif_opener
        register_heif_opener()
        img = Image.open(uploaded_file).convert("RGB")
        
        # --- 手动框选环节 ---
        st.subheader("第一步：框选创面位置")
        if use_cropper:
            # 这里的裁剪会返回裁剪后的 PIL 图片
            cropped_img = st_cropper(img, realtime_update=True, box_color='#00FF00', aspect_ratio=None)
            final_img_array = np.array(cropped_img)
        else:
            final_img_array = np.array(img)
            st.image(img, caption="原图预览")

        # --- 自动识别环节 ---
        area, diameter, preview_out = process_wound_image(final_img_array, (h_min, h_max, s_min, v_min), px_per_cm)
        
        with col_preview:
            st.subheader("第二步：识别结果")
            st.image(preview_out, caption="绿色轮廓即为识别出的创面", use_container_width=True)
            st.metric("计算面积", f"{area:.4f} cm²")
            
            if st.button("✅ 确认并记录此数据"):
                # 计算愈合率
                day0_row = st.session_state.results_df[(st.session_state.results_df['Group'] == group_name) & (st.session_state.results_df['Day'] == 0)]
                closure = 0
                if day > 0 and not day0_row.empty:
                    d0_area = day0_row.iloc[0]['Area_cm2']
                    closure = ((d0_area - area) / d0_area) * 100
                
                new_row = {'Group': group_name, 'Day': day, 'Area_cm2': area, 'Closure_Rate': closure, 'Diameter_cm': diameter}
                st.session_state.results_df = pd.concat([st.session_state.results_df, pd.DataFrame([new_row])], ignore_index=True)
                st.success(f"已存入：{group_name} Day {day}")

with tab2:
    if st.session_state.results_df.empty:
        st.info("暂无数据，请先在第一页上传并确认。")
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # 图c：愈合率
        sns.lineplot(data=st.session_state.results_df, x='Day', y='Closure_Rate', hue='Group', marker='o', ax=ax1)
        ax1.set_title("Wound Closure Rate (%)")
        ax1.set_ylim(0, 110)
        
        # 图d：Day 10 统计图
        d10_df = st.session_state.results_df[st.session_state.results_df['Day'] == 10]
        if not d10_df.empty:
            sns.barplot(data=d10_df, x='Group', y='Diameter_cm', ax=ax2)
            ax2.set_title("Wound Diameter on Day 10 (cm)")
        
        st.pyplot(fig)
        st.dataframe(st.session_state.results_df)
