import streamlit as st
import cv2
import numpy as np
from PIL import Image

def detect_edges(gray):
    """
    Gradient magnitude edge detection.
    """
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(magnitude, 40, 255, cv2.THRESH_BINARY)
    return binary

def score_box(x, y, w, h, img_w, img_h, min_sz, max_sz):
    """
    Scoring heuristics for floor boxes.
    """
    cx = x + w / 2
    cy = y + h / 2
    rel_x = cx / img_w
    rel_y = cy / img_h
    aspect_ratio = w / h if h > 0 else 0
    
    score = 0
    
    if w < min_sz or w > max_sz or h < min_sz or h > max_sz:
        return None
    score += 20
    
    # Width >= Height check
    if w < h * 0.95:
        return None
    score += 30
    
    aspect_diff = abs(1 - aspect_ratio)
    if aspect_diff < 0.2:
        score += 30
    elif aspect_diff < 0.35:
        score += 15
    else:
        return None
        
    if rel_y >= 0.65 and 0.35 < rel_x < 0.65:
        score += 40
    elif rel_y >= 0.6:
        score += 20
    elif rel_y >= 0.5:
        score += 10
        
    if rel_x < 0.2 or rel_x > 0.8:
        score -= 20
        
    return {
        'x': x, 'y': y, 'w': w, 'h': h,
        'maxX': x + w, 'maxY': y + h,
        'aspectRatio': aspect_ratio,
        'score': score
    }

def refine_box_morphology(image_np, candidate):
    """
    Crops the candidate, performs morphology to find H/V lines, 
    and returns a refined bounding box.
    """
    x, y, w, h = candidate['x'], candidate['y'], candidate['w'], candidate['h']
    
    # 1. Crop with padding
    pad = 10
    h_img, w_img = image_np.shape[:2]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    
    crop = image_np[y1:y2, x1:x2]
    if crop.size == 0: return candidate # specific failure case
    
    # Convert crop to binary
    gray_crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    
    # Adaptive threshold to handle different lighting in the crop
    thresh = cv2.adaptiveThreshold(gray_crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)

    # 2. Morphology: Close gaps
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    # 3. Extract Horizontal and Vertical Lines specifically
    # Determine scale for line detection (usually image width / 20 or similar)
    # Since we are in a small crop, we use a smaller fixed size or ratio
    scale = 15 
    if w > 0:
        h_size = max(1, w // scale)
        v_size = max(1, h // scale)
    else:
        h_size, v_size = 3, 3

    # Horizontal Structure
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_size, 1))
    h_mask = cv2.morphologyEx(closed, cv2.MORPH_OPEN, h_kernel)
    
    # Vertical Structure
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_size))
    v_mask = cv2.morphologyEx(closed, cv2.MORPH_OPEN, v_kernel)
    
    # Combine H and V
    grid_mask = cv2.add(h_mask, v_mask)
    
    # Dilate slightly to connect corners
    grid_mask = cv2.dilate(grid_mask, kernel_close, iterations=1)

    # 4. Find new bounding box on the refined mask
    contours, _ = cv2.findContours(grid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find largest contour by area
        best_cnt = max(contours, key=cv2.contourArea)
        rx, ry, rw, rh = cv2.boundingRect(best_cnt)
        
        # Translate back to global coordinates
        final_x = x1 + rx
        final_y = y1 + ry
        
        return {
            'x': final_x, 'y': final_y, 'w': rw, 'h': rh,
            'maxX': final_x + rw, 'maxY': final_y + rh,
            'score': candidate['score'], # Keep original score
            'diagonal': np.sqrt(rw**2 + rh**2)
        }
    
    # If refinement fails, return original with diagonal added
    candidate['diagonal'] = np.sqrt(candidate['w']**2 + candidate['h']**2)
    return candidate

def run_detection(image, min_sz, max_sz, use_edge):
    img_np = np.array(image)
    if img_np.shape[-1] == 4:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2RGB)
    
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    
    binary = None
    if use_edge:
        binary = detect_edges(gray)
    else:
        _, binary = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)
        
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        result = score_box(x, y, w, h, width, height, min_sz, max_sz)
        if result:
            candidates.append(result)
            
    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates[:10], img_np

def draw_refined_result(image_np, candidate):
    """
    Draws the refined box and annotates dimensions.
    """
    img_draw = image_np.copy()
    
    # Color for the final refined box (Cyan/Teal)
    color = (0, 255, 255) 
    text_color = (0, 255, 0)
    
    x, y, w, h = int(candidate['x']), int(candidate['y']), int(candidate['w']), int(candidate['h'])
    max_x, max_y = int(candidate['maxX']), int(candidate['maxY'])
    
    # 1. Draw the box
    cv2.rectangle(img_draw, (x, y), (max_x, max_y), color, 3)
    
    # 2. Draw Corners
    corners = [(x, y), (max_x, y), (max_x, max_y), (x, max_y)]
    for cx, cy in corners:
        cv2.circle(img_draw, (cx, cy), 6, (255, 0, 0), -1)

    # 3. Annotate Dimensions (Width and Height)
    # Width Arrow
    cv2.arrowedLine(img_draw, (x, y - 10), (max_x, y - 10), text_color, 2, tipLength=0.05)
    cv2.arrowedLine(img_draw, (max_x, y - 10), (x, y - 10), text_color, 2, tipLength=0.05)
    cv2.putText(img_draw, f"{w}px", (x + w//2 - 20, y - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
    
    # Height Arrow
    cv2.arrowedLine(img_draw, (max_x + 10, y), (max_x + 10, max_y), text_color, 2, tipLength=0.05)
    cv2.arrowedLine(img_draw, (max_x + 10, max_y), (max_x + 10, y), text_color, 2, tipLength=0.05)
    cv2.putText(img_draw, f"{h}px", (max_x + 20, y + h//2), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
                
    return img_draw

# --- Streamlit UI ---

st.set_page_config(layout="wide", page_title="Refined Floor Box Detector")

st.markdown("""
    <h1 style='text-align: center; color: #34d399;'>Refined Floor Box Detector</h1>
    <p style='text-align: center; color: #9ca3af;'>Morphology + H/V Contour Analysis</p>
""", unsafe_allow_html=True)

# Controls
st.sidebar.header("Settings")
min_size = st.sidebar.slider("Min Size (px)", 30, 150, 40)
max_size = st.sidebar.slider("Max Size (px)", 100, 400, 200)

col1, col2 = st.columns(2)

result1 = None
result2 = None

def process_and_refine(upload, key_suffix):
    if upload is not None:
        image = Image.open(upload)
        
        # 1. Initial Detection (Try both methods, pick best)
        cands_a, img_np = run_detection(image, min_size, max_size, False)
        cands_b, _ = run_detection(image, min_size, max_size, True)
        
        best_cand = None
        
        # Compare best scores from both methods
        top_a = cands_a[0] if cands_a else None
        top_b = cands_b[0] if cands_b else None
        
        if top_a and not top_b: best_cand = top_a
        elif top_b and not top_a: best_cand = top_b
        elif top_a and top_b:
            best_cand = top_a if top_a['score'] >= top_b['score'] else top_b
            
        final_result = None
        processed_img = np.array(image)
        
        # 2. Refinement Step
        if best_cand:
            # Run the crop -> morphology -> H/V contour logic
            refined = refine_box_morphology(img_np, best_cand)
            processed_img = draw_refined_result(img_np, refined)
            final_result = refined
            
        return processed_img, final_result
    return None, None

# --- Column 1 ---
with col1:
    st.subheader("Image 1")
    file1 = st.file_uploader("Upload Image 1", type=['png', 'jpg', 'jpeg'], key="u1")
    img1_disp, res1 = process_and_refine(file1, "1")
    
    if img1_disp is not None:
        st.image(img1_disp, use_container_width=True)
        if res1:
            st.info(f"Final Size: {int(res1['w'])}×{int(res1['h'])}px")
            result1 = res1

# --- Column 2 ---
with col2:
    st.subheader("Image 2")
    file2 = st.file_uploader("Upload Image 2", type=['png', 'jpg', 'jpeg'], key="u2")
    img2_disp, res2 = process_and_refine(file2, "2")
    
    if img2_disp is not None:
        st.image(img2_disp, use_container_width=True)
        if res2:
            st.info(f"Final Size: {int(res2['w'])}×{int(res2['h'])}px")
            result2 = res2

# --- Comparison Section ---
if result1 and result2:
    st.markdown("---")
    st.subheader("Size Ratios (Image 1 / Image 2)")
    
    width_ratio = result1['w'] / result2['w']
    height_ratio = result1['h'] / result2['h']
    diag_ratio = result1['diagonal'] / result2['diagonal']
    area_ratio = (result1['w'] * result1['h']) / (result2['w'] * result2['h'])
    
    c1, c2, c3, c4 = st.columns(4)
    
    with c1:
        st.metric("Width Ratio", f"{width_ratio:.3f}")
    with c2:
        st.metric("Height Ratio", f"{height_ratio:.3f}")
    with c3:
        st.metric("Diagonal Ratio", f"{diag_ratio:.3f}")
    with c4:
        st.metric("Area Ratio", f"{area_ratio:.3f}")