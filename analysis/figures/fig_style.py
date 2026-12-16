# -*- coding: utf-8 -*-
"""圖表樣式模組：字級、色盤、尺寸集中在這裡，全專案共用。

用法：每支畫圖腳本開頭
    import sys; sys.path.insert(0, "code")
    from fig_style import apply_mpl_standards, WONG, MM
    apply_mpl_standards()

為什麼要集中：字級與色盤散在各腳本裡，改一次要開十幾個檔案，而且必定漏掉一兩張，
到組稿時才發現字級不一致。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4          # 公釐轉英吋

# 期刊單欄寬 90 mm、雙欄寬 183 mm。中文工作稿一律用 183 mm，
# 版面寬度 166 mm，縮放後 8.3 pt 仍在 7.5 pt 以上，符合多數期刊下限。
W_FULL, W_HALF = 183 * MM, 90 * MM

# Wong 色盤：對色覺缺陷友善，期刊常見建議
WONG = {
    "black":      "#000000",
    "orange":     "#E69F00",
    "skyblue":    "#56B4E9",
    "green":      "#009E73",
    "yellow":     "#F0E442",
    "blue":       "#0072B2",
    "vermillion": "#D55E00",
    "purple":     "#CC79A7",
}

# 序數色盤：面積級、強度級這種有順序的分層用它，不要用 Wong 的類別色
SEQ_3 = ["#E0A100", "#E1590A", "#8E2800"]

# ---------------------------------------------------------------------------
# 語意色表（v11 起）：同一顏色在全稿只代表一件事；同一件事在每張圖都用同一顏色。
# 色相用 Okabe–Ito 八色，色覺缺陷模擬下兩兩可分（code/color_audit.py 檢查）。
# 八色用完後，其餘區分一律用黑／灰 + 記號形狀、實心／空心、線型或填充樣式，不再借用別組顏色。
SEM = {
    # 產品
    "chm_v1":        "#7a7a7a",   # CHM v1（灰）
    "chm_v2":        "#D55E00",   # CHM v2（朱紅）；由 v2 推得的量（修正後 v2、v2 漏測率尺度）同色
    "gfch":          "#000000",   # 30 m 全球森林冠高圖（黑；所在像元＝實心，3×3 最大值＝空心）
    # 取像季節
    "leafoff":       "#0072B2",   # 依月曆規則的落葉期取像（藍）
    "other_month":   "#9a9a9a",   # 其他取像月份（灰，空心記號）
    # 葉性
    "deciduous":     "#E69F00",   # 落葉樹（橙）
    "evergreen":     "#009E73",   # 常綠樹（藍綠）
    # 建築旗標
    "sunward":       "#CC79A7",   # 太陽方位側建築旗標（紫紅）
    "antisolar":     "#56B4E9",   # 反太陽方位建築（天藍，負對照）
    "noflag":        "#e6e6e6",   # 無建築旗標（淺灰，長條加黑邊）
    # 參照與模型（不占色相：黑／灰 + 記號）
    "reference":     "#000000",   # 清冊、光達、一比一線、模型（黑）
    "model":         "#000000",
    "neutral":       "#7a7a7a",
    # 漏測歸因的六個原因群組（v12 起；建築與取像沿用同義的顏色，地形為白底點狀填充）
    "attr_tree":      "#8C510A",   # 樹木本身（樹高、胸徑、葉性、樹種）
    "attr_age":       "#F0E442",   # 樹齡（栽植年）
    "attr_density":   "#88CCEE",   # 樹木密度
    "attr_buildings": "#CC79A7",   # 建築（＝太陽方位側建築旗標同色系）
    "attr_terrain":   "#FFFFFF",   # 地形（白底、點狀填充）
    "attr_acquisition": "#0072B2", # 取像（＝落葉期取像同色）
    # 同城取像月份對比的邊界距離（v14 起；由深到淺＝限制愈嚴）
    "dist_all":       "#332288",   # 全部樹木（靛）
    "dist_1000":      "#882255",   # 兩組最近距離 ≤1,000 m（酒紅）
    "dist_500":       "#999933",   # ≤500 m（橄欖）
    "dist_250":       "#DDCC77",   # ≤250 m（沙）
    # 連續色階
    "cmap_height":   "Greens",    # 冠層高度（公尺）
    "cmap_detection": "YlOrRd_r", # 偵測率（比例）；深紅＝偵測率低，與舊版漏測率色階同義
    "cmap_count":    "Greys",     # 計數（株數、網格數）
}
# 城市或分組之間沒有固定語意時用的黑灰階 + 記號（例：栽植年四城、邊界距離三級）
GREYS_4 = ["#000000", "#505050", "#8a8a8a", "#c4c4c4"]
MARKERS_4 = ["o", "s", "^", "D"]

FS_BODY = 8.3          # 軸標籤、圖例、註記
FS_TITLE = 9.5         # 面板標題（a、b、c）


def apply_mpl_standards():
    """全域樣式。每支畫圖腳本開頭呼叫一次。"""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS_BODY,
        "axes.labelsize": FS_BODY,
        "axes.titlesize": FS_TITLE,
        "xtick.labelsize": FS_BODY,
        "ytick.labelsize": FS_BODY,
        "legend.fontsize": FS_BODY,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "axes.spines.top": False,      # 預設去掉上右框線
        "axes.spines.right": False,
        "figure.dpi": 110,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,            # 向量 PDF 內嵌可編輯文字
        "ps.fonttype": 42,
    })


def save(fig, path_noext, dpi=500):
    """一律同時輸出向量 PDF 與 500 dpi PNG。

    500 dpi 是 Elsevier 對「線條＋半色調混合圖」的下限；純線條圖要 1000 dpi，
    但既然同時附向量 PDF，500 dpi 的點陣版只是備援。
    """
    # v20: 0.5 mm padding (default 2.5 mm) so a 183 mm canvas is placed in the PDF at its own size and 7.5 pt text stays 7.5 pt
    fig.savefig(f"{path_noext}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{path_noext}.png", bbox_inches="tight", pad_inches=0.02, dpi=dpi)
    plt.close(fig)
    print(f"saved {path_noext}")


def freeze_and_align(fig, pairs):
    """凍結 constrained_layout 後，把 src 面板的縱向範圍複製到 dst。

    為什麼需要：constrained_layout 會依各面板「自己的裝飾」分配空間，
    有色階條或長軸標籤的面板會被壓縮，肉眼看就是兩張圖沒對齊。
    先 draw 一次讓版面定案，再手動搬座標。

        fig.canvas.draw()
        freeze_and_align(fig, [(axA, axB), (axA, axC)])
    """
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for src, dst in pairs:
        ps, pd = src.get_position(), dst.get_position()
        dst.set_position([pd.x0, ps.y0, pd.width, ps.height])


def event_line(ax, x, ylim, top, color=None, **kw):
    """事件線只畫到資料帶頂端，不要一路穿過圖例。

    用 axvline 會畫滿整個面板高度，必定和左上角的圖例交疊。
    """
    ax.vlines(x, ylim[0], top, color=color or WONG["vermillion"],
              lw=0.9, ls=":", zorder=1, **kw)
