# -*- coding: utf-8 -*-
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
import cv2
from core.ai_engine import MedicalAIEngine

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ── Bảng màu ──────────────────────────────────────────────────────────────
C_ACCENT   = "#4FC3F7"   # xanh dương nhạt – tiêu đề
C_OK       = "#81C784"   # xanh lá
C_WARN     = "#FFD54F"   # vàng
C_DANGER   = "#EF5350"   # đỏ
C_MUTED    = "#90A4AE"   # xám nhạt
C_CARD_BG  = "#1E2A38"   # nền card
C_DIVIDER  = "#2E4057"

FONT_TITLE    = ("Arial", 17, "bold")
FONT_SECTION  = ("Arial", 13, "bold")
FONT_BODY     = ("Arial", 12)
FONT_SMALL    = ("Arial", 11)
FONT_MONO     = ("Courier New", 11)

RISK_COLOR = {
    'THẤP'              : C_OK,
    'THẤP – TRUNG BÌNH' : C_OK,
    'TRUNG BÌNH'        : C_WARN,
    'TRUNG BÌNH – CAO'  : C_WARN,
    'RẤT CAO'           : C_DANGER,
    'RẤT CAO – NGUY KỊCH': C_DANGER,
}

APRIORI_COLOR = {'OK': C_OK, 'WARN': C_WARN, 'DANGER': C_DANGER}


# ─────────────────────────────────────────────────────────────────────────────
def make_scrollable(parent):
    """Tạo CTkScrollableFrame điền đầy parent."""
    frame = ctk.CTkScrollableFrame(parent, fg_color="transparent")
    frame.pack(fill="both", expand=True, padx=6, pady=6)
    return frame


def section_label(parent, text, color=C_ACCENT):
    ctk.CTkLabel(parent, text=text, font=FONT_SECTION,
                 text_color=color, anchor="w").pack(fill="x", pady=(10, 2))
    ctk.CTkFrame(parent, height=1, fg_color=C_DIVIDER).pack(fill="x", pady=(0, 6))


def info_row(parent, label, value, value_color=None):
    """Một dòng label : value."""
    row = ctk.CTkFrame(parent, fg_color="transparent")
    row.pack(fill="x", pady=2)
    ctk.CTkLabel(row, text=label, font=FONT_BODY,
                 text_color=C_MUTED, width=180, anchor="w").pack(side="left")
    ctk.CTkLabel(row, text=value, font=FONT_BODY,
                 text_color=value_color or "white", anchor="w",
                 wraplength=380).pack(side="left", fill="x", expand=True)


def bullet_item(parent, index, text, bullet_color=C_ACCENT):
    """Một dòng bullet có số thứ tự."""
    row = ctk.CTkFrame(parent, fg_color=C_CARD_BG, corner_radius=6)
    row.pack(fill="x", pady=3, padx=2)
    ctk.CTkLabel(row, text=f" {index} ", font=FONT_SMALL,
                 fg_color=bullet_color, text_color="black",
                 corner_radius=4, width=26).pack(side="left", padx=(8, 10), pady=6)
    ctk.CTkLabel(row, text=text, font=FONT_BODY,
                 text_color="white", anchor="w",
                 wraplength=480, justify="left").pack(side="left", fill="x",
                                                       expand=True, pady=6, padx=(0, 8))


def zone_bar(parent, name, density, is_affected):
    """Thanh hiển thị mật độ vùng phổi."""
    row = ctk.CTkFrame(parent, fg_color=C_CARD_BG, corner_radius=6)
    row.pack(fill="x", pady=3, padx=2)

    badge_color = C_DANGER if is_affected else C_OK
    badge_text  = "MỜ" if is_affected else "OK"
    ctk.CTkLabel(row, text=f" {badge_text} ", font=("Arial", 10, "bold"),
                 fg_color=badge_color, text_color="white",
                 corner_radius=4, width=36).pack(side="left", padx=8, pady=8)

    ctk.CTkLabel(row, text=name, font=FONT_BODY,
                 text_color="white", width=160, anchor="w").pack(side="left")

    # Thanh tiến trình mật độ
    bar_frame = ctk.CTkFrame(row, fg_color="#1A2530", corner_radius=4, height=18)
    bar_frame.pack(side="left", fill="x", expand=True, padx=8, pady=8)
    bar_color = C_DANGER if density > 0.55 else C_OK
    bar = ctk.CTkProgressBar(bar_frame, progress_color=bar_color,
                              fg_color="#1A2530", height=14, corner_radius=4)
    bar.set(min(density, 1.0))
    bar.pack(fill="x", expand=True, pady=2, padx=2)

    ctk.CTkLabel(row, text=f"{density:.3f}", font=FONT_MONO,
                 text_color=bar_color, width=50).pack(side="right", padx=8)


# ─────────────────────────────────────────────────────────────────────────────
class MedicalApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Hệ Thống Hỗ Trợ Chẩn Đoán Hình Ảnh Phổi – AI v1.0")
        self.geometry("1280x720")
        self.minsize(1100, 620)

        self.ai        = MedicalAIEngine()
        self._img_ref  = None
        self._tabs     = {}     # lưu tham chiếu các tab để clear sau

        self._build_ui()

    # ── Xây dựng UI cố định ──────────────────────────────────────────────
    def _build_ui(self):
        # Thanh tiêu đề
        header = ctk.CTkFrame(self, fg_color="#0F1923", height=52, corner_radius=0)
        header.pack(fill="x")
        header.pack_propagate(False)
        ctk.CTkLabel(header,
                     text="  HỆ THỐNG HỖ TRỢ CHẨN ĐOÁN HÌNH ẢNH PHỔI",
                     font=("Arial", 16, "bold"), text_color=C_ACCENT).pack(side="left", padx=16)
        ctk.CTkLabel(header,
                     text="AI Engine: Random Forest + K-Means  ",
                     font=FONT_SMALL, text_color=C_MUTED).pack(side="right")

        # Thân chính
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=14, pady=10)

        # ── Cột trái: Ảnh + nút ──────────────────────────────────────────
        left = ctk.CTkFrame(body, width=340, corner_radius=12, fg_color="#16202B")
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        ctk.CTkLabel(left, text="HÌNH ẢNH X-QUANG",
                     font=FONT_SECTION, text_color=C_ACCENT).pack(pady=(16, 8))

        self.btn_upload = ctk.CTkButton(
            left, text="Chọn ảnh X-Quang",
            font=("Arial", 13, "bold"), width=300, height=40,
            corner_radius=8, command=self._on_select_image)
        self.btn_upload.pack(padx=18, pady=(0, 12))

        img_wrap = ctk.CTkFrame(left, width=310, height=310,
                                corner_radius=10, fg_color="#0D1520",
                                border_width=1, border_color=C_DIVIDER)
        img_wrap.pack(padx=15)
        img_wrap.pack_propagate(False)

        self.img_label = ctk.CTkLabel(img_wrap,
                                      text="Chưa có ảnh\nHãy chọn file X-quang",
                                      font=FONT_BODY, text_color="#546E7A",
                                      width=306, height=306)
        self.img_label.pack(expand=True)

        # Nhãn kết quả nhanh
        self.lbl_quick = ctk.CTkLabel(left, text="Hệ thống sẵn sàng",
                                      font=FONT_SMALL, text_color=C_MUTED)
        self.lbl_quick.pack(pady=10)

        # Thông tin ảnh (file + thời gian)
        self.lbl_meta = ctk.CTkLabel(left, text="", font=("Arial", 10),
                                     text_color=C_MUTED, wraplength=300, justify="center")
        self.lbl_meta.pack(pady=(0, 8))

        # ── Cột phải: Tabview báo cáo ────────────────────────────────────
        right = ctk.CTkFrame(body, corner_radius=12, fg_color="#16202B")
        right.pack(side="right", fill="both", expand=True)

        ctk.CTkLabel(right, text="BÁO CÁO Y KHOA",
                     font=FONT_TITLE, text_color=C_ACCENT).pack(pady=(14, 6), padx=16, anchor="w")
        ctk.CTkFrame(right, height=1, fg_color=C_DIVIDER).pack(fill="x", padx=16)

        self.tabview = ctk.CTkTabview(right, corner_radius=10,
                                      fg_color="transparent",
                                      segmented_button_fg_color="#0F1923",
                                      segmented_button_selected_color="#1565C0",
                                      segmented_button_selected_hover_color="#1976D2",
                                      segmented_button_unselected_color="#0F1923",
                                      segmented_button_unselected_hover_color="#1A2530")
        self.tabview.pack(fill="both", expand=True, padx=12, pady=8)

        TAB_NAMES = [
            "Chẩn Đoán",
            "Lâm Sàng",
            "Xét Nghiệm",
            "Điều Trị",
            "Vùng Tổn Thương",
            "Cảnh Báo",
            "Theo Dõi",
        ]
        for name in TAB_NAMES:
            self.tabview.add(name)

        # Hiển thị placeholder ở trạng thái chờ
        self._show_placeholder()

    # ── Placeholder khi chưa có dữ liệu ─────────────────────────────────
    def _show_placeholder(self):
        for tab_name in self.tabview._tab_dict:
            tab = self.tabview.tab(tab_name)
            for w in tab.winfo_children():
                w.destroy()
            ctk.CTkLabel(tab,
                         text="Chưa có dữ liệu\nHãy chọn ảnh X-quang để bắt đầu phân tích",
                         font=FONT_BODY, text_color=C_MUTED).pack(expand=True)

    # ── Xử lý sự kiện chọn ảnh ───────────────────────────────────────────
    def _on_select_image(self):
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh X-quang",
            filetypes=[("Ảnh", "*.jpg *.jpeg *.png"), ("Tất cả", "*.*")]
        )
        if not file_path:
            return

        self.lbl_quick.configure(text="Đang phân tích...", text_color=C_WARN)
        self._show_placeholder()
        self.update()

        # Gọi AI Engine
        report_dict, affected_zones, detected_disease = self.ai.analyze(file_path)

        # Hiển thị ảnh với khung đỏ
        self._render_image(file_path, affected_zones, detected_disease)

        # Cập nhật nhãn nhanh
        color = RISK_COLOR.get(report_dict['diagnosis']['risk_level'], C_MUTED)
        self.lbl_quick.configure(
            text=f"Kết quả: {detected_disease}", text_color=color)
        meta = report_dict['meta']
        self.lbl_meta.configure(
            text=f"{meta['file_name']}\n{meta['timestamp']}")

        # Render từng thẻ
        self._render_tab_diagnosis(report_dict)
        self._render_tab_symptoms(report_dict)
        self._render_tab_lab(report_dict)
        self._render_tab_treatment(report_dict)
        self._render_tab_zones(report_dict)
        self._render_tab_apriori(report_dict)
        self._render_tab_monitoring(report_dict)

        # Chuyển sang thẻ đầu tiên
        self.tabview.set("Chẩn Đoán")

    # ── Render ảnh ───────────────────────────────────────────────────────
    def _render_image(self, file_path, affected_zones, detected_disease):
        img = cv2.imread(file_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (306, 306))
        if detected_disease != 'Bình thường':
            for c in affected_zones:
                x1, y1 = int(c[0] * 306/224), int(c[1] * 306/224)
                x2, y2 = int(c[2] * 306/224), int(c[3] * 306/224)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 80, 80), 2)
        pil_img       = Image.fromarray(img)
        self._img_ref = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(306, 306))
        self.img_label.configure(image=self._img_ref, text="")

    # ── Tab 1: Chẩn Đoán ─────────────────────────────────────────────────
    def _render_tab_diagnosis(self, rd):
        tab = self.tabview.tab("Chẩn Đoán")
        for w in tab.winfo_children(): w.destroy()

        sf = make_scrollable(tab)
        d  = rd['diagnosis']
        m  = rd['meta']
        risk_color = RISK_COLOR.get(d['risk_level'], C_MUTED)

        section_label(sf, "Thông tin phiên phân tích")
        info_row(sf, "Thời gian phân tích", m['timestamp'])
        info_row(sf, "File ảnh",            m['file_name'])
        info_row(sf, "Mô hình AI",          m['model'])

        section_label(sf, "Kết quả chẩn đoán AI")
        info_row(sf, "Bệnh phát hiện",  d['disease'],   value_color=risk_color)
        info_row(sf, "Mức độ",          d['severity'])
        info_row(sf, "Nhóm phân cụm",   f"Nhóm {d['cluster']} (K-Means)")
        info_row(sf, "Mức độ nguy cơ",  d['risk_level'], value_color=risk_color)

        section_label(sf, "Tóm tắt phác đồ")
        card = ctk.CTkFrame(sf, fg_color=C_CARD_BG, corner_radius=8)
        card.pack(fill="x", pady=4, padx=2)
        ctk.CTkLabel(card, text=d['regimen_summary'], font=FONT_BODY,
                     text_color=C_WARN, wraplength=520,
                     justify="left", anchor="w").pack(padx=14, pady=12, fill="x")

    # ── Tab 2: Lâm Sàng ──────────────────────────────────────────────────
    def _render_tab_symptoms(self, rd):
        tab = self.tabview.tab("Lâm Sàng")
        for w in tab.winfo_children(): w.destroy()

        sf = make_scrollable(tab)
        section_label(sf, "Biểu hiện lâm sàng tương ứng")
        symptoms = rd['symptoms']
        if symptoms:
            for i, s in enumerate(symptoms, 1):
                bullet_item(sf, i, s, bullet_color="#1565C0")
        else:
            ctk.CTkLabel(sf, text="Không có dữ liệu.",
                         font=FONT_BODY, text_color=C_MUTED).pack(pady=20)

    # ── Tab 3: Xét Nghiệm ────────────────────────────────────────────────
    def _render_tab_lab(self, rd):
        tab = self.tabview.tab("Xét Nghiệm")
        for w in tab.winfo_children(): w.destroy()

        sf = make_scrollable(tab)
        section_label(sf, "Xét nghiệm khuyến nghị")
        for i, t in enumerate(rd['lab_tests'], 1):
            bullet_item(sf, i, t, bullet_color="#00695C")

    # ── Tab 4: Điều Trị ──────────────────────────────────────────────────
    def _render_tab_treatment(self, rd):
        tab = self.tabview.tab("Điều Trị")
        for w in tab.winfo_children(): w.destroy()

        sf = make_scrollable(tab)
        section_label(sf, "Phác đồ điều trị từng bước")

        summary_card = ctk.CTkFrame(sf, fg_color="#0D3349", corner_radius=8)
        summary_card.pack(fill="x", pady=(0, 10), padx=2)
        ctk.CTkLabel(summary_card,
                     text=f"Tóm tắt: {rd['diagnosis']['regimen_summary']}",
                     font=("Arial", 12, "italic"), text_color=C_WARN,
                     wraplength=520, justify="left", anchor="w").pack(padx=14, pady=10)

        for i, step in enumerate(rd['treatment'], 1):
            bullet_item(sf, i, step, bullet_color="#6A1B9A")

    # ── Tab 5: Vùng Tổn Thương ───────────────────────────────────────────
    def _render_tab_zones(self, rd):
        tab = self.tabview.tab("Vùng Tổn Thương")
        for w in tab.winfo_children(): w.destroy()

        sf  = make_scrollable(tab)
        z   = rd['zones']
        affected = z['affected']
        total    = z['total_affected']

        section_label(sf, "Phân tích mật độ 4 góc phổi")

        # Thẻ tóm tắt tổng
        summary = ctk.CTkFrame(sf, fg_color=C_CARD_BG, corner_radius=8)
        summary.pack(fill="x", pady=(0, 10), padx=2)
        color = C_DANGER if total >= 2 else (C_WARN if total == 1 else C_OK)
        ctk.CTkLabel(summary,
                     text=f"Tổng số vùng bị ảnh hưởng: {total} / 4   (ngưỡng mật độ: 0.550)",
                     font=("Arial", 12, "bold"), text_color=color).pack(padx=14, pady=10)

        section_label(sf, "Chi tiết từng vùng (thanh mật độ)", color=C_MUTED)
        for zname, density in z['densities'].items():
            zone_bar(sf, zname, density, zname in affected)

        if not affected:
            ctk.CTkLabel(sf,
                         text="Không phát hiện vùng mờ bất thường.",
                         font=FONT_BODY, text_color=C_OK).pack(pady=10)

    # ── Tab 6: Cảnh Báo ──────────────────────────────────────────────────
    def _render_tab_apriori(self, rd):
        tab = self.tabview.tab("Cảnh Báo")
        for w in tab.winfo_children(): w.destroy()

        sf = make_scrollable(tab)
        ap = rd['apriori']
        level_color = APRIORI_COLOR.get(ap['level'], C_OK)

        section_label(sf, "Kết quả phân tích quy tắc kết hợp (Apriori)")

        badge = ctk.CTkFrame(sf, fg_color=level_color, corner_radius=8)
        badge.pack(fill="x", pady=(0, 12), padx=2)
        level_text = {'OK': 'AN TOÀN', 'WARN': 'CẢNH BÁO', 'DANGER': 'NGUY HIỂM'}
        ctk.CTkLabel(badge,
                     text=level_text.get(ap['level'], ap['level']),
                     font=("Arial", 16, "bold"),
                     text_color="white" if ap['level'] != 'OK' else "black").pack(pady=10)

        msg_card = ctk.CTkFrame(sf, fg_color=C_CARD_BG, corner_radius=8)
        msg_card.pack(fill="x", padx=2)
        ctk.CTkLabel(msg_card, text=ap['message'], font=FONT_BODY,
                     text_color="white", wraplength=520,
                     justify="left", anchor="w").pack(padx=14, pady=14, fill="x")

        section_label(sf, "Giải thích thuật toán Apriori", color=C_MUTED)
        explain = ctk.CTkFrame(sf, fg_color=C_CARD_BG, corner_radius=8)
        explain.pack(fill="x", padx=2)
        ctk.CTkLabel(explain,
                     text=("Thuật toán Apriori khai thác các quy tắc kết hợp từ tập dữ liệu lâm sàng.\n"
                           "• Nếu 'Đáy Phổi Trái' bị tổn thương  →  'Đáy Phổi Phải' có xác suất bị ảnh hưởng > 80%.\n"
                           "• Tổn thương ≥ 3 vùng đồng thời  →  nguy cơ ARDS tiến triển nhanh.\n"
                           "Đây là quy tắc bổ sung, không thay thế kết luận lâm sàng."),
                     font=FONT_SMALL, text_color=C_MUTED,
                     wraplength=520, justify="left", anchor="w").pack(padx=14, pady=12)

    # ── Tab 7: Theo Dõi ──────────────────────────────────────────────────
    def _render_tab_monitoring(self, rd):
        tab = self.tabview.tab("Theo Dõi")
        for w in tab.winfo_children(): w.destroy()

        sf = make_scrollable(tab)
        section_label(sf, "Kế hoạch theo dõi & tái khám")

        card = ctk.CTkFrame(sf, fg_color=C_CARD_BG, corner_radius=8)
        card.pack(fill="x", pady=(0, 16), padx=2)
        ctk.CTkLabel(card, text=rd['monitoring'], font=FONT_BODY,
                     text_color=C_OK, wraplength=520,
                     justify="left", anchor="w").pack(padx=14, pady=14, fill="x")

        section_label(sf, "Lưu ý quan trọng", color=C_DANGER)
        note = ctk.CTkFrame(sf, fg_color="#3B1A1A", corner_radius=8,
                            border_width=1, border_color=C_DANGER)
        note.pack(fill="x", padx=2)
        ctk.CTkLabel(note,
                     text=("Báo cáo này được tạo tự động bởi hệ thống AI hỗ trợ chẩn đoán.\n"
                           "Kết quả chỉ mang tính tham khảo và hỗ trợ, KHÔNG thay thế chẩn đoán của bác sĩ.\n"
                           "Mọi quyết định điều trị phải do bác sĩ chuyên khoa có thẩm quyền đưa ra."),
                     font=FONT_BODY, text_color="#EF9A9A",
                     wraplength=520, justify="left", anchor="w").pack(padx=14, pady=14)
