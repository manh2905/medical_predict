# -*- coding: utf-8 -*-
import cv2
import numpy as np
import joblib
import os
from datetime import datetime


class MedicalAIEngine:
    def __init__(self):
        base_dir  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_dir = os.path.join(base_dir, 'models')

        try:
            self.rf_model     = joblib.load(os.path.join(model_dir, 'random_forest_medical.pkl'))
            self.kmeans_model = joblib.load(os.path.join(model_dir, 'kmeans_medical.pkl'))
        except Exception as e:
            print(f"Lỗi load mô hình: {e}")

        # ================================================================
        #  CƠ SỞ TRI THỨC Y KHOA CHI TIẾT
        # ================================================================
        self.knowledge_base = {
            'Bình thường': {
                'severity'  : 'Không có tổn thương',
                'risk_level': 'THẤP',
                'symptoms'  : [
                    'Không có biểu hiện bất thường trên phim X-quang',
                    'Phế trường trong sáng, không có vùng mờ bất thường',
                    'Tim và các mạch máu lớn trong giới hạn bình thường',
                ],
                'lab_tests' : [
                    'Tổng phân tích tế bào máu (CBC): trong giới hạn bình thường',
                    'CRP (C-Reactive Protein): < 5 mg/L',
                    'SpO2 (độ bão hòa oxy): >= 96%',
                ],
                'regimen'   : 'Sức khỏe bình thường. Không cần can thiệp y tế.',
                'treatment' : [
                    'Duy trì chế độ dinh dưỡng cân bằng, giàu Vitamin C và D',
                    'Tập luyện thể dục ít nhất 30 phút/ngày',
                    'Tiêm phòng đầy đủ theo lịch tiêm chủng quốc gia',
                    'Khám sức khỏe định kỳ 6 tháng/lần',
                ],
                'monitoring': 'Tái khám định kỳ 12 tháng nếu không có triệu chứng.',
            },

            'COVID-19': {
                0: {
                    'severity'  : 'Thể nhẹ (Nhóm 1)',
                    'risk_level': 'THẤP – TRUNG BÌNH',
                    'symptoms'  : [
                        'Sốt nhẹ, ho khan, mất khứu/vị giác nhẹ',
                        'Mệt mỏi, đau cơ thể mức độ nhẹ đến trung bình',
                        'X-quang: Mờ mô kính mại ≤ 25% diện tích cả hai phế trường',
                        'SpO2: 94 – 96%',
                    ],
                    'lab_tests' : [
                        'RT-PCR SARS-CoV-2: Dương tính',
                        'CRP: 10 – 40 mg/L (tăng nhẹ)',
                        'D-Dimer: < 1,0 µg/mL',
                        'CBC: Bạch cầu có thể bình thường hoặc giảm nhẹ',
                        'Ferritin: < 500 ng/mL',
                    ],
                    'regimen'   : 'Thể nhẹ: Cách ly tại nhà, theo dõi SpO2 thường xuyên.',
                    'treatment' : [
                        'Cách ly tại nhà ít nhất 7 ngày kể từ khi có triệu chứng',
                        'Uống nhiều nước (> 2 L/ngày), nghỉ ngơi tuyệt đối',
                        'Hạ sốt: Paracetamol 500 mg × 4 lần/ngày khi sốt > 38,5°C',
                        'Xem xét Molnupiravir hoặc Paxlovid nếu nguy cơ cao (theo chỉ định bác sĩ)',
                        'Bổ sung: Vitamin C 1.000 mg/ngày, Vitamin D3 2.000 IU/ngày, Zinc 50 mg/ngày',
                        'Theo dõi SpO2 2 lần/ngày; nhập viện ngay nếu SpO2 < 94%',
                    ],
                    'monitoring': 'Tái khám sau 5 – 7 ngày hoặc ngay khi SpO2 giảm đột ngột.',
                },
                1: {
                    'severity'  : 'Thể trung bình (Nhóm 2)',
                    'risk_level': 'TRUNG BÌNH – CAO',
                    'symptoms'  : [
                        'Khó thở khi gắng sức, nhịp thở 20 – 30 lần/phút',
                        'X-quang: Mờ mô kính mại hai bên, diện tích 25 – 50%',
                        'SpO2: 90 – 93%',
                        'Sốt cao liên tục > 39°C, mệt mỏi nặng',
                    ],
                    'lab_tests' : [
                        'RT-PCR SARS-CoV-2: Dương tính',
                        'CRP: 40 – 150 mg/L (tăng trung bình – cao)',
                        'D-Dimer: 1,0 – 3,0 µg/mL (tăng)',
                        'Ferritin: 500 – 1.500 ng/mL',
                        'LDH (Lactate Dehydrogenase): Tăng',
                        'X-quang ngực: Chụp lại sau 48 giờ để đánh giá tiến triển',
                    ],
                    'regimen'   : 'Thể trung bình: Nhập viện theo dõi, xem xét thuốc kháng virus.',
                    'treatment' : [
                        'Nhập viện, nằm phòng cách ly áp suất âm nếu có thể',
                        'Thở oxy qua kính mũi 2 – 6 L/phút, duy trì SpO2 >= 94%',
                        'Dexamethasone 6 mg IV/PO × 10 ngày (khi cần thở oxy)',
                        'Remdesivir 200 mg IV ngày 1, sau đó 100 mg IV × 4 ngày',
                        'Dự phòng huyết khối: Enoxaparin 40 mg TDD/ngày',
                        'Tư thế nằm sấp (prone position) 16 giờ/ngày',
                    ],
                    'monitoring': 'Theo dõi liên tục 24/24, X-quang kiểm tra sau 48 giờ.',
                },
                2: {
                    'severity'  : 'Thể nặng (Nhóm 3)',
                    'risk_level': 'RẤT CAO – NGUY KỊCH',
                    'symptoms'  : [
                        'Suy hô hấp cấp: nhịp thở > 30 lần/phút, co kéo cơ hô hấp phụ',
                        'X-quang: Mờ trắng hai bên, diện tích > 50% (tiêu chuẩn ARDS)',
                        'SpO2 < 90% dù đã thở oxy',
                        'Rối loạn ý thức, tụt huyết áp',
                    ],
                    'lab_tests' : [
                        'RT-PCR SARS-CoV-2: Dương tính mạnh',
                        'CRP: > 150 mg/L (tăng mạnh)',
                        'D-Dimer: > 3,0 µg/mL (nguy cơ huyết khối rất cao)',
                        'Procalcitonin (PCT): Tăng – nguy cơ nhiễm khuẩn thứ cấp',
                        'Troponin I/T: Xem xét tổn thương cơ tim',
                        'Khí máu động mạch (ABG): PaO2/FiO2 < 200 (ARDS theo tiêu chuẩn Berlin)',
                    ],
                    'regimen'   : 'Thể nặng: Chuyển ICU khẩn, hỗ trợ hô hấp tích cực.',
                    'treatment' : [
                        'Nhập ICU khẩn cấp, đặt nội khí quản nếu cần',
                        'Thở máy xâm lấn (MV): VT 6 mL/kg cân nặng lý tưởng, PEEP >= 8 cmH2O',
                        'Nằm sấp (prone) >= 16 giờ/ngày khi PaO2/FiO2 < 150',
                        'ECMO tĩnh mạch–tĩnh mạch (VV-ECMO) nếu thất bại với thở máy',
                        'Dexamethasone 20 mg × 3 ngày, sau đó 10 mg × 3 ngày',
                        'Kháng đông điều trị liều cao; hỗ trợ đa tạng',
                    ],
                    'monitoring': 'Theo dõi ICU liên tục. Hội chẩn liên khoa hàng ngày.',
                },
            },

            'Viêm phổi do Virus': {
                0: {
                    'severity'  : 'Thể nhẹ (Nhóm 1)',
                    'risk_level': 'THẤP',
                    'symptoms'  : [
                        'Ho, sổ mũi nhẹ, đau họng',
                        'X-quang: Đốm mờ nhỏ, khu trú một phế trường',
                        'SpO2: >= 95%',
                        'Không có biến chứng',
                    ],
                    'lab_tests' : [
                        'CBC: Bạch cầu thường bình thường hoặc giảm nhẹ (đặc trưng nhiễm virus)',
                        'CRP: < 20 mg/L',
                        'Nuôi cấy đờm: Âm tính với vi khuẩn',
                        'Panel Virus: Xem xét Influenza A/B, RSV, Adenovirus',
                    ],
                    'regimen'   : 'Thể nhẹ: Nghỉ ngơi, điều trị triệu chứng ngoại trú.',
                    'treatment' : [
                        'Nghỉ ngơi tại nhà, tránh tiếp xúc đông người',
                        'Uống nhiều nước, giữ ấm cơ thể',
                        'Hạ sốt và giảm đau: Paracetamol 500 – 1.000 mg × 3 – 4 lần/ngày',
                        'Thuốc tiêu đờm: N-Acetylcysteine 600 mg × 2 lần/ngày',
                        'Nếu phát hiện Influenza: Oseltamivir 75 mg × 2 lần/ngày × 5 ngày',
                    ],
                    'monitoring': 'Tái khám sau 5 – 7 ngày. Nhập viện ngay nếu SpO2 < 94%.',
                },
                1: {
                    'severity'  : 'Thể trung bình (Nhóm 2)',
                    'risk_level': 'TRUNG BÌNH',
                    'symptoms'  : [
                        'Khó thở khi gắng sức, nhịp thở 20 – 25 lần/phút',
                        'X-quang: Mờ thùy, đơn thùy hoặc hai thùy phổi',
                        'SpO2: 91 – 94%',
                        'Sốt > 38,5°C liên tục',
                    ],
                    'lab_tests' : [
                        'CBC: Bạch cầu tăng hoặc giảm, lympho bào giảm',
                        'CRP: 20 – 80 mg/L',
                        'Xét nghiệm chức năng gan (ALT, AST): Kiểm tra biến chứng',
                        'Procalcitonin: Để loại trừ nhiễm khuẩn thứ cấp',
                        'X-quang ngực 2 chiều hoặc CT scan ngực',
                    ],
                    'regimen'   : 'Thể trung bình: Nhập viện, thở oxy mũi nếu cần.',
                    'treatment' : [
                        'Nhập viện, nằm phòng cách ly đường hô hấp',
                        'Thở oxy qua kính mũi 2 – 4 L/phút',
                        'Oseltamivir liều cao nếu trong 48 giờ đầu (Influenza)',
                        'Xem xét Remdesivir nếu COVID-19 bị loại trừ là nguyên nhân',
                        'Kháng sinh phổ rộng theo kinh nghiệm để phòng bội nhiễm',
                        'Vật lý trị liệu hô hấp hàng ngày',
                    ],
                    'monitoring': 'Theo dõi sát sao mỗi 12 – 24 giờ.',
                },
                2: {
                    'severity'  : 'Thể nặng (Nhóm 3)',
                    'risk_level': 'RẤT CAO',
                    'symptoms'  : [
                        'Suy hô hấp: nhịp thở > 30 lần/phút, co kéo cơ hô hấp phụ',
                        'X-quang: Đốm mờ lan rộng cả hai bên phổi',
                        'SpO2 < 90%',
                        'Rối loạn ý thức, sốc nhiễm khuẩn có thể xảy ra',
                    ],
                    'lab_tests' : [
                        'CBC: Bạch cầu tăng cao (> 15 G/L) hoặc giảm nặng (< 2 G/L)',
                        'CRP: > 100 mg/L, PCT cao',
                        'Cấy máu 2 bộ trước khi dùng kháng sinh',
                        'Khí máu động mạch (ABG): Theo dõi suy hô hấp',
                        'Panel Virus toàn diện + nuôi cấy BAL (rửa phế quản phế nang)',
                    ],
                    'regimen'   : 'Thể nặng: Cấp cứu hô hấp, phòng ngừa bội nhiễm.',
                    'treatment' : [
                        'Nhập ICU khẩn, đặt nội khí quản',
                        'Thở máy bảo vệ phổi (lung-protective ventilation – ARDS protocol)',
                        'Kháng sinh phối hợp điều trị nhiễm khuẩn thứ cấp',
                        'Hỗ trợ dinh dưỡng qua sonde dạ dày sớm',
                        'Phòng ngừa viêm loét do nằm, huyết khối tĩnh mạch sâu',
                    ],
                    'monitoring': 'Theo dõi ICU liên tục 24/7.',
                },
            },

            'Mờ phổi': {
                0: {
                    'severity'  : 'Tổn thương nhẹ (Nhóm 1)',
                    'risk_level': 'THẤP',
                    'symptoms'  : [
                        'Ho ít, có thể có đờm màu nhẹ',
                        'X-quang: Vùng mờ nhỏ, khu trú một vị trí',
                        'SpO2: >= 95%',
                        'Không sốt hoặc sốt nhẹ < 38°C',
                    ],
                    'lab_tests' : [
                        'CBC: Thường trong giới hạn bình thường',
                        'CRP: < 30 mg/L',
                        'Xét nghiệm lao (AFB soi trực tiếp + nuôi cấy): Nếu nghi lao',
                        'Nuôi cấy đờm: Xác định tác nhân gây bệnh',
                    ],
                    'regimen'   : 'Tổn thương nhẹ: Sử dụng kháng sinh phổ rộng đường uống.',
                    'treatment' : [
                        'Kháng sinh uống phổ rộng: Amoxicillin-Clavulanate 875/125 mg × 2/ngày × 7 – 10 ngày',
                        'Hoặc Azithromycin 500 mg/ngày × 5 ngày (nếu dị ứng Penicillin)',
                        'Giáo dục bệnh nhân: Ho đúng cách, rửa tay, đeo khẩu trang',
                        'Nghỉ ngơi, uống đủ nước, bổ sung dinh dưỡng',
                    ],
                    'monitoring': 'X-quang kiểm tra sau 4 – 6 tuần để đảm bảo vùng mờ đã tan.',
                },
                1: {
                    'severity'  : 'Tổn thương trung bình (Nhóm 2)',
                    'risk_level': 'TRUNG BÌNH',
                    'symptoms'  : [
                        'Ho có đờm, có thể có máu tươi',
                        'X-quang: Vùng mờ trung bình, có thể nhiều vị trí',
                        'SpO2: 92 – 95%',
                        'Sốt 38 – 39°C, ớn lạnh, mệt mỏi',
                    ],
                    'lab_tests' : [
                        'CBC: Bạch cầu tăng, neutrophil chiếm ưu thế',
                        'CRP: 30 – 100 mg/L',
                        'Procalcitonin: Tăng trong trường hợp nhiễm khuẩn nặng',
                        'Nuôi cấy đờm và kháng sinh đồ (Antibiogram)',
                        'Chụp CT scan ngực: Đánh giá chính xác tổn thương',
                    ],
                    'regimen'   : 'Tổn thương trung bình: Chụp CT cắt lớp, truyền tĩnh mạch.',
                    'treatment' : [
                        'Nhập viện để theo dõi và điều trị',
                        'Kháng sinh tĩnh mạch: Ceftriaxone 2 g IV/ngày + Azithromycin 500 mg PO/ngày',
                        'Thở oxy qua kính mũi nếu SpO2 < 94%',
                        'Vật lý trị liệu hô hấp: Dẫn lưu tư thế, tập thở',
                        'Điều chỉnh phác đồ dựa trên kết quả kháng sinh đồ',
                    ],
                    'monitoring': 'Theo dõi lâm sàng hàng ngày, X-quang sau 48 – 72 giờ.',
                },
                2: {
                    'severity'  : 'Tổn thương lan tỏa (Nhóm 3)',
                    'risk_level': 'RẤT CAO – NGUY KỊCH',
                    'symptoms'  : [
                        'Khó thở nặng, suy hô hấp tiến triển nhanh',
                        'X-quang: Mờ trắng toàn bộ hoặc phần lớn cả hai phổi',
                        'SpO2 < 90%',
                        'Sốt cao > 39,5°C, rối loạn ý thức có thể gặp',
                    ],
                    'lab_tests' : [
                        'CBC: Bạch cầu tăng mạnh (> 20 G/L) hoặc giảm nặng',
                        'CRP: > 150 mg/L, PCT rất cao (> 10 ng/mL)',
                        'Cấy máu 2 bộ trước khi dùng kháng sinh',
                        'Khí máu động mạch (ABG): Theo dõi suy hô hấp',
                        'Toàn bộ xét nghiệm sinh hóa: Đánh giá cơ quan đích',
                    ],
                    'regimen'   : 'Tổn thương lan tỏa: Hồi sức tích cực.',
                    'treatment' : [
                        'Nhập ICU khẩn cấp',
                        'Kháng sinh phổ rộng IV phối hợp: Piperacillin-Tazobactam + Amikacin',
                        'Xem xét thêm Vancomycin nếu nghi MRSA',
                        'Hỗ trợ thở máy nếu cần thiết (ARDS protocol)',
                        'Hỗ trợ đa cơ quan: Tim, thận, gan',
                    ],
                    'monitoring': 'Theo dõi ICU liên tục, hội chẩn hàng ngày.',
                },
            },
        }

        self.disease_key_map = {
            'Bình thường'      : 'Bình thường',
            'COVID-19'         : 'COVID-19',
            'Mờ phổi'          : 'Mờ phổi',
            'Viêm phổi do Virus': 'Viêm phổi do Virus',
        }

    # ------------------------------------------------------------------ #
    def preprocess(self, image_path):
        img         = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        clahe       = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_clahe   = clahe.apply(img)
        img_blurred = cv2.GaussianBlur(img_clahe, (5, 5), 0)
        img_resized = cv2.resize(img_blurred, (224, 224))
        return img_resized / 255.0

    # ------------------------------------------------------------------ #
    def _get_disease_info(self, detected_disease, cluster_id):
        key = self.disease_key_map.get(detected_disease, detected_disease)
        db  = self.knowledge_base.get(key, {})
        if detected_disease == 'Bình thường':
            return db
        return db.get(cluster_id, {})

    # ------------------------------------------------------------------ #
    def analyze(self, file_path):
        """
        Trả về (report_dict, affected_zones, detected_disease).
        report_dict chứa dữ liệu có cấu trúc để GUI hiển thị từng thẻ.
        """
        img_processed = self.preprocess(file_path)
        img_flatten   = img_processed.flatten().reshape(1, -1)

        disease_id       = self.rf_model.predict(img_flatten)[0]
        cluster_id       = self.kmeans_model.predict(img_flatten)[0]
        target_names     = ['Bình thường', 'COVID-19', 'Mờ phổi', 'Viêm phổi do Virus']
        detected_disease = target_names[disease_id]

        info = self._get_disease_info(detected_disease, cluster_id)

        # --- Phân tích vùng tổn thương ---
        h, w           = 224, 224
        half_h, half_w = h // 2, w // 2
        zone_defs = {
            'Đỉnh Phổi Trái': (img_processed[0:half_h, 0:half_w],  (0,      0,      half_w, half_h)),
            'Đỉnh Phổi Phải': (img_processed[0:half_h, half_w:w],  (half_w, 0,      w,      half_h)),
            'Đáy Phổi Trái' : (img_processed[half_h:h, 0:half_w],  (0,      half_h, half_w, h)),
            'Đáy Phổi Phải' : (img_processed[half_h:h, half_w:w],  (half_w, half_h, w,      h)),
        }

        affected_zones = []
        zones_names    = []
        zone_densities = {}
        for zname, (zimg, coords) in zone_defs.items():
            density = float(np.mean(zimg))
            zone_densities[zname] = density
            if density > 0.55:
                affected_zones.append(coords)
                zones_names.append(zname)

        # --- Cảnh báo Apriori ---
        if detected_disease == 'Bình thường':
            apriori_level = 'OK'
            apriori_msg   = 'Không phát hiện nguy cơ lây lan.'
        elif 'Đáy Phổi Trái' in zones_names and 'Đáy Phổi Phải' not in zones_names:
            apriori_level = 'WARN'
            apriori_msg   = ('Nguy cơ tổn thương lan sang Đáy Phổi Phải rất cao.\n'
                             'Apriori Rule: Đáy Trái → Đáy Phải (confidence > 80%).\n'
                             'Khuyến cáo: Theo dõi chặt và chụp X-quang lại sau 24 giờ.')
        elif len(zones_names) >= 3:
            apriori_level = 'DANGER'
            apriori_msg   = ('Tổn thương đa ổ (≥ 3 vùng phổi bị ảnh hưởng).\n'
                             'Nguy cơ suy hô hấp tiến triển nhanh.\n'
                             'Khuyến cáo: Chuyển theo dõi ICU khẩn cấp.')
        else:
            apriori_level = 'OK'
            apriori_msg   = 'Không phát hiện nguy cơ lan tràn theo quy tắc kết hợp.'

        # --- Đóng gói report_dict ---
        report_dict = {
            'meta': {
                'timestamp'      : datetime.now().strftime('%d/%m/%Y  %H:%M:%S'),
                'file_name'      : os.path.basename(file_path),
                'model'          : 'Random Forest + K-Means Clustering v1.0',
            },
            'diagnosis': {
                'disease'        : detected_disease,
                'severity'       : info.get('severity',    'Không xác định'),
                'cluster'        : cluster_id,
                'risk_level'     : info.get('risk_level',  'Không xác định'),
                'regimen_summary': info.get('regimen',     'Chưa có dữ liệu.'),
            },
            'symptoms'   : info.get('symptoms',   []),
            'lab_tests'  : info.get('lab_tests',  []),
            'treatment'  : info.get('treatment',  []),
            'zones': {
                'densities'      : zone_densities,
                'affected'       : zones_names,
                'total_affected' : len(zones_names),
            },
            'apriori': {
                'level'          : apriori_level,   # 'OK' | 'WARN' | 'DANGER'
                'message'        : apriori_msg,
            },
            'monitoring' : info.get('monitoring', 'Theo dõi theo chỉ định bác sĩ.'),
        }

        return report_dict, affected_zones, detected_disease
