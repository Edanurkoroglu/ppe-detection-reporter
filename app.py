import os
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model


class PPE_Reporter_GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("PPE Tespit Raporlama Sistemi")
        self.root.geometry("800x600")

        # Model ve klasör yapılandırması
        self.model_path = "models/ppe_multi_label_cnn.h5"
        self.class_names = ["Coverall", "Face_Shield", "Gloves", "Goggles", "Mask"]
        self.class_descriptions = {
            "Coverall": "Vucudu tamamen orten koruyucu giysi. COVID-19 hastalariyla temas sirasinda virusun giysilere bulasmasini engeller.",
            "Face_Shield": "Yuzu tamamen koruyan seffaf bariyer. Damlacik yoluyla bulasan viruslere karsi ek koruma saglar.",
            "Gloves": "Tek kullanimlik eldivenler. Dogrudan temasi onler ve kontaminasyon riskini azaltir.",
            "Goggles": "Koruyucu gozluk. Gozlerden olasi bulasi engeller.",
            "Mask": "Cerrahi maske veya N95. Solunum yoluyla bulasan partikuleri filtreler."
        }
        self.current_image_path = None
        self.model = None

        self.create_folders()
        self.load_model()

        # GUI bileşenleri
        self.create_widgets()

    def create_folders(self):
        """Gerekli klasörleri oluşturur"""
        folders = ["models", "input_images", "output_reports", "temp"]
        for folder in folders:
            os.makedirs(folder, exist_ok=True)

    def load_model(self):
        """Modeli yükler"""
        try:
            if os.path.exists(self.model_path):
                self.model = load_model(self.model_path)
            else:
                messagebox.showwarning("Uyari", "Model dosyasi bulunamadi! Lutfen models klasorune ekleyin.")
        except Exception as e:
            messagebox.showerror("Hata", f"Model yuklenirken hata olustu: {str(e)}")

    def create_widgets(self):
        """Arayüz bileşenlerini oluşturur"""
        title_label = tk.Label(
            self.root,
            text="PPE Tespit Raporlama Sistemi",
            font=("Arial", 16, "bold")
        )
        title_label.pack(pady=10)

        self.upload_btn = tk.Button(
            self.root,
            text="Gorsel Yukle",
            command=self.upload_image,
            bg="#4CAF50",
            fg="white",
            font=("Arial", 12),
            height=2,
            width=20
        )
        self.upload_btn.pack(pady=20)

        self.image_label = tk.Label(self.root)
        self.image_label.pack()

        self.result_label = tk.Label(
            self.root,
            text="",
            font=("Arial", 12),
            wraplength=700
        )
        self.result_label.pack(pady=20)

        self.report_btn = tk.Button(
            self.root,
            text="Rapor Oluştur",
            command=self.generate_report,
            state=tk.DISABLED,
            bg="#2196F3",
            fg="white",
            font=("Arial", 12),
            height=2,
            width=20
        )
        self.report_btn.pack(pady=10)

        exit_btn = tk.Button(
            self.root,
            text="Çıkış",
            command=self.root.quit,
            bg="#f44336",
            fg="white",
            font=("Arial", 12),
            height=2,
            width=20
        )
        exit_btn.pack(pady=10)

    def upload_image(self):
        """Kullanıcıdan görsel yüklemesini ister"""
        filetypes = [
            ("Image files", "*.jpg;*.jpeg;*.png"),
            ("All files", "*.*")
        ]

        file_path = filedialog.askopenfilename(
            title="Görsel Seçin",
            initialdir=os.path.expanduser("~"),
            filetypes=filetypes
        )

        if file_path:
            try:
                img = Image.open(file_path)
                self.show_image_preview(img)
                self.current_image_path = file_path
                self.report_btn.config(state=tk.NORMAL)
                self.result_label.config(
                    text=f"{os.path.basename(file_path)} yuklendi. Rapor olusturmak icin butona basin.",
                    fg="green"
                )
            except Exception as e:
                messagebox.showerror("Hata", f"Görsel yüklenirken hata oluştu:\n{str(e)}")

    def show_image_preview(self, img):
        """Görsel önizlemesini gösterir"""
        try:
            max_size = (400, 400)
            img.thumbnail(max_size, Image.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)
            self.image_label.config(image=img_tk)
            self.image_label.image = img_tk
        except Exception as e:
            messagebox.showerror("Hata", f"Görsel gösterilirken hata oluştu:\n{str(e)}")

    def generate_report(self):
        """Rapor oluşturma işlemi"""
        if not hasattr(self, 'current_image_path') or not self.current_image_path:
            messagebox.showwarning("Uyari", "Lutfen once bir gorsel yukleyin")
            return

        if self.model is None:
            messagebox.showerror("Hata", "Model yuklenemedi! Rapor olusturulamaz.")
            return

        try:
            img = cv2.imread(self.current_image_path)
            if img is None:
                raise ValueError("Görsel okunamadı")

            processed_img = cv2.resize(img, (128, 128))
            processed_img = processed_img.astype('float32') / 255.0
            processed_img = np.expand_dims(processed_img, axis=0)

            predictions = self.model.predict(processed_img)[0]
            graph_path = self.create_prediction_graph(img, predictions)

            # Uygunluk değerlendirmesi
            mask_status = predictions[self.class_names.index("Mask")] > 0.5
            detected_count = sum(1 for pred in predictions if pred > 0.5)

            if mask_status and detected_count >= 3:
                compliance_status = "UYGUN"
                compliance_color = "green"
                compliance_reason = "Maske bulundu ve en az 3 koruyucu ekipman tespit edildi."
            else:
                compliance_status = "UYGUN DEGIL"
                compliance_color = "red"
                reasons = []
                if not mask_status:
                    reasons.append("Maske bulunamadi")
                if detected_count < 3:
                    reasons.append(f"Sadece {detected_count} koruyucu ekipman tespit edildi (en az 3 gereklidir)")
                compliance_reason = " ve ".join(reasons)

            report_path = self.create_pdf(
                image_path=self.current_image_path,
                predictions=predictions,
                graph_path=graph_path,
                compliance_status=compliance_status,
                compliance_color=compliance_color,
                compliance_reason=compliance_reason
            )

            if os.path.exists(graph_path):
                os.remove(graph_path)

            result_text = "Tespit Sonuçları:\n"
            for class_name, pred in zip(self.class_names, predictions):
                result_text += f"{class_name}: %{pred*100:.1f} {'(VAR)' if pred > 0.5 else '(YOK)'}\n"

            result_text += f"\nUygunluk Durumu: {compliance_status}\nNedeni: {compliance_reason}"

            self.result_label.config(
                text=f"Rapor basariyla olusturuldu!\n\n{result_text}\nRapor dosyasi: {report_path}",
                fg="green"
            )

            try:
                os.startfile(os.path.dirname(os.path.abspath(report_path)))
            except OSError:
                pass

        except Exception as e:
            messagebox.showerror("Hata", f"Rapor oluşturulurken hata:\n{str(e)}")
            self.result_label.config(text="Rapor oluşturulamadı!", fg="red")

    def create_prediction_graph(self, original_img, predictions):
        """Görselleştirme grafiği oluşturur"""
        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
        plt.title("Input Image")
        plt.axis('off')

        plt.subplot(1, 2, 2)
        y_pos = np.arange(len(self.class_names))
        colors = ['green' if pred > 0.5 else 'red' for pred in predictions]
        plt.barh(y_pos, predictions, align='center', color=colors)
        plt.yticks(y_pos, self.class_names)
        plt.xlabel('Probability')
        plt.xlim([0, 1])
        plt.title('Class Probabilities')

        graph_path = "temp/prediction_graph.png"
        plt.savefig(graph_path, bbox_inches='tight')
        plt.close()

        return graph_path

    def create_pdf(self, image_path, predictions, graph_path, compliance_status, compliance_color, compliance_reason):
        """PDF raporu oluşturur"""
        pdf = FPDF()
        pdf.add_page()

        # Başlık
        pdf.set_font('Arial', 'B', 16)
        pdf.cell(0, 10, 'PPE DETECTION REPORT - COVID-19', ln=1, align='C')
        pdf.ln(10)

        # Rapor bilgileri
        pdf.set_font('Arial', '', 12)
        pdf.cell(0, 10, f'Report Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', ln=1)
        pdf.cell(0, 10, f'Image: {os.path.basename(image_path)}', ln=1)

        # Uygunluk durumu
        pdf.set_font('Arial', 'B', 14)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(0, 10, 'Compliance Status:', ln=1)

        if compliance_color == "green":
            pdf.set_text_color(0, 128, 0)
        else:
            pdf.set_text_color(255, 0, 0)

        pdf.cell(0, 10, f'{compliance_status} - {compliance_reason}', ln=1)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(10)

        # Sonuçlar tablosu
        pdf.set_font('Arial', 'B', 14)
        pdf.cell(0, 10, 'Detection Results:', ln=1)

        pdf.set_fill_color(200, 220, 255)
        pdf.cell(90, 10, 'Equipment', 1, 0, 'C', 1)
        pdf.cell(50, 10, 'Status', 1, 0, 'C', 1)
        pdf.cell(0, 10, 'Probability', 1, 1, 'C', 1)

        pdf.set_font('Arial', '', 12)
        for class_name, pred in zip(self.class_names, predictions):
            status = "PRESENT" if pred > 0.5 else "MISSING"
            color = (0, 128, 0) if pred > 0.5 else (255, 0, 0)

            pdf.set_text_color(0, 0, 0)
            pdf.cell(90, 10, class_name, 1)

            pdf.set_text_color(*color)
            pdf.cell(50, 10, status, 1, 0, 'C')

            pdf.set_text_color(0, 0, 0)
            pdf.cell(0, 10, f'{pred*100:.2f}%', 1, 1, 'C')

        pdf.ln(15)

        # Ekipman açıklamaları
        pdf.set_font('Arial', 'B', 14)
        pdf.cell(0, 10, 'PPE Equipment Importance:', ln=1)
        pdf.set_font('Arial', '', 12)

        for class_name in self.class_names:
            pdf.set_font('Arial', 'B', 12)
            pdf.cell(0, 10, f'{class_name}:', ln=1)
            pdf.set_font('Arial', '', 12)
            pdf.multi_cell(0, 8, self.class_descriptions[class_name])
            pdf.ln(5)

        # Görseller
        pdf.add_page()
        pdf.set_font('Arial', 'B', 14)
        pdf.cell(0, 10, 'Visual Analysis:', ln=1)

        temp_img_path = "temp/temp_img.jpg"
        img = Image.open(image_path)
        img.thumbnail((200, 200))
        img.save(temp_img_path)
        pdf.image(temp_img_path, x=10, w=90, title="Original Image")
        os.remove(temp_img_path)

        pdf.image(graph_path, x=10, y=40, w=180, title="Detection Probabilities")

        report_filename = f"output_reports/report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        pdf.output(report_filename)

        return report_filename


if __name__ == "__main__":
    root = tk.Tk()
    app = PPE_Reporter_GUI(root)
    root.mainloop()
