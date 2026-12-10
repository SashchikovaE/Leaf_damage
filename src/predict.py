import sys
import zipfile
from pathlib import Path
from typing import Tuple, List
import numpy as np
import cv2
import joblib
import matplotlib.pyplot as plt

class LeafPredictor:
    def __init__(self, archive_path: Path = Path("model_artifacts.zip")):
        self.archive_path = archive_path.resolve()
        self.model = None
        self.classes: List[str] = []
        self.images_dir = Path("images")
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Извлекает модель и список классов из zip-архива."""
        if not self.archive_path.exists():
            raise FileNotFoundError(f"Архив с моделью не найден: {self.archive_path}. Сначала запустите train.py.")

        with zipfile.ZipFile(self.archive_path, 'r') as zipf:
            zipf.extract("model.joblib", path=".")
            zipf.extract("classes.npz", path=".")

        # 1. Загружаем модель
        self.model = joblib.load("model.joblib")

        # 2. Безопасно читаем classes.npz и сразу КРОЕМ файл с помощью 'with'
        with np.load("classes.npz") as classes_data:
            self.classes = classes_data['classes'].tolist()

        # 3. Теперь файлы полностью освобождены из памяти и их можно спокойно удалить
        Path("model.joblib").unlink(missing_ok=True)
        Path("classes.npz").unlink(missing_ok=True)

    @staticmethod
    def extract_features(img_bgr):
        img_resized = cv2.resize(img_bgr, (128, 128))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)

        features = []
        for ch in range(3):
            hist_rgb, _ = np.histogram(img_rgb[:, :, ch], bins=16, range=(0, 256))
            features.extend(hist_rgb)
            hist_hsv, _ = np.histogram(img_hsv[:, :, ch], bins=16, range=(0, 256))
            features.extend(hist_hsv)

        mean_rgb, std_rgb = cv2.meanStdDev(img_rgb)
        features.extend(mean_rgb.flatten())
        features.extend(std_rgb.flatten())

        feat_arr = np.array(features, dtype=np.float32)
        norm = np.linalg.norm(feat_arr)
        if norm > 0:
            feat_arr /= norm

        return feat_arr

    @staticmethod
    def segment_leaf(img_bgr):
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lower_green = np.array([20, 30, 30])
        upper_green = np.array([90, 255, 255])

        mask = cv2.inRange(hsv, lower_green, upper_green)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        result = np.ones_like(img_bgr) * 255
        result[mask > 0] = img_bgr[mask > 0]
        return result

    def predict(self, image_path):
        if not image_path.exists():
            raise FileNotFoundError(f"Файл изображения не найден: {image_path}")

        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise ValueError(f"Не удалось прочитать изображение: {image_path}")

        feat = self.extract_features(img_bgr)
        pred_idx = self.model.predict([feat])[0]
        predicted_class = self.classes[pred_idx]

        segmented_bgr = self.segment_leaf(img_bgr)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        segmented_rgb = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB)

        return predicted_class, img_rgb, segmented_rgb

    def display_and_save_prediction(self, image_path):
        """Визуализирует результат, сохраняет рисунок в папку images/ и отображает окно."""
        predicted_class, img_rgb, segmented_rgb = self.predict(image_path)

        fig = plt.figure(figsize=(10, 7), facecolor='#1e1e1e')
        gs = fig.add_gridspec(2, 2, height_ratios=[4, 1])

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax_text = fig.add_subplot(gs[1, :])

        ax1.imshow(img_rgb)
        ax1.axis('off')

        ax2.imshow(segmented_rgb)
        ax2.axis('off')

        ax_text.set_facecolor('#1e1e1e')
        ax_text.axis('off')

        text_content = f"===     DL classification     ===\n\nClass predicted : {predicted_class}"
        ax_text.text(
            0.5, 0.5, text_content,
            color='#55ff55', fontsize=16, fontweight='bold',
            ha='center', va='center'
        )
        plt.tight_layout()
        save_path = self.images_dir / f"prediction_result_{image_path.stem}.png"
        fig.savefig(save_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
        print(f"Рисунок классификации сохранен в: {save_path.resolve()}")
        plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python predict.py <путь_к_изображению>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    predictor = LeafPredictor()
    predictor.display_and_save_prediction(img_path)