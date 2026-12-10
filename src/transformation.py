import sys
import os
import argparse
from pathlib import Path
from typing import Tuple, Dict
import numpy as np
import cv2
import matplotlib.pyplot as plt

class ImageTransformer:
    VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')

    def __init__(self):
        self.images_dir = Path("images")
        self.images_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def apply_gaussian_blur(img: np.ndarray, kernel_size: int = 15) -> np.ndarray:
        return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

    @staticmethod
    def create_mask(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_green = np.array([25, 35, 35])
        upper_green = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        masked_img = cv2.bitwise_and(img, img, mask=mask)
        return mask, masked_img

    @staticmethod
    def draw_roi(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        roi_img = img.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(roi_img, (x, y), (x + w, y + h), (255, 0, 0), 3)
        return roi_img

    @staticmethod
    def analyze_object(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        analyzed_img = img.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            cv2.drawContours(analyzed_img, [c], -1, (255, 0, 255), 3)
            if len(c) >= 5:
                ellipse = cv2.fitEllipse(c)
                cv2.ellipse(analyzed_img, ellipse, (255, 0, 255), 2)
        return analyzed_img

    @staticmethod
    def draw_pseudolandmarks(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        landmarks_img = img.copy()
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            step = max(1, len(c) // 40)
            points = c[::step]
            for i, pt in enumerate(points):
                x, y = pt[0]
                color = (255, 0, 255) if i % 2 == 0 else (0, 165, 255)
                cv2.circle(landmarks_img, (x, y), 4, color, -1)
        return landmarks_img

    def get_transformations(self, img_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        blur = self.apply_gaussian_blur(img_rgb)
        mask, masked_img = self.create_mask(img_bgr)
        roi = self.draw_roi(img_rgb, mask)
        analyze = self.analyze_object(img_rgb, mask)
        landmarks = self.draw_pseudolandmarks(img_rgb, mask)

        return {
            "Figure IV.1: Original": img_rgb,
            "Figure IV.2: Gaussian blur": blur,
            "Figure IV.3: Mask": masked_img,
            "Figure IV.4: Roi objects": roi,
            "Figure IV.5: Analyze object": analyze,
            "Figure IV.6: Pseudolandmarks": landmarks
        }

    def plot_and_save_single_file(self, file_path: Path) -> None:
        if not file_path.exists():
            print(f"Ошибка: Файл {file_path} не найден.")
            return

        img_bgr = cv2.imread(str(file_path))
        if img_bgr is None:
            print(f"Не удалось прочитать изображение: {file_path}")
            return

        transformations = self.get_transformations(img_bgr)
        fig, axes = plt.subplots(3, 2, figsize=(10, 12))
        fig.canvas.manager.set_window_title(f"Transformations - {file_path.name}")

        for ax, (title, img_data) in zip(axes.ravel(), transformations.items()):
            ax.imshow(img_data)
            ax.set_title(title, fontsize=12, pad=6)
            ax.set_xticks(np.arange(0, img_data.shape[1], 50))
            ax.set_yticks(np.arange(0, img_data.shape[0], 50))
            ax.tick_params(axis='both', which='major', labelsize=8)

        plt.tight_layout()
        transform_save_path = self.images_dir / f"{file_path.stem}_transformations.png"
        fig.savefig(transform_save_path, dpi=300, bbox_inches='tight')
        print(f"Рисунок трансформаций сохранен в: {transform_save_path.resolve()}")
        plt.show()
        self.plot_and_save_color_histogram(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), file_path)

    def plot_and_save_color_histogram(self, img_rgb: np.ndarray, file_path: Path) -> None:
        fig = plt.figure(figsize=(9, 5))
        plt.style.use('ggplot')

        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        colors = {
            'red': (img_rgb[:, :, 0], 'red'),
            'green': (img_rgb[:, :, 1], 'green'),
            'blue': (img_rgb[:, :, 2], 'blue'),
            'hue': (hsv[:, :, 0], 'purple'),
            'saturation': (hsv[:, :, 1], 'cyan'),
            'value': (hsv[:, :, 2], 'orange')
        }

        total_pixels = img_rgb.shape[0] * img_rgb.shape[1]

        for label, (channel, color) in colors.items():
            hist, _ = np.histogram(channel, bins=256, range=(0, 256))
            pct_hist = (hist / total_pixels) * 100
            plt.plot(pct_hist, label=label, color=color, linewidth=1.5)

        plt.title('Color Channel Histogram')
        plt.xlabel('Pixel intensity')
        plt.ylabel('Proportion of pixels (%)')
        plt.legend(title='color Channel', loc='upper right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        hist_save_path = self.images_dir / f"{file_path.stem}_histogram.png"
        fig.savefig(hist_save_path, dpi=300, bbox_inches='tight')
        print(f"Рисунок гистограммы сохранен в: {hist_save_path.resolve()}")
        plt.show()

    def process_directory(self, src_dir: Path, dst_dir: Path) -> None:
        if not src_dir.exists():
            print(f"Ошибка: Исходный каталог {src_dir} не найден.")
            return

        dst_dir.mkdir(parents=True, exist_ok=True)
        count = 0

        for root, _, files in os.walk(src_dir):
            for file in files:
                if file.lower().endswith(self.VALID_EXTENSIONS):
                    src_file = Path(root) / file
                    img_bgr = cv2.imread(str(src_file))
                    if img_bgr is None:
                        continue
                    rel_path = src_file.relative_to(src_dir)
                    out_subdir = dst_dir / rel_path.parent
                    out_subdir.mkdir(parents=True, exist_ok=True)
                    transformations = self.get_transformations(img_bgr)
                    stem = src_file.stem
                    for title, img_data in transformations.items():
                        suffix = title.split(':')[1].strip().replace(' ', '_').lower()
                        out_name = f"{stem}_{suffix}.jpg"
                        out_path = out_subdir / out_name
                        cv2.imwrite(str(out_path), cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR))
                    count += 1
        print(f"Успешно обработано изображений: {count}. Результаты сохранены в '{dst_dir}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Image Transformation and Feature Extraction Module")
    parser.add_argument("path", nargs="?", type=str, help="Путь к отдельному изображению")
    parser.add_argument("-src", "--src", type=str, help="Исходная директория с изображениями")
    parser.add_argument("-dst", "--dst", type=str, help="Целевая директория для сохранения результатов")

    args = parser.parse_args()
    transformer = ImageTransformer()

    if args.src and args.dst:
        transformer.process_directory(Path(args.src).resolve(), Path(args.dst).resolve())
    elif args.path:
        transformer.plot_and_save_single_file(Path(args.path).resolve())
    else:
        parser.print_help()