import sys
import os
import zipfile
from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import cv2
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

class LeafTrainer:
    VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')

    def __init__(self, data_dir: Path, output_zip: Path = Path("model_artifacts.zip")):
        self.data_dir = data_dir.resolve()
        self.output_zip = output_zip.resolve()
        self.temp_aug_dir = self.data_dir.parent / "temp_augmented_train"
        self.classes: List[str] = []
        self.model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)

    @staticmethod
    def extract_features(img_path: Path) -> np.ndarray:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise ValueError(f"Не удалось прочитать файл: {img_path}")

        img_bgr = cv2.resize(img_bgr, (128, 128))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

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

    def augment_image(self, img_path: Path, aug_type: int) -> np.ndarray:
        """Быстрая аугментация."""
        img = cv2.imread(str(img_path))
        if aug_type == 0:
            return cv2.flip(img, 1)
        elif aug_type == 1:
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), 15, 1.0)
            return cv2.warpAffine(img, M, (w, h))
        else:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.2, 0, 255)
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def prepare_dataset(self) -> Tuple[List[Path], List[int]]:
        print(f"[1/4] Поиск классов в: {self.data_dir}", flush=True)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Каталог не найден: {self.data_dir}")

        class_folders = [d for d in self.data_dir.iterdir() if d.is_dir()]
        self.classes = sorted([d.name for d in class_folders])

        if not self.classes:
            raise ValueError(f"В папке {self.data_dir} не найдены подкаталоги классов.")
        print(f"    Найденные классы ({len(self.classes)}): {self.classes}", flush=True)

        raw_dataset: Dict[str, List[Path]] = {}
        for cls_name in self.classes:
            cls_dir = self.data_dir / cls_name
            files = [p for p in cls_dir.rglob("*") if p.suffix.lower() in self.VALID_EXTENSIONS]
            raw_dataset[cls_name] = files
            print(f"    - Класс '{cls_name}': {len(files)} картинок", flush=True)

        max_count = max(len(files) for files in raw_dataset.values())
        print(f"[2/4] Балансировка выборки до {max_count} картинок на класс...", flush=True)

        self.temp_aug_dir.mkdir(parents=True, exist_ok=True)
        all_paths, all_labels = [], []

        for cls_idx, cls_name in enumerate(self.classes):
            out_cls_dir = self.temp_aug_dir / cls_name
            out_cls_dir.mkdir(parents=True, exist_ok=True)

            src_files = raw_dataset[cls_name]
            current_count = len(src_files)

            for p in src_files:
                dst = out_cls_dir / p.name
                if not dst.exists():
                    img = cv2.imread(str(p))
                    if img is not None:
                        cv2.imwrite(str(dst), img)
                all_paths.append(dst)
                all_labels.append(cls_idx)

            needed = max_count - current_count
            aug_idx = 0
            while needed > 0 and current_count > 0:
                src_path = src_files[aug_idx % current_count]
                aug_img = self.augment_image(src_path, aug_idx % 3)
                aug_name = f"{src_path.stem}_aug_{aug_idx}.jpg"
                aug_path = out_cls_dir / aug_name
                cv2.imwrite(str(aug_path), aug_img)

                all_paths.append(aug_path)
                all_labels.append(cls_idx)
                needed -= 1
                aug_idx += 1

        return all_paths, all_labels

    def train_and_evaluate(self):
        paths, labels = self.prepare_dataset()
        print(f"[3/4] Извлечение признаков из {len(paths)} файлов...", flush=True)
        X = np.array([self.extract_features(p) for p in paths])
        y = np.array(labels)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        print(f"    Обучающий набор: {len(X_train)} | Валидационный набор: {len(X_val)}", flush=True)
        print("[4/4] Обучение RandomForest...", flush=True)
        self.model.fit(X_train, y_train)

        val_preds = self.model.predict(X_val)
        acc = accuracy_score(y_val, val_preds)

        print("\n" + "=" * 50, flush=True)
        print("           ОТЧЕТ ПО КЛАССИФИКАЦИИ (МЕТРИКИ)", flush=True)
        print("=" * 50, flush=True)
        print(classification_report(y_val, val_preds, target_names=self.classes), flush=True)
        print("-" * 50, flush=True)
        print(f"ИТОГОВАЯ ТОЧНОСТЬ (ACCURACY): {acc * 100:.2f}%\n", flush=True)

        self.save_artifacts()

    def save_artifacts(self):
        print(f"Сохранение архива {self.output_zip.name}...", flush=True)
        model_file = "model.joblib"
        cls_file = "classes.npz"

        joblib.dump(self.model, model_file)
        np.savez(cls_file, classes=np.array(self.classes))

        with zipfile.ZipFile(self.output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(model_file, arcname=model_file)
            zipf.write(cls_file, arcname=cls_file)

            for root, _, files in os.walk(self.temp_aug_dir):
                for file in files:
                    fp = Path(root) / file
                    arcname = Path("augmented_dataset") / fp.relative_to(self.temp_aug_dir)
                    zipf.write(fp, arcname=arcname)

        if os.path.exists(model_file):
            os.remove(model_file)
        if os.path.exists(cls_file):
            os.remove(cls_file)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python train.py <путь_к_каталогу>")
        sys.exit(1)

    trainer = LeafTrainer(Path(sys.argv[1]))
    trainer.train_and_evaluate()