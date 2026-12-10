import sys
import os
import random
from pathlib import Path
from typing import List, Tuple, Callable
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance

class ImageAugmenter:
    VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')

    def __init__(self):
        self.augmentations: List[Tuple[str, Callable[[Image.Image], Image.Image]]] = [
            ('Flip', self.aug_flip),
            ('Rotate', self.aug_rotate),
            ('Skew', self.aug_skew),
            ('Shear', self.aug_shear),
            ('Crop', self.aug_crop),
            ('Distortion', self.aug_distortion)
        ]
        self.images_dir = Path("images")
        self.images_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def aug_flip(img: Image.Image) -> Image.Image:
        return img.transpose(Image.FLIP_LEFT_RIGHT)

    @staticmethod
    def aug_rotate(img: Image.Image) -> Image.Image:
        angle = random.randint(15, 45)
        return img.rotate(angle, expand=False)

    @staticmethod
    def aug_skew(img: Image.Image) -> Image.Image:
        w, h = img.size
        return img.transform((w, h), Image.AFFINE, (1, 0.2, 0, 0, 1, 0), resample=Image.BICUBIC)

    @staticmethod
    def aug_shear(img: Image.Image) -> Image.Image:
        w, h = img.size
        return img.transform((w, h), Image.AFFINE, (1, 0, 0, 0.15, 1, 0), resample=Image.BICUBIC)

    @staticmethod
    def aug_crop(img: Image.Image) -> Image.Image:
        w, h = img.size
        cropped = img.crop((int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9)))
        return cropped.resize((w, h), Image.LANCZOS)

    @staticmethod
    def aug_distortion(img: Image.Image) -> Image.Image:
        img = ImageEnhance.Color(img).enhance(1.4)
        return ImageEnhance.Contrast(img).enhance(1.2)

    def process_single_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            print(f"Ошибка: Файл не найден по пути {file_path}")
            return

        stem = file_path.stem
        ext = file_path.suffix

        saved_images = []

        with Image.open(file_path) as img:
            img_rgb = img.convert('RGB')
            saved_images.append(("Original", img_rgb))

            for name, func in self.augmentations:
                aug_img = func(img_rgb)
                out_name = f"{stem}_{name}{ext}"
                out_path = self.images_dir / out_name
                aug_img.save(out_path)
                saved_images.append((name, aug_img))
                print(f"Сохранено фото: {out_path.resolve()}")

        fig, axes = plt.subplots(1, 7, figsize=(20, 4))
        for ax, (title, image) in zip(axes, saved_images):
            ax.imshow(image)
            ax.set_title(title, fontsize=10)
            ax.axis('off')

        plt.tight_layout()
        grid_output_path = self.images_dir / f"{stem}_augmentations_grid.png"
        fig.savefig(grid_output_path, dpi=300, bbox_inches='tight')
        print(f"Сводный рисунок аугментаций сохранен: {grid_output_path.resolve()}")
        plt.show()

    def balance_dataset(self, source_dir: Path, output_dir: Path) -> None:
        if not source_dir.exists():
            print(f"Исходная папка не найдена: {source_dir}")
            return

        class_counts = {}
        class_files = {}

        for root, _, files in os.walk(source_dir):
            valid_files = [f for f in files if f.lower().endswith(self.VALID_EXTENSIONS)]
            if valid_files:
                rel_path = Path(root).relative_to(source_dir)
                class_counts[rel_path] = len(valid_files)
                class_files[rel_path] = [Path(root) / f for f in valid_files]

        if not class_counts:
            print("Изображения для балансировки не найдены.")
            return
        max_count = max(class_counts.values())
        print(f"Целевое количество изображений на класс: {max_count}\n")
        for rel_path, files in class_files.items():
            out_class_dir = output_dir / rel_path
            out_class_dir.mkdir(parents=True, exist_ok=True)
            print(f"Обработка: {rel_path} (Исходно: {len(files)})")
            for file_path in files:
                with Image.open(file_path) as img:
                    img.save(out_class_dir / file_path.name)

            needed = max_count - len(files)
            iteration = 0

            while needed > 0:
                src_file = random.choice(files)
                name, func = self.augmentations[iteration % len(self.augmentations)]

                try:
                    with Image.open(src_file) as img:
                        img_rgb = img.convert('RGB')
                        aug_img = func(img_rgb)
                        new_name = f"{src_file.stem}_aug{iteration}_{name}{src_file.suffix}"
                        aug_img.save(out_class_dir / new_name)
                except Exception as e:
                    print(f"Ошибка при обработке {src_file.name}: {e}")

                needed -= 1
                iteration += 1

            print(f"Итог: {max_count} файлов в {rel_path}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование:")
        print("  Один файл:  python augmentation.py <путь_к_файлу>")
        print("  Папка:      python augmentation.py <путь_к_папке_датасета>")
        sys.exit(1)

    target_path = Path(sys.argv[1]).resolve()
    augmenter = ImageAugmenter()

    if target_path.is_file():
        augmenter.process_single_file(target_path)
    elif target_path.is_dir():
        balanced_dir = target_path.parent / f"{target_path.name}_balanced"
        augmenter.balance_dataset(target_path, balanced_dir)
    else:
        print("Указанный путь не существует.")