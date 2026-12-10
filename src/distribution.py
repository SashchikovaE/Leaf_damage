import sys
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


class DatasetAnalyzer:
    VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')

    def __init__(self, target_dir: str):
        self.target_dir = Path(target_dir).resolve()
        self.plant_name = self.target_dir.name
        self.images_dir = Path("images")
        self.images_dir.mkdir(parents=True, exist_ok=True)

    def collect_distribution(self) -> pd.DataFrame:
        if not self.target_dir.exists():
            raise FileNotFoundError(f"Каталог не найден: {self.target_dir}")

        class_counts = {}
        for root, _, files in os.walk(self.target_dir):
            images = [f for f in files if f.lower().endswith(self.VALID_EXTENSIONS)]
            if images:
                rel_path = os.path.relpath(root, self.target_dir)
                class_label = rel_path.replace(os.sep, '_')
                if class_label == '.':
                    class_label = self.plant_name
                class_counts[class_label] = len(images)

        if not class_counts:
            return pd.DataFrame(columns=['Class', 'Count'])

        df = pd.DataFrame(list(class_counts.items()), columns=['Class', 'Count'])
        return df.sort_values(by='Count', ascending=False).reset_index(drop=True)

    def plot_and_save_distribution(self, df: pd.DataFrame) -> None:
        if df.empty:
            print("Нет данных для визуализации.")
            return

        plt.style.use('ggplot')
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f"{self.plant_name} class distribution", fontsize=16)

        bars = axes[0].bar(df['Class'], df['Count'], color='#5B72EE', edgecolor='black')
        axes[0].set_title('Количество изображений по классам')
        axes[0].set_xlabel('Классы')
        axes[0].set_ylabel('Количество')
        axes[0].tick_params(axis='x', rotation=45)

        for bar in bars:
            height = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f'{int(height)}',
                ha='center',
                va='bottom'
            )

        axes[1].pie(
            df['Count'],
            labels=df['Class'],
            autopct=lambda pct: f'{pct:.1f}%' if pct > 2 else '',
            startangle=140,
            wedgeprops={'edgecolor': 'white'}
        )
        axes[1].set_title('Доля каждого класса')

        plt.tight_layout()

        output_path = self.images_dir / f"{self.plant_name}_distribution_chart.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Диаграмма распределения сохранена в: {output_path.resolve()}")

        plt.show()

    def run(self) -> None:
        df = self.collect_distribution()
        if df.empty:
            print(f"Изображения в каталоге '{self.target_dir}' не найдены.")
            return
        print(df.to_string(index=False))
        print(f"\nВсего изображений: {df['Count'].sum()}")
        self.plot_and_save_distribution(df)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python distribution.py <путь_к_каталогу>")
        sys.exit(1)

    analyzer = DatasetAnalyzer(sys.argv[1])
    analyzer.run()