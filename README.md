# SEMGuard — обнаружение аппаратных подмен по SEM-снимкам

Исследовательский прототип для классификации стандартных ячеек и поиска несоответствий между SEM-изображением кристалла и проектной топологией GDSII.

## Что входит в репозиторий

- **Классификаторы:** ResNet18, EfficientNet-B0, ConvNeXt-Tiny, DINOv2.
- **Сегментация:** адаптер SAM 3 с положительной box-подсказкой, сформированной по совмещённым координатам GDSII/SEM.
- **Baseline:** median-template matching (упрощённый эталонный метод, не полная репликация ChipSuite).
- Подготовка данных, вырезание ячеек, group-aware train/validation/test split.
- Обучение, оценка классификации и score подозрительности.
- Streamlit demo, тесты и GitHub Actions.

## Быстрый запуск

Требуется Python 3.10 или 3.11 для основного пайплайна.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

python scripts/make_demo_dataset.py
python scripts/validate_manifest.py --csv data/demo/cells.csv
python scripts/train.py --csv data/demo/cells.csv --model resnet18 --epochs 2 --batch-size 16 --output-dir runs/demo_resnet
python scripts/evaluate.py --csv data/demo/cells.csv --checkpoint runs/demo_resnet/best.pt --split test --output-dir runs/demo_eval
```

Синтетические картинки — только smoke-test кода, не SEM и не научные данные.

## Сравнение моделей

```bash
python scripts/run_benchmark.py --csv data/metadata/cells_split.csv --models resnet18 efficientnet_b0 convnext_tiny dinov2_vits14 --epochs 30 --output-dir runs/90nm/benchmark
```

## Реальные данные

1. Получите датасет [Edmond](https://edmond.mpg.de/dataset.xhtml?persistentId=doi:10.17617/3.396Q7I).
2. Изучите [ChipSuite](https://github.com/emsec/ChipSuite) и используйте его проверенный процесс извлечения/совмещения координат GDSII и SEM с учётом stitching.
3. Подготовьте CSV с `image_path,cell_type,group_id,x1,y1,x2,y2`, где координаты — уже совмещённые пиксельные координаты SEM-тайла.
4. Вырежьте ячейки командой `python scripts/crop_cells.py --csv data/metadata/aligned_cells.csv --output-dir data/processed/gds_crops --write-updated-csv data/metadata/cells.csv`.
5. Создайте split по группам: `python scripts/make_splits.py --csv data/metadata/cells.csv --group-column group_id --output data/metadata/cells_split.csv`.

Не делайте случайное разделение соседних кропов одного SEM-тайла между train и test: это приводит к утечке данных.

## SAM 3

SAM 3 устанавливается отдельно в окружение Python 3.12+ в соответствии с [официальным репозиторием](https://github.com/facebookresearch/sam3). Для загрузки весов требуется доступ к [checkpoint на Hugging Face](https://huggingface.co/facebook/sam3). Скрипт `scripts/run_sam3_boxes.py` использует box prompt из совмещённых GDSII/SEM координат и сохраняет маски/кропы. Проверяйте IoU/Dice на небольшой экспертно размеченной выборке; модель не обучена специально распознавать стандартные ячейки.

## Научная осторожность

- Проектный тип из GDSII и физически присутствующий тип ячейки могут различаться в примерах с подменами. Не обучайте классификатор на атакованных экземплярах как на заведомо правильных метках.
- Несовпадение предсказания с ожидаемым типом — подозрительный сигнал, а не доказательство трояна.
- Метрики обнаружения атак требуют независимой разметки `is_tampered` и `expected_type`.
- SAM 3 box-маска не является ground-truth сегментацией.
- Template baseline в этом проекте упрощённый; называйте его median-template matching, если не воспроизвели оригинальные эвристики ChipSuite.
- В архив/репозиторий не добавляйте приватные SEM/GDSII данные и большие checkpoint-файлы.

## Скачать

Исходники доступны в этом репозитории. ZIP-архив GitHub: [Download ZIP](https://github.com/Ve-Po/project/archive/refs/heads/main.zip).

Подробный протокол экспериментов: [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md).
