"""Проверка Lab 3: сравнивает результат ./build/submission с эталоном на SciPy.

Запуск из папки lab3:
    python3 tests/check.py [картинка.png ...]
PNG из аргументов добавляются к встроенным тестам (RGB или серые, без alpha).
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

PROGRAM = Path("build/submission")
MODES = ["global", "shared"]


def to_gray(rgb):
    """Перевод в серое по формуле из задания (деление целочисленное)."""
    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)
    return ((299 * r + 587 * g + 114 * b + 500) // 1000).astype(np.uint8)


def reference_sobel(gray):
    """Эталон: две свёртки Собеля из SciPy, модуль, округление, ограничение 255."""
    height, width = gray.shape
    result = np.zeros((height, width), dtype=np.uint8)
    if height < 3 or width < 3:
        return result  # маленькая картинка: всё равно ноль
    pixels = gray.astype(np.int32)
    gx = ndimage.sobel(pixels, axis=1, mode="constant").astype(np.float64)
    gy = ndimage.sobel(pixels, axis=0, mode="constant").astype(np.float64)
    magnitude = np.sqrt(gx * gx + gy * gy)
    values = np.minimum(np.floor(magnitude + 0.5), 255).astype(np.uint8)
    result[1:-1, 1:-1] = values[1:-1, 1:-1]  # на внешней рамке ноль
    return result


def make_cases():
    """Список тестов: (название, картинка). Случайные данные с постоянным seed."""
    rng = np.random.default_rng(seed=1)
    cases = []
    cases.append(
        ("пример из задания", np.array([[20, 23, 26], [24, 27, 30], [28, 31, 34]], dtype=np.uint8))
    )
    cases.append(("постоянная картинка", np.full((64, 64), 100, dtype=np.uint8)))

    step = np.zeros((30, 50), dtype=np.uint8)
    step[:, 25:] = 255
    cases.append(("вертикальная граница", step))

    gradient = np.tile((np.arange(41) * 6).astype(np.uint8), (37, 1))
    cases.append(("градиент по x", gradient))

    for height, width in [(1, 1), (2, 2), (1, 10), (10, 1), (2, 7)]:
        cases.append(("маленькая", rng.integers(0, 256, (height, width), dtype=np.uint8)))
    for height, width in [(16, 16), (17, 17), (33, 15), (100, 77)]:
        cases.append(("случайная серая", rng.integers(0, 256, (height, width), dtype=np.uint8)))

    cases.append(("случайная RGB", rng.integers(0, 256, (45, 123, 3), dtype=np.uint8)))
    cases.append(("чёрно-белая шахматка", (rng.integers(0, 2, (50, 37)) * 255).astype(np.uint8)))
    return cases


def run_program(image, mode, folder):
    """Сохраняет картинку, запускает submission и возвращает результат (или None)."""
    input_path = folder / "input.png"
    output_path = folder / "output.png"
    output_path.unlink(missing_ok=True)
    Image.fromarray(image).save(input_path)
    command = [
        str(PROGRAM),
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--mode",
        mode,
    ]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        print(done.stderr.strip())
        return None
    result = Image.open(output_path)
    if result.mode != "L":
        print("выход не 8-битный серый PNG:", result.mode)
        return None
    return np.array(result)


def main():
    if not PROGRAM.exists():
        print(f"Нет {PROGRAM}: запустите из папки lab3 после сборки")
        return 2

    cases = make_cases()
    for path in sys.argv[1:]:
        cases.append((Path(path).name, np.array(Image.open(path))))

    # Сам эталон проверяем на примере из задания: в центре должно быть 40.
    expected = np.zeros((3, 3), dtype=np.uint8)
    expected[1, 1] = 40
    if not np.array_equal(reference_sobel(cases[0][1]), expected):
        print("Эталон не совпал с примером из задания")
        return 1

    print(f"{'тест':<24} {'размер':<10} {'режим':<7} {'макс. ошибка':>12} {'не совпало':>10}  итог")
    all_ok = True
    with tempfile.TemporaryDirectory() as temp:
        for name, image in cases:
            gray = to_gray(image) if image.ndim == 3 else image
            reference = reference_sobel(gray)
            for mode in MODES:
                result = run_program(image, mode, Path(temp))
                size = f"{gray.shape[1]}x{gray.shape[0]}"
                if result is None or result.shape != reference.shape:
                    all_ok = False
                    print(f"{name:<24} {size:<10} {mode:<7} {'-':>12} {'-':>10}  FAIL")
                    continue
                errors = np.abs(result.astype(np.int32) - reference.astype(np.int32))
                bad = int(np.count_nonzero(errors))
                ok = bad == 0  # допуск 0: ожидаем полное совпадение
                all_ok = all_ok and ok
                print(
                    f"{name:<24} {size:<10} {mode:<7} {errors.max():>12} {bad:>10}  {'OK' if ok else 'FAIL'}"
                )
    print("ALL OK" if all_ok else "FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
