"""ДЗ №4: построение карт давления и сохранение field_data.npz.
AI_USAGE
--------
При подготовке этого файла использовался ИИ-ассистент для рефакторинга:
разбиения монолитной main() на функции, устранения необходимости в
allow_pickle=True при сохранении/чтении npz и добавления строгой
валидации форм, типов и значений массивов.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
def load_hw03_data(viz_data_path: Path) -> dict[str, np.ndarray]:
    """Загружает данные из ДЗ №3 и валидирует их базовые свойства."""
    assert viz_data_path.exists(), f"Файл не найден: {viz_data_path}"
    loaded_data = np.load(viz_data_path, allow_pickle=False)
    data = {
        "time_h": loaded_data["time_h"],
        "well_pressure_mpa": loaded_data["well_pressure_mpa"],
        "well_id": np.asarray(loaded_data["well_id"].tolist(), dtype=str),
        "radius_m": loaded_data["radius_m"],
        "observation_pressure_mpa": loaded_data["observation_pressure_mpa"],
    }
    assert data["time_h"].shape == (13,)
    assert data["well_pressure_mpa"].shape == (13,)
    assert data["well_id"].shape == (7,)
    assert data["radius_m"].shape == (7,)
    assert data["observation_pressure_mpa"].shape == (7,)
    assert np.all(np.diff(data["time_h"]) > 0), "time_h должна быть строго возрастающей"
    assert np.all(np.diff(data["radius_m"]) > 0), "radius_m должна быть строго возрастающей"
    assert (data["radius_m"] > 0).all(), "radius_m должна быть строго положительной"
    return data
def calculate_pressure_field(
    well_pressure_mpa: np.ndarray, observation_pressure_mpa: np.ndarray
) -> np.ndarray:
    """Создаёт учебное двумерное поле давления."""
    time_component = well_pressure_mpa - well_pressure_mpa[0]
    radius_component = observation_pressure_mpa - observation_pressure_mpa[0]
    pressure_field = (
        well_pressure_mpa[0]
        + time_component[:, np.newaxis]
        + radius_component[np.newaxis, :]
    )
    assert pressure_field.shape == (13, 7), f"Ожидалась форма (13, 7), получено {pressure_field.shape}"
    return pressure_field
def plot_pressure_maps(
    time_h: np.ndarray,
    radius_m: np.ndarray,
    field_for_plot: np.ndarray,
    vmin: float,
    vmax: float,
    levels: np.ndarray,
    out_dir: Path,
) -> None:
    """Строит и сохраняет figure с pcolormesh и contourf+contour."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    mesh = ax1.pcolormesh(
        time_h,
        radius_m,
        field_for_plot,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        edgecolors="k",
        linewidth=0.3,
    )
    ax1.set_yscale("log")
    ax1.set_xlabel("Время, ч")
    ax1.set_ylabel("Расстояние, м")
    ax1.set_title("A. Тепловая карта (pcolormesh)")
    fig.colorbar(mesh, ax=ax1).set_label("Давление, МПа")
    filled = ax2.contourf(
        time_h,
        radius_m,
        field_for_plot,
        levels=levels,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    lines = ax2.contour(
        time_h,
        radius_m,
        field_for_plot,
        levels=levels,
        colors="black",
        linewidths=0.6,
    )
    ax2.clabel(lines, fmt="%.2f")
    ax2.set_yscale("log")
    ax2.set_xlabel("Время, ч")
    ax2.set_ylabel("Расстояние, м")
    ax2.set_title("B. Заливка уровней и изолинии")
    fig.colorbar(filled, ax=ax2).set_label("Давление, МПа")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "pressure_maps.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / "pressure_maps.svg", bbox_inches="tight")
    plt.close(fig)
def plot_pressure_isolines(
    time_h: np.ndarray,
    radius_m: np.ndarray,
    field_for_plot: np.ndarray,
    levels: np.ndarray,
    out_dir: Path,
) -> None:
    """Строит и сохраняет figure только с изолиниями."""
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    isolines = ax.contour(
        time_h,
        radius_m,
        field_for_plot,
        levels=levels,
        cmap="viridis",
        linewidths=1.2,
    )
    ax.clabel(isolines, fmt="%.2f")
    ax.set_yscale("log")
    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Расстояние, м")
    ax.set_title("Изолинии давления")
    ax.grid(True, alpha=0.3)
    fig.colorbar(isolines, ax=ax).set_label("Давление, МПа")
    fig.savefig(out_dir / "pressure_isolines.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / "pressure_isolines.svg", bbox_inches="tight")
    plt.close(fig)
def save_field_data(
    time_h: np.ndarray,
    radius_m: np.ndarray,
    well_id: np.ndarray,
    pressure_field: np.ndarray,
    contour_levels: np.ndarray,
    npz_path: Path,
) -> None:
    """Сохраняет данные поля в .npz без object-полей (well_id как строка)."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    well_id_str = np.asarray(np.asarray(well_id).tolist(), dtype=str)
    np.savez(
        npz_path,
        time_h=np.asarray(time_h, dtype=float),
        radius_m=np.asarray(radius_m, dtype=float),
        well_id=well_id_str,
        pressure_field=np.asarray(pressure_field, dtype=float),
        contour_levels=np.asarray(contour_levels, dtype=float),
    )
def verify_field_data(npz_path: Path) -> None:
    """Загружает .npz с allow_pickle=False и строго проверяет ключи, типы, формы и значения."""
    with np.load(npz_path, allow_pickle=False) as data:
        expected_keys = {"time_h", "radius_m", "well_id", "pressure_field", "contour_levels"}
        assert set(data.files) == expected_keys, (
            f"Несоответствие ключей. Ожидалось: {expected_keys}, получено: {set(data.files)}"
        )
        for key in data.files:
            arr = data[key]
            assert arr.dtype != object, f"Поле {key} имеет недопустимый dtype=object"
            assert arr.size > 0, f"Поле {key} пуст"
            if np.issubdtype(arr.dtype, np.number):
                assert np.isfinite(arr).all(), f"Поле {key} содержит NaN или Inf"
            else:
                assert np.all(np.str_(arr) != ""), f"Поле {key} содержит пустые строки"
        assert data["time_h"].shape == (13,)
        assert data["radius_m"].shape == (7,)
        assert data["well_id"].shape == (7,) and data["well_id"].dtype.kind == "U", (
            "well_id должен быть вектором из 7 строк"
        )
        assert data["pressure_field"].shape == (13, 7)
        assert data["contour_levels"].shape == (9,)
def main() -> None:
    root_dir = Path(__file__).resolve().parents[2]
    viz_data_path = root_dir / "homeworks" / "hw03" / "viz_data.npz"
    fig_hw04_dir = root_dir / "figures" / "hw04"
    field_data_path = root_dir / "homeworks" / "hw04" / "field_data.npz"
    hw03_data = load_hw03_data(viz_data_path)
    pressure_field = calculate_pressure_field(
        hw03_data["well_pressure_mpa"],
        hw03_data["observation_pressure_mpa"],
    )
    field_for_plot = pressure_field.T
    vmin, vmax = float(pressure_field.min()), float(pressure_field.max())
    levels = np.linspace(vmin, vmax, 9)
    plot_pressure_maps(
        hw03_data["time_h"],
        hw03_data["radius_m"],
        field_for_plot,
        vmin,
        vmax,
        levels,
        fig_hw04_dir,
    )
    plot_pressure_isolines(
        hw03_data["time_h"],
        hw03_data["radius_m"],
        field_for_plot,
        levels,
        fig_hw04_dir,
    )
    save_field_data(
        hw03_data["time_h"],
        hw03_data["radius_m"],
        hw03_data["well_id"],
        pressure_field,
        levels,
        field_data_path,
    )
    verify_field_data(field_data_path)
    print("Все графики ДЗ №4 успешно построены, а файл field_data.npz строго проверен (allow_pickle=False)!")
if __name__ == "__main__":
    main()
