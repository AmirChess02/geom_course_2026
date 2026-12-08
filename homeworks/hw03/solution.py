"""ДЗ №3: построение графиков давления и сохранение viz_data.npz.
AI_USAGE
--------
При подготовке этого файла использовался ИИ-ассистент (ChatGPT/Claude)
для рефакторинга: разбиения монолитной main() на функции, добавления
проверок npz с allow_pickle=False и оформления docstring'ов.
Итоговый код проверен и протестирован автором; ответственность за
корректность несёт автор.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
def load_inputs(root_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Читает исходные CSV/TXT и валидирует их форму и отсутствие NaN."""
    pumping_path = root_dir / "data" / "raw" / "hw01" / "pumping_test.txt"
    wells_path = root_dir / "data" / "processed" / "hw01" / "wells_clean.csv"
    pumping_test = pd.read_csv(pumping_path, sep="\t")
    wells = pd.read_csv(wells_path)
    assert pumping_test.shape == (13, 4), "Неверная форма pumping_test"
    assert wells.shape[0] == 7, "Неверное количество скважин в wells"
    assert not pumping_test.isna().any().any(), "Найдены NaN в pumping_test"
    assert not wells.isna().any().any(), "Найдены NaN в wells"
    return pumping_test, wells
def prepare_arrays(pumping_test: pd.DataFrame, wells: pd.DataFrame) -> dict[str, np.ndarray]:
    """Извлекает массивы, сортирует наблюдательные скважины по радиусу,
    вычисляет падения давления. Возвращает словарь готовых массивов."""
    time_h = pumping_test["time_h"].to_numpy()
    boundary_pressure_mpa = pumping_test["boundary_pressure_mpa"].to_numpy()
    well_pressure_mpa = pumping_test["well_pressure_mpa"].to_numpy()
    well_id = wells["well_id"].to_numpy()
    radius_m = wells["radius_m"].to_numpy()
    observation_pressure_mpa = wells["pressure_mpa"].to_numpy()
    order = np.argsort(radius_m)
    well_id = well_id[order]
    radius_m = radius_m[order]
    observation_pressure_mpa = observation_pressure_mpa[order]
    pressure_drop_mpa = boundary_pressure_mpa - well_pressure_mpa
    observation_drop_mpa = 12.0 - observation_pressure_mpa
    return {
        "time_h": time_h,
        "boundary_pressure_mpa": boundary_pressure_mpa,
        "well_pressure_mpa": well_pressure_mpa,
        "pressure_drop_mpa": pressure_drop_mpa,
        "well_id": well_id,
        "radius_m": radius_m,
        "observation_pressure_mpa": observation_pressure_mpa,
        "observation_drop_mpa": observation_drop_mpa,
    }
def plot_panel_a(ax, time_h, boundary_pressure_mpa, well_pressure_mpa) -> None:
    """Панель A. Временные ряды давления."""
    ax.plot(time_h, boundary_pressure_mpa, label="Граница", marker="o", color="#1f77b4")
    ax.plot(time_h, well_pressure_mpa, label="Скважина", marker="s", color="#ff7f0e")
    ax.set_xlabel("Время, ч")
    ax.set_ylabel("Давление, МПа")
    ax.set_title("A. Временные ряды давления")
    ax.legend()
    ax.grid(True, alpha=0.3)
def plot_panel_b(ax, fig, radius_m, observation_pressure_mpa) -> None:
    """Панель B. Наблюдательные скважины (scatter + colorbar)."""
    sc = ax.scatter(
        radius_m,
        observation_pressure_mpa,
        c=observation_pressure_mpa,
        cmap="viridis",
        s=60,
        edgecolors="k",
    )
    ax.set_xlabel("Расстояние, м")
    ax.set_ylabel("Давление, МПа")
    ax.set_title("B. Наблюдательные скважины")
    ax.grid(True, alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Давление, МПа")
def plot_panel_c(ax, well_id, observation_drop_mpa) -> None:
    """Панель C. Снижение давления по скважинам (bar)."""
    ax.bar(well_id, observation_drop_mpa, color="#2ca02c", alpha=0.8, edgecolor="k")
    ax.set_xlabel("ID скважины")
    ax.set_ylabel("Падение давления, МПа")
    ax.set_title("C. Снижение давления по скважинам")
    ax.grid(True, axis="y", alpha=0.3)
def plot_panel_d(ax, boundary_pressure_mpa, well_pressure_mpa) -> None:
    """Панель D. Распределение давления (boxplot)."""
    ax.boxplot(
        [boundary_pressure_mpa, well_pressure_mpa],
        tick_labels=["Граница", "Скважина"],
        patch_artist=True,
        boxprops=dict(facecolor="#aec7e8", color="#1f77b4"),
        medianprops=dict(color="red", linewidth=1.5),
    )
    ax.set_ylabel("Давление, МПа")
    ax.set_title("D. Распределение давления")
    ax.grid(True, axis="y", alpha=0.3)
def save_figure(fig, out_dir: Path, stem: str) -> None:
    """Сохраняет фигуру в png (dpi=200) и svg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
def plot_pressure_overview(arrays: dict[str, np.ndarray], out_dir: Path) -> None:
    """Собирает 4 панели в одну фигуру и сохраняет её."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    plot_panel_a(axes[0, 0], arrays["time_h"], arrays["boundary_pressure_mpa"], arrays["well_pressure_mpa"])
    plot_panel_b(axes[0, 1], fig, arrays["radius_m"], arrays["observation_pressure_mpa"])
    plot_panel_c(axes[1, 0], arrays["well_id"], arrays["observation_drop_mpa"])
    plot_panel_d(axes[1, 1], arrays["boundary_pressure_mpa"], arrays["well_pressure_mpa"])
    save_figure(fig, out_dir, "pressure_overview")
def plot_distributions(arrays: dict[str, np.ndarray], out_dir: Path) -> None:
    """Сравнение Boxplot и Violin plot."""
    fig, (ax_box, ax_viol) = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    boundary = arrays["boundary_pressure_mpa"]
    well = arrays["well_pressure_mpa"]
    ax_box.boxplot(
        [boundary, well],
        tick_labels=["Граница", "Скважина"],
        patch_artist=True,
        boxprops=dict(facecolor="#ffbb78", color="#ff7f0e"),
        medianprops=dict(color="darkblue", linewidth=1.5),
    )
    ax_box.set_ylabel("Давление, МПа")
    ax_box.set_title("Boxplot")
    ax_box.grid(True, axis="y", alpha=0.3)
    ax_viol.violinplot([boundary, well], showmeans=True, showmedians=True)
    ax_viol.set_xticks([1, 2])
    ax_viol.set_xticklabels(["Граница", "Скважина"])
    ax_viol.set_ylabel("Давление, МПа")
    ax_viol.set_title("Violin plot")
    ax_viol.grid(True, axis="y", alpha=0.3)
    save_figure(fig, out_dir, "distributions")
NPZ_KEYS = (
    "time_h",
    "boundary_pressure_mpa",
    "well_pressure_mpa",
    "pressure_drop_mpa",
    "well_id",
    "radius_m",
    "observation_pressure_mpa",
    "observation_drop_mpa",
)
def save_viz_data(arrays: dict[str, np.ndarray], npz_path: Path) -> None:
    """Сохраняет .npz без object-полей (well_id - как U-строка),
    чтобы файл читался с allow_pickle=False."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: arrays[k] for k in NPZ_KEYS}
    payload["well_id"] = np.asarray(payload["well_id"], dtype=str)
    np.savez(npz_path, **payload)
def verify_viz_data(npz_path: Path) -> None:
    """Загружает .npz с allow_pickle=False и проверяет не только ключи,
    но и типы/формы/значения массивов."""
    with np.load(npz_path, allow_pickle=False) as data:
        for key in NPZ_KEYS:
            assert key in data.files, f"Ключ {key} отсутствует в .npz"
        for key in data.files:
            assert data[key].dtype != object, f"Поле {key} имеет dtype=object"
        well_id = data["well_id"]
        assert well_id.ndim == 1 and well_id.size == 7, "well_id: ожидался вектор из 7 элементов"
        assert well_id.dtype.kind == "U", f"well_id: ожидался строковый dtype, получен {well_id.dtype}"
        assert all(str(x).strip() for x in well_id), "well_id содержит пустые строки"
        expected_len = {
            "time_h": 13,
            "boundary_pressure_mpa": 13,
            "well_pressure_mpa": 13,
            "pressure_drop_mpa": 13,
            "radius_m": 7,
            "observation_pressure_mpa": 7,
            "observation_drop_mpa": 7,
        }
        for key, n in expected_len.items():
            arr = data[key]
            assert arr.ndim == 1 and arr.shape[0] == n, f"{key}: ожидалась форма ({n},), получено {arr.shape}"
            assert np.issubdtype(arr.dtype, np.number), f"{key}: нечисловой dtype {arr.dtype}"
            assert np.isfinite(arr).all(), f"{key}: содержит NaN/Inf"
        np.testing.assert_allclose(
            data["pressure_drop_mpa"],
            data["boundary_pressure_mpa"] - data["well_pressure_mpa"],
            rtol=1e-12, atol=1e-12,
            err_msg="pressure_drop_mpa не согласован с boundary - well",
        )
def main() -> None:
    root_dir = Path(__file__).resolve().parents[2]
    fig_hw03_dir = root_dir / "figures" / "hw03"
    npz_path = root_dir / "homeworks" / "hw03" / "viz_data.npz"
    pumping_test, wells = load_inputs(root_dir)
    arrays = prepare_arrays(pumping_test, wells)
    plot_pressure_overview(arrays, fig_hw03_dir)
    plot_distributions(arrays, fig_hw03_dir)
    save_viz_data(arrays, npz_path)
    verify_viz_data(npz_path)
    print("Все графики ДЗ №3 успешно построены, а файл viz_data.npz проверен!")
if __name__ == "__main__":
    main()
