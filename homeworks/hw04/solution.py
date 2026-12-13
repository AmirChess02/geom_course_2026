from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
def load_and_compute_field(viz_data_path: Path) -> dict[str, np.ndarray]:
    """Загружает данные ДЗ №3 при allow_pickle=False и рассчитывает 2D-поле давления."""
    assert viz_data_path.exists(), f"Файл не найден: {viz_data_path}"
    with np.load(viz_data_path, allow_pickle=False) as loaded_data:
        time_h = np.asarray(loaded_data["time_h"], dtype=float)
        well_pressure_mpa = np.asarray(loaded_data["well_pressure_mpa"], dtype=float)
        well_id = np.asarray(loaded_data["well_id"], dtype=str)
        radius_m = np.asarray(loaded_data["radius_m"], dtype=float)
        observation_pressure_mpa = np.asarray(
            loaded_data["observation_pressure_mpa"], dtype=float
        )
    assert time_h.shape == (13,)
    assert well_pressure_mpa.shape == (13,)
    assert well_id.shape == (7,)
    assert radius_m.shape == (7,)
    assert observation_pressure_mpa.shape == (7,)
    assert np.all(np.diff(time_h) > 0)
    assert np.all(np.diff(radius_m) > 0)
    assert (radius_m > 0).all()
    time_component = well_pressure_mpa - well_pressure_mpa[0]
    radius_component = observation_pressure_mpa - observation_pressure_mpa[0]
    pressure_field = (
        well_pressure_mpa[0]
        + time_component[:, np.newaxis]
        + radius_component[np.newaxis, :]
    )
    assert pressure_field.shape == (13, 7)
    field_for_plot = pressure_field.T
    assert field_for_plot.shape == (7, 13)
    levels = np.linspace(pressure_field.min(), pressure_field.max(), 9)
    return {
        "time_h": time_h,
        "radius_m": radius_m,
        "well_id": well_id,
        "pressure_field": pressure_field,
        "field_for_plot": field_for_plot,
        "contour_levels": levels,
    }
def plot_pressure_maps(
    time_h: np.ndarray,
    radius_m: np.ndarray,
    field_for_plot: np.ndarray,
    levels: np.ndarray,
    output_dir: Path,
) -> None:
    """Строит и сохраняет сравнение тепловой карты (pcolormesh) и изолиний (contourf + contour)."""
    vmin = float(field_for_plot.min())
    vmax = float(field_for_plot.max())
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
    cbar1 = fig.colorbar(mesh, ax=ax1)
    cbar1.set_label("Давление, МПа")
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
    cbar2 = fig.colorbar(filled, ax=ax2)
    cbar2.set_label("Давление, МПа")
    fig.savefig(output_dir / "pressure_maps.png", dpi=200, bbox_inches="tight")
    fig.savefig(output_dir / "pressure_maps.svg", bbox_inches="tight")
    plt.close(fig)
def plot_pressure_isolines(
    time_h: np.ndarray,
    radius_m: np.ndarray,
    field_for_plot: np.ndarray,
    levels: np.ndarray,
    output_dir: Path,
) -> None:
    """Строит и сохраняет отдельный график изолиний давления."""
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
    cbar = fig.colorbar(isolines, ax=ax)
    cbar.set_label("Давление, МПа")
    ax.grid(True, alpha=0.3)
    fig.savefig(output_dir / "pressure_isolines.png", dpi=200, bbox_inches="tight")
    fig.savefig(output_dir / "pressure_isolines.svg", bbox_inches="tight")
    plt.close(fig)
def save_and_verify_field_data(
    field_data_path: Path, expected_arrays: dict[str, np.ndarray]
) -> None:
    """Сохраняет field_data.npz без object-массивов и проверяет ключи, формы и значения."""
    np.savez(field_data_path, **expected_arrays)
    with np.load(field_data_path, allow_pickle=False) as loaded_field_data:
        assert set(loaded_field_data.files) == set(expected_arrays.keys()), (
            f"Набор ключей не совпадает: {loaded_field_data.files}"
        )
        for key, expected_arr in expected_arrays.items():
            actual_arr = loaded_field_data[key]
            assert actual_arr.dtype.kind != "O", f"Массив {key} имеет object-тип"
            assert actual_arr.shape == expected_arr.shape, (
                f"Неверная форма для {key}: {actual_arr.shape} != {expected_arr.shape}"
            )
            if expected_arr.dtype.kind in {"U", "S"}:
                assert np.array_equal(actual_arr, expected_arr), (
                    f"Значения строкового массива {key} не совпадают"
                )
            else:
                assert np.allclose(actual_arr, expected_arr), (
                    f"Значения числового массива {key} не совпадают"
                )
            print(f"OK: {key} -> shape={actual_arr.shape}, dtype={actual_arr.dtype}")
def main() -> None:
    root_dir = Path(__file__).resolve().parents[2]
    viz_data_path = root_dir / "homeworks" / "hw03" / "viz_data.npz"
    fig_hw04_dir = root_dir / "figures" / "hw04"
    fig_hw04_dir.mkdir(parents=True, exist_ok=True)
    field_data_path = root_dir / "homeworks" / "hw04" / "field_data.npz"
    computed = load_and_compute_field(viz_data_path)
    plot_pressure_maps(
        computed["time_h"],
        computed["radius_m"],
        computed["field_for_plot"],
        computed["contour_levels"],
        fig_hw04_dir,
    )
    plot_pressure_isolines(
        computed["time_h"],
        computed["radius_m"],
        computed["field_for_plot"],
        computed["contour_levels"],
        fig_hw04_dir,
    )
    arrays_to_save = {
        "time_h": computed["time_h"],
        "radius_m": computed["radius_m"],
        "well_id": computed["well_id"],
        "pressure_field": computed["pressure_field"],
        "contour_levels": computed["contour_levels"],
    }
    save_and_verify_field_data(field_data_path, arrays_to_save)
    print("Все графики ДЗ №4 успешно построены, а файл field_data.npz проверен при allow_pickle=False!")
if __name__ == "__main__":
    main()
