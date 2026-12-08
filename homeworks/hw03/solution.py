from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
def load_and_validate_inputs(root_dir: Path) -> dict[str, np.ndarray]:
    hw02_fig_dir = root_dir / "figures" / "hw02"
    pumping_path = root_dir / "data" / "raw" / "hw01" / "pumping_test.txt"
    wells_path = root_dir / "data" / "processed" / "hw01" / "wells_clean.csv"
    required_figures = [
        hw02_fig_dir / "pressure_over_time.svg",
        hw02_fig_dir / "pressure_by_radius.svg",
    ]
    for path in required_figures:
        assert path.exists(), f"Файл не найден: {path}"
        assert path.stat().st_size > 0, f"Файл пуст: {path}"
    pumping_test = pd.read_csv(pumping_path, sep="\t")
    wells = pd.read_csv(wells_path)
    assert pumping_test.shape == (13, 4), "Неверная форма pumping_test"
    assert wells.shape[0] == 7, "Неверное количество скважин в wells"
    assert not pumping_test.isna().any().any(), "Найдены NaN в pumping_test"
    assert not wells.isna().any().any(), "Найдены NaN в wells"
    time_h = pumping_test["time_h"].to_numpy(dtype=float)
    boundary_pressure_mpa = pumping_test["boundary_pressure_mpa"].to_numpy(dtype=float)
    well_pressure_mpa = pumping_test["well_pressure_mpa"].to_numpy(dtype=float)
    well_id = np.asarray(wells["well_id"].tolist(), dtype=str)
    radius_m = wells["radius_m"].to_numpy(dtype=float)
    observation_pressure_mpa = wells["pressure_mpa"].to_numpy(dtype=float)
    order = np.argsort(radius_m)
    well_id = well_id[order]
    radius_m = radius_m[order]
    observation_pressure_mpa = observation_pressure_mpa[order]
    return {
        "time_h": time_h,
        "boundary_pressure_mpa": boundary_pressure_mpa,
        "well_pressure_mpa": well_pressure_mpa,
        "pressure_drop_mpa": boundary_pressure_mpa - well_pressure_mpa,
        "well_id": well_id,
        "radius_m": radius_m,
        "observation_pressure_mpa": observation_pressure_mpa,
        "observation_drop_mpa": 12.0 - observation_pressure_mpa,
    }
def plot_pressure_overview(data: dict[str, np.ndarray], fig_hw03_dir: Path) -> None:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        constrained_layout=True,
    )
    ax_a = axes[0, 0]
    ax_a.plot(
        data["time_h"],
        data["boundary_pressure_mpa"],
        label="Граница",
        marker="o",
        color="#1f77b4",
    )
    ax_a.plot(
        data["time_h"],
        data["well_pressure_mpa"],
        label="Скважина",
        marker="s",
        color="#ff7f0e",
    )
    ax_a.set_xlabel("Время, ч")
    ax_a.set_ylabel("Давление, МПа")
    ax_a.set_title("A. Временные ряды давления")
    ax_a.legend()
    ax_a.grid(True, alpha=0.3)
    ax_b = axes[0, 1]
    sc = ax_b.scatter(
        data["radius_m"],
        data["observation_pressure_mpa"],
        c=data["observation_pressure_mpa"],
        cmap="viridis",
        s=60,
        edgecolors="k",
    )
    ax_b.set_xlabel("Расстояние, м")
    ax_b.set_ylabel("Давление, МПа")
    ax_b.set_title("B. Наблюдательные скважины")
    ax_b.grid(True, alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax_b)
    cbar.set_label("Давление, МПа")
    ax_c = axes[1, 0]
    ax_c.bar(
        data["well_id"],
        data["observation_drop_mpa"],
        color="#2ca02c",
        alpha=0.8,
        edgecolor="k",
    )
    ax_c.set_xlabel("ID скважины")
    ax_c.set_ylabel("Падение давления, МПа")
    ax_c.set_title("C. Снижение давления по скважинам")
    ax_c.grid(True, axis="y", alpha=0.3)
    ax_d = axes[1, 1]
    ax_d.boxplot(
        [data["boundary_pressure_mpa"], data["well_pressure_mpa"]],
        tick_labels=["Граница", "Скважина"],
        patch_artist=True,
        boxprops=dict(facecolor="#aec7e8", color="#1f77b4"),
        medianprops=dict(color="red", linewidth=1.5),
    )
    ax_d.set_ylabel("Давление, МПа")
    ax_d.set_title("D. Распределение давления")
    ax_d.grid(True, axis="y", alpha=0.3)
    fig.savefig(fig_hw03_dir / "pressure_overview.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_hw03_dir / "pressure_overview.svg", bbox_inches="tight")
    plt.close(fig)
def plot_distributions(data: dict[str, np.ndarray], fig_hw03_dir: Path) -> None:
    fig, (ax_box, ax_viol) = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    ax_box.boxplot(
        [data["boundary_pressure_mpa"], data["well_pressure_mpa"]],
        tick_labels=["Граница", "Скважина"],
        patch_artist=True,
        boxprops=dict(facecolor="#ffbb78", color="#ff7f0e"),
        medianprops=dict(color="darkblue", linewidth=1.5),
    )
    ax_box.set_ylabel("Давление, МПа")
    ax_box.set_title("Boxplot")
    ax_box.grid(True, axis="y", alpha=0.3)
    ax_viol.violinplot(
        [data["boundary_pressure_mpa"], data["well_pressure_mpa"]],
        showmeans=True,
        showmedians=True,
    )
    ax_viol.set_xticks([1, 2])
    ax_viol.set_xticklabels(["Граница", "Скважина"])
    ax_viol.set_ylabel("Давление, МПа")
    ax_viol.set_title("Violin plot")
    ax_viol.grid(True, axis="y", alpha=0.3)
    fig.savefig(fig_hw03_dir / "distributions.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_hw03_dir / "distributions.svg", bbox_inches="tight")
    plt.close(fig)
def save_and_verify_npz(viz_data_path: Path, data: dict[str, np.ndarray]) -> None:
    np.savez(viz_data_path, **data)
    expected_shapes = {
        "time_h": (13,),
        "boundary_pressure_mpa": (13,),
        "well_pressure_mpa": (13,),
        "pressure_drop_mpa": (13,),
        "well_id": (7,),
        "radius_m": (7,),
        "observation_pressure_mpa": (7,),
        "observation_drop_mpa": (7,),
    }
    with np.load(viz_data_path, allow_pickle=False) as loaded:
        for key, expected_shape in expected_shapes.items():
            assert key in loaded.files, f"Ключ {key} отсутствует в .npz"
            arr = loaded[key]
            assert arr.dtype != object, f"Массив {key} имеет объектный dtype"
            assert arr.shape == expected_shape, (
                f"Неверная форма {key}: {arr.shape}, ожидалось {expected_shape}"
            )
            assert arr.size > 0, f"Массив {key} пуст"
            if np.issubdtype(arr.dtype, np.floating):
                assert not np.isnan(arr).any(), f"Найдены NaN в {key}"
            else:
                assert np.all(np.str_(arr) != ""), f"Найдены пустые строки в {key}"
def main() -> None:
    root_dir = Path(__file__).resolve().parents[2]
    fig_hw03_dir = root_dir / "figures" / "hw03"
    fig_hw03_dir.mkdir(parents=True, exist_ok=True)
    viz_data_path = root_dir / "homeworks" / "hw03" / "viz_data.npz"
    data = load_and_validate_inputs(root_dir)
    plot_pressure_overview(data, fig_hw03_dir)
    plot_distributions(data, fig_hw03_dir)
    save_and_verify_npz(viz_data_path, data)
    print("Все графики ДЗ №3 успешно построены, а файл viz_data.npz проверен!")
if __name__ == "__main__":
    main()
