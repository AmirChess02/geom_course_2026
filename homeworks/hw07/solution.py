from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
EPOCH_K1 = 0
EPOCH_K2 = 8
CAMERA_EPOCH_K = 8
MASK_ERR_EPOCH_K = 8
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent.parent
NPZ_PATH = BASE_DIR / "data" / "thermal_history.npz"
FIG_DIR = REPO_ROOT / "figures" / "hw07"
FIG_DIR.mkdir(parents=True, exist_ok=True)
def pick_three_points(z_m: np.ndarray, active_mask: np.ndarray) -> list[tuple[str, int, int]]:
    js, is_ = np.where(active_mask)
    order = np.argsort(z_m[js])
    idxs = [order[0], order[len(order) // 2], order[-1]]
    labels = ["A", "B", "C"]
    return [(lbl, int(js[idx]), int(is_[idx])) for lbl, idx in zip(labels, idxs)]
def make_frame_temp(temp_3d: np.ndarray, active_3d: np.ndarray, k: int) -> np.ndarray:
    mask = active_3d[k] == 1
    t_frame = np.where(mask, temp_3d[k], np.nan)
    assert np.all(np.isfinite(t_frame[mask])), f"NaN inside active region at k={k}"
    assert np.all(np.isnan(t_frame[~mask])), f"Non-NaN outside active region at k={k}"
    return t_frame
def style_3d_ax(
    ax,
    x_m: np.ndarray,
    z_m: np.ndarray,
    title: str,
    elev: float,
    azim: float,
    zlim: tuple[float, float] = (17.0, 170.0),
) -> None:
    ax.set_xlim(float(x_m.min()), float(x_m.max()))
    ax.set_ylim(float(z_m.max()), float(z_m.min()))
    ax.set_zlim(*zlim)
    ax.set_box_aspect((1.2, 1.2, 0.8))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x, м")
    ax.set_ylabel("z, м")
    ax.set_zlabel("Температура, °C")
    ax.set_title(title)
def load_thermal_data(npz_path: Path) -> dict[str, np.ndarray]:
    """Загружает thermal_history.npz, проверяет инварианты сетки и строит X, Z."""
    assert npz_path.exists(), f"Файл не найден: {npz_path}"
    with np.load(npz_path, allow_pickle=False) as data:
        x_m = np.asarray(data["x_m"], dtype=float)
        z_m = np.asarray(data["z_m"], dtype=float)
        ages_ma = np.asarray(data["ages_ma"], dtype=float)
        temp_3d = np.asarray(data["temperature_C"], dtype=float)
        active_3d = np.asarray(data["active"], dtype=int)
    assert temp_3d.shape == (18, 112, 46)
    assert active_3d.shape == (18, 112, 46)
    assert np.all(np.diff(x_m) > 0) and np.all(np.diff(z_m) > 0)
    assert np.all(np.diff(ages_ma) < 0)
    assert set(np.unique(active_3d)).issubset({0, 1})
    X, Z = np.meshgrid(x_m, z_m, indexing="xy")
    assert X.shape == (112, 46) and Z.shape == (112, 46)
    assert X[10, 5] == x_m[5] and Z[10, 5] == z_m[10]
    assert X[50, 20] == x_m[20] and Z[50, 20] == z_m[50]
    common_js, common_is = np.where((active_3d[EPOCH_K1] == 1) & (active_3d[EPOCH_K2] == 1))
    cj, ci = int(common_js[len(common_js) // 2]), int(common_is[len(common_is) // 2])
    t_first = float(temp_3d[EPOCH_K1, cj, ci])
    t_second = float(temp_3d[EPOCH_K2, cj, ci])
    print(
        f"Common active cell: j={cj}, i={ci}, x={x_m[ci]:.2f}, z={z_m[cj]:.2f}, "
        f"T1={t_first:.2f}, T2={t_second:.2f}, T2-T1={t_second - t_first:.2f}",
        flush=True,
    )
    return {
        "x_m": x_m,
        "z_m": z_m,
        "ages_ma": ages_ma,
        "temp_3d": temp_3d,
        "active_3d": active_3d,
        "X": X,
        "Z": Z,
    }
def plot_comparison(
    x_m: np.ndarray,
    z_m: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    ages_ma: np.ndarray,
    temp_3d: np.ndarray,
    active_3d: np.ndarray,
    fig_dir: Path,
) -> None:
    """Строит и сохраняет сравнение pcolormesh, surface и wireframe для двух эпох."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), subplot_kw={})
    plt.subplots_adjust(wspace=0.28, hspace=0.35)
    for r in range(2):
        for c in [1, 2]:
            pos = axes[r, c].get_subplotspec()
            axes[r, c].remove()
            axes[r, c] = fig.add_subplot(pos, projection="3d")
    elev_cmp, azim_cmp = 28.0, -135.0
    mappable_for_cbar = None
    for row_idx, k in enumerate([EPOCH_K1, EPOCH_K2]):
        T_k = make_frame_temp(temp_3d, active_3d, k)
        age_val = ages_ma[k]
        pts = pick_three_points(z_m, active_3d[k] == 1)
        ax_map = axes[row_idx, 0]
        pm = ax_map.pcolormesh(X, Z, T_k, shading="nearest", cmap="viridis", vmin=17.0, vmax=170.0)
        mappable_for_cbar = pm
        ax_map.invert_yaxis()
        ax_map.set_aspect("equal")
        ax_map.set_xlim(float(x_m.min()), float(x_m.max()))
        ax_map.set_ylim(float(z_m.max()), float(z_m.min()))
        ax_map.set_xlabel("x, м")
        ax_map.set_ylabel("z, м")
        ax_map.set_title(f"Карта T (pcolormesh), {age_val:.0f} Ma")
        for lbl, j, i in pts:
            ax_map.scatter([x_m[i]], [z_m[j]], color="red", s=25, zorder=5)
            ax_map.text(x_m[i] + 30, z_m[j], lbl, color="white", fontsize=9, fontweight="bold")
        ax_surf = axes[row_idx, 1]
        ax_surf.plot_surface(
            X,
            Z,
            T_k,
            rcount=len(z_m),
            ccount=len(x_m),
            cmap="viridis",
            vmin=17.0,
            vmax=170.0,
            edgecolor="none",
        )
        style_3d_ax(ax_surf, x_m, z_m, f"Поверхность T (surface), {age_val:.0f} Ma", elev_cmp, azim_cmp)
        for lbl, j, i in pts:
            t_pt = float(T_k[j, i])
            ax_surf.scatter([x_m[i]], [z_m[j]], [t_pt], color="red", s=25)
            ax_surf.text(x_m[i], z_m[j], t_pt + 4.0, lbl, color="black", fontsize=8, fontweight="bold")
        ax_wire = axes[row_idx, 2]
        ax_wire.plot_wireframe(X, Z, T_k, rstride=1, cstride=1, color="teal", linewidth=0.45)
        style_3d_ax(ax_wire, x_m, z_m, f"Каркас T (wireframe), {age_val:.0f} Ma", elev_cmp, azim_cmp)
    fig.colorbar(mappable_for_cbar, ax=axes[:, 0], shrink=0.85, label="Температура, °C")
    fig.savefig(fig_dir / "comparison.png", dpi=120, bbox_inches="tight")
    fig.savefig(fig_dir / "comparison.svg", bbox_inches="tight")
    plt.close(fig)
def plot_camera_views(
    x_m: np.ndarray,
    z_m: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    ages_ma: np.ndarray,
    temp_3d: np.ndarray,
    active_3d: np.ndarray,
    fig_dir: Path,
) -> None:
    """Строит и сохраняет сравнение двух ракурсов камеры для 3D-поверхности."""
    T_cam = make_frame_temp(temp_3d, active_3d, CAMERA_EPOCH_K)
    pts_cam = pick_three_points(z_m, active_3d[CAMERA_EPOCH_K] == 1)
    fig_cam = plt.figure(figsize=(14, 6))
    angles = [
        (15.0, -60.0, "Ракурс 1: elev=15°, azim=-60°"),
        (35.0, -145.0, "Ракурс 2: elev=35°, azim=-145°"),
    ]
    surf_cam = None
    for idx_a, (el, az, ttl) in enumerate(angles, start=1):
        ax = fig_cam.add_subplot(1, 2, idx_a, projection="3d")
        surf_cam = ax.plot_surface(
            X,
            Z,
            T_cam,
            rcount=len(z_m),
            ccount=len(x_m),
            cmap="viridis",
            vmin=17.0,
            vmax=170.0,
            edgecolor="none",
        )
        style_3d_ax(ax, x_m, z_m, f"{ttl} ({ages_ma[CAMERA_EPOCH_K]:.0f} Ma)", el, az)
        for lbl, j, i in pts_cam:
            t_pt = float(T_cam[j, i])
            ax.scatter([x_m[i]], [z_m[j]], [t_pt], color="crimson", s=25)
            ax.text(x_m[i], z_m[j], t_pt + 4.0, lbl, color="black", fontsize=8, fontweight="bold")
    fig_cam.colorbar(surf_cam, shrink=0.75, label="Температура, °C")
    fig_cam.savefig(fig_dir / "camera.png", dpi=120, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig_cam)
def plot_mask_error(
    x_m: np.ndarray,
    z_m: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    ages_ma: np.ndarray,
    temp_3d: np.ndarray,
    active_3d: np.ndarray,
    fig_dir: Path,
) -> None:
    """Строит и сохраняет сравнение корректной маски NaN и ошибочной подстановки нуля."""
    inact_js, inact_is = np.where(active_3d[MASK_ERR_EPOCH_K] == 0)
    ij, ii = int(inact_js[len(inact_js) // 2]), int(inact_is[len(inact_is) // 2])
    print(
        f"Inactive cell (k={MASK_ERR_EPOCH_K}): j={ij}, i={ii}, "
        f"x={x_m[ii]:.2f}, z={z_m[ij]:.2f}, orig_T={temp_3d[MASK_ERR_EPOCH_K, ij, ii]}, zero_T=0.0",
        flush=True,
    )
    T_ok = make_frame_temp(temp_3d, active_3d, MASK_ERR_EPOCH_K)
    T_zero = np.nan_to_num(T_ok, nan=0.0)
    fig_err = plt.figure(figsize=(15, 6))
    plt.subplots_adjust(wspace=0.22)
    ax_l = fig_err.add_subplot(1, 2, 1, projection="3d")
    s_l = ax_l.plot_surface(
        X,
        Z,
        T_ok,
        rcount=len(z_m),
        ccount=len(x_m),
        cmap="viridis",
        vmin=0.0,
        vmax=170.0,
        edgecolor="none",
    )
    style_3d_ax(
        ax_l,
        x_m,
        z_m,
        f"Корректно (NaN вне области), {ages_ma[MASK_ERR_EPOCH_K]:.0f} Ma",
        28.0,
        -135.0,
        zlim=(0.0, 170.0),
    )
    ax_r = fig_err.add_subplot(1, 2, 2, projection="3d")
    ax_r.plot_surface(
        X,
        Z,
        T_zero,
        rcount=len(z_m),
        ccount=len(x_m),
        cmap="viridis",
        vmin=0.0,
        vmax=170.0,
        edgecolor="none",
    )
    style_3d_ax(
        ax_r,
        x_m,
        z_m,
        "Ошибочная замена: вне области T = 0",
        28.0,
        -135.0,
        zlim=(0.0, 170.0),
    )
    ax_r.scatter([x_m[ii]], [z_m[ij]], [0.0], color="red", s=40, zorder=10)
    # Смещаем подпись влево внутрь области сетки (ha="right"), чтобы текст не обрезался справа
    ax_r.text(
        x_m[ii] - 60.0,
        z_m[ij] - 120.0,
        14.0,
        f"({x_m[ii]:.0f}, {z_m[ij]:.0f}) -> 0 °C",
        color="red",
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    fig_err.colorbar(s_l, ax=[ax_l, ax_r], shrink=0.75, pad=0.04, label="Температура, °C")
    fig_err.savefig(fig_dir / "mask_error.png", dpi=120, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig_err)
def build_thermal_gif(
    x_m: np.ndarray,
    z_m: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    ages_ma: np.ndarray,
    temp_3d: np.ndarray,
    active_3d: np.ndarray,
    fig_dir: Path,
) -> None:
    """Создаёт GIF-анимацию эволюции температурного поля по всем 18 эпохам."""
    fig_anim = plt.figure(figsize=(8, 6))
    ax_anim = fig_anim.add_subplot(111, projection="3d")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=17.0, vmax=170.0))
    sm.set_array([])
    fig_anim.colorbar(sm, ax=ax_anim, shrink=0.75, label="Температура, °C")
    def update_frame(k_idx: int):
        ax_anim.cla()
        t_cur = make_frame_temp(temp_3d, active_3d, k_idx)
        ax_anim.plot_surface(
            X,
            Z,
            t_cur,
            rcount=len(z_m),
            ccount=len(x_m),
            cmap="viridis",
            vmin=17.0,
            vmax=170.0,
            edgecolor="none",
        )
        style_3d_ax(
            ax_anim,
            x_m,
            z_m,
            f"Возраст: {ages_ma[k_idx]:.1f} Ma (шаг {k_idx}/17)",
            elev=28.0,
            azim=-135.0,
            zlim=(17.0, 170.0),
        )
        return []
    anim = FuncAnimation(fig_anim, update_frame, frames=range(len(ages_ma)), interval=500, blit=False)
    anim.save(fig_dir / "thermal_history.gif", writer=PillowWriter(fps=2), dpi=100)
    plt.close(fig_anim)
def main() -> None:
    print("1/5 Loading thermal_history.npz...", flush=True)
    ctx = load_thermal_data(NPZ_PATH)
    print("2/5 Building comparison.png and comparison.svg...", flush=True)
    plot_comparison(
        ctx["x_m"], ctx["z_m"], ctx["X"], ctx["Z"],
        ctx["ages_ma"], ctx["temp_3d"], ctx["active_3d"], FIG_DIR
    )
    print("3/5 Building camera.png...", flush=True)
    plot_camera_views(
        ctx["x_m"], ctx["z_m"], ctx["X"], ctx["Z"],
        ctx["ages_ma"], ctx["temp_3d"], ctx["active_3d"], FIG_DIR
    )
    print("4/5 Building mask_error.png...", flush=True)
    plot_mask_error(
        ctx["x_m"], ctx["z_m"], ctx["X"], ctx["Z"],
        ctx["ages_ma"], ctx["temp_3d"], ctx["active_3d"], FIG_DIR
    )
    print("5/5 Building thermal_history.gif (18 frames)...", flush=True)
    build_thermal_gif(
        ctx["x_m"], ctx["z_m"], ctx["X"], ctx["Z"],
        ctx["ages_ma"], ctx["temp_3d"], ctx["active_3d"], FIG_DIR
    )
    print("Saved all figures to", FIG_DIR, flush=True)
if __name__ == "__main__":
    main()