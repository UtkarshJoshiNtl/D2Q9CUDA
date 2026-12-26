#!/usr/bin/env python3
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ghia et al. 1982, Re=100
ghia_u_y = np.array([1.0000,0.9766,0.9688,0.9609,0.9531,0.8516,
                     0.7344,0.6172,0.5000,0.4531,0.2813,0.1719,
                     0.1016,0.0703,0.0625,0.0547,0.0000])
ghia_u   = np.array([1.0000,0.8412,0.7887,0.7372,0.6872,0.2315,
                     0.0033,-0.1364,-0.2058,-0.2109,-0.1566,-0.1015,
                     -0.0643,-0.0478,-0.0419,-0.0372,0.0000])

ghia_v_x = np.array([1.0000,0.9688,0.9609,0.9531,0.9453,0.9063,
                     0.8594,0.8047,0.5000,0.2344,0.2266,0.1563,
                     0.0938,0.0781,0.0703,0.0625,0.0000])
ghia_v   = np.array([0.0000,-0.0591,-0.0739,-0.0886,-0.1031,-0.1691,
                     -0.2245,-0.2453,0.0545,0.1753,0.1751,0.1608,
                     0.1232,0.1089,0.1009,0.0923,0.0000])


def load_fields(path):
    with open(path, "rb") as f:
        nx = np.fromfile(f, dtype=np.int32, count=1)[0]
        ny = np.fromfile(f, dtype=np.int32, count=1)[0]
        ux = np.fromfile(f, dtype=np.float32, count=nx * ny).reshape(ny, nx)
        uy = np.fromfile(f, dtype=np.float32, count=nx * ny).reshape(ny, nx)
        rho = np.fromfile(f, dtype=np.float32, count=nx * ny).reshape(ny, nx)
    return nx, ny, ux, uy, rho


def main():
    if len(sys.argv) < 2:
        print("usage: python3 scripts/plot.py out/fields.bin [lid_u]")
        sys.exit(1)

    path = sys.argv[1]
    lid_u = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1

    nx, ny, ux, uy, rho = load_fields(path)
    xc = nx // 2
    yc = ny // 2
    y = np.linspace(0, 1, ny)
    x = np.linspace(0, 1, nx)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(ghia_u, ghia_u_y, "ko", label="Ghia 1982", markersize=4)
    axes[0].plot(ux[:, xc] / lid_u, y, "-", label="sim")
    axes[0].set_xlabel("u / U_lid")
    axes[0].set_ylabel("y")
    axes[0].set_title("vertical centerline")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ghia_v_x, ghia_v, "ko", label="Ghia 1982", markersize=4)
    axes[1].plot(x, uy[yc, :] / lid_u, "-", label="sim")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("v / U_lid")
    axes[1].set_title("horizontal centerline")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out = "out/centerlines.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    plt.show()


if __name__ == "__main__":
    main()
