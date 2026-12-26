#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define Q 9
#define TILE 16

/* D2Q9 lattice
 *
 *   6  2  5
 *    \ | /
 *   3--0--1
 *    / | \
 *   7  4  8
 */
__constant__ int CX[Q] = { 0, 1, 0,-1, 0, 1,-1,-1, 1 };
__constant__ int CY[Q] = { 0, 0, 1, 0,-1, 1, 1,-1,-1 };
__constant__ float WF[Q] = {
    4.0f/9.0f,
    1.0f/9.0f, 1.0f/9.0f, 1.0f/9.0f, 1.0f/9.0f,
    1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f
};
__constant__ int OPP[Q] = { 0, 3, 4, 1, 2, 7, 8, 5, 6 };

static void die(const char *msg) {
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

static void check_cuda(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "cuda error (%s): %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

__device__ __forceinline__ int idx(int x, int y, int nx) {
    return y * nx + x;
}

__global__ void init_eq(float *f, int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;

    int id = idx(x, y, nx);
    float rho = 1.0f;
    float ux = 0.0f, uy = 0.0f;
    for (int q = 0; q < Q; q++) {
        float cu = (float)CX[q] * ux + (float)CY[q] * uy;
        float feq = WF[q] * rho * (1.0f + 3.0f*cu + 4.5f*cu*cu - 1.5f*(ux*ux + uy*uy));
        f[q * nx * ny + id] = feq;
    }
}

__global__ void compute_macro(const float *f, float *rho, float *ux, float *uy,
                              int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;

    int id = idx(x, y, nx);
    float r = 0.0f, u = 0.0f, v = 0.0f;
    for (int q = 0; q < Q; q++) {
        float fq = f[q * nx * ny + id];
        r += fq;
        u += fq * (float)CX[q];
        v += fq * (float)CY[q];
    }
    if (r > 1e-12f) { u /= r; v /= r; } else { r = 1.0f; u = 0.0f; v = 0.0f; }
    rho[id] = r;
    ux[id] = u;
    uy[id] = v;
}

/* collide at each cell, then stream (pull) into f_out.
 * bounce-back for static walls (and anything out-of-domain).
 * the top lid gets corrected by lid_zouhe() after this. */
__global__ void collide_stream(const float *f_in, float *f_out,
                               const float *rho, const float *ux, const float *uy,
                               int nx, int ny, float omega) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;

    int id = idx(x, y, nx);
    int n = nx * ny;

    for (int q = 0; q < Q; q++) {
        /* pull: source cell for direction q */
        int sx = x - CX[q];
        int sy = y - CY[q];

        float val;
        if (sx < 0 || sx >= nx || sy < 0 || sy >= ny) {
            /* half-way bounce-back: reflect off the wall */
            int oq = OPP[q];
            float r = rho[id];
            float u = ux[id];
            float v = uy[id];
            float cu = (float)CX[oq] * u + (float)CY[oq] * v;
            float feq = WF[oq] * r * (1.0f + 3.0f*cu + 4.5f*cu*cu - 1.5f*(u*u + v*v));
            val = f_in[oq * n + id] - omega * (f_in[oq * n + id] - feq);
        } else {
            int sid = idx(sx, sy, nx);
            float r = rho[sid];
            float u = ux[sid];
            float v = uy[sid];
            float cu = (float)CX[q] * u + (float)CY[q] * v;
            float feq = WF[q] * r * (1.0f + 3.0f*cu + 4.5f*cu*cu - 1.5f*(u*u + v*v));
            val = f_in[q * n + sid] - omega * (f_in[q * n + sid] - feq);
        }

        f_out[q * n + id] = val;
    }
}

/* Zou/He velocity BC for the moving lid (top row, y = ny-1).
 * lid moves in +x with velocity u_lid, uy = 0.
 * corners (x=0, x=nx-1) are left as stationary walls, matching the
 * Palabos cavity2d example which applies the lid velocity only on
 * x = 1..nx-2. */
__global__ void lid_zouhe(float *f, int nx, int ny, float u_lid) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = ny - 1;
    if (x >= nx || x == 0 || x == nx - 1) return;

    int id = idx(x, y, nx);
    int n = nx * ny;

    float f0 = f[0*n + id];
    float f1 = f[1*n + id];
    float f2 = f[2*n + id];
    float f3 = f[3*n + id];
    float f5 = f[5*n + id];
    float f6 = f[6*n + id];

    float rho = f0 + f1 + f3 + 2.0f * (f2 + f5 + f6);
    f[4*n + id] = f2;
    f[7*n + id] = f5 + 0.5f*(f1 - f3) - 0.5f*rho*u_lid;
    f[8*n + id] = f6 - 0.5f*(f1 - f3) + 0.5f*rho*u_lid;
}

static void write_vtk(const char *path, const float *ux, const float *uy,
                      const float *rho, int nx, int ny) {
    FILE *fp = fopen(path, "w");
    if (!fp) { perror(path); return; }

    fprintf(fp, "# vtk DataFile Version 3.0\n");
    fprintf(fp, "lid-driven cavity\n");
    fprintf(fp, "ASCII\n");
    fprintf(fp, "DATASET STRUCTURED_POINTS\n");
    fprintf(fp, "DIMENSIONS %d %d 1\n", nx, ny);
    fprintf(fp, "ORIGIN 0 0 0\n");
    fprintf(fp, "SPACING 1 1 1\n");
    fprintf(fp, "POINT_DATA %d\n", nx * ny);

    fprintf(fp, "VECTORS velocity float\n");
    for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
            int id = y * nx + x;
            fprintf(fp, "%g %g 0\n", ux[id], uy[id]);
        }
    }

    fprintf(fp, "SCALARS density float 1\n");
    fprintf(fp, "LOOKUP_TABLE default\n");
    for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
            fprintf(fp, "%g\n", rho[y * nx + x]);
        }
    }

    fclose(fp);
}

static void write_bin(const char *path, const float *ux, const float *uy,
                      const float *rho, int nx, int ny) {
    FILE *fp = fopen(path, "wb");
    if (!fp) { perror(path); return; }
    /* header: nx, ny, then ux, uy, rho */
    fwrite(&nx, sizeof(int), 1, fp);
    fwrite(&ny, sizeof(int), 1, fp);
    fwrite(ux, sizeof(float), (size_t)nx * ny, fp);
    fwrite(uy, sizeof(float), (size_t)nx * ny, fp);
    fwrite(rho, sizeof(float), (size_t)nx * ny, fp);
    fclose(fp);
}

/* Ghia et al. 1982, Re=100. u on vertical centerline, v on horizontal centerline. */
static const float ghia_u_y[] = {1.0000f,0.9766f,0.9688f,0.9609f,0.9531f,0.8516f,
    0.7344f,0.6172f,0.5000f,0.4531f,0.2813f,0.1719f,0.1016f,0.0703f,0.0625f,0.0547f,0.0000f};
static const float ghia_u[]   = {1.0000f,0.8412f,0.7887f,0.7372f,0.6872f,0.2315f,
    0.0033f,-0.1364f,-0.2058f,-0.2109f,-0.1566f,-0.1015f,-0.0643f,-0.0478f,-0.0419f,-0.0372f,0.0000f};
static const int   ghia_u_n = 17;

static const float ghia_v_x[] = {1.0000f,0.9688f,0.9609f,0.9531f,0.9453f,0.9063f,
    0.8594f,0.8047f,0.5000f,0.2344f,0.2266f,0.1563f,0.0938f,0.0781f,0.0703f,0.0625f,0.0000f};
static const float ghia_v[]   = {0.0000f,-0.0591f,-0.0739f,-0.0886f,-0.1031f,-0.1691f,
    -0.2245f,-0.2453f,0.0545f,0.1753f,0.1751f,0.1608f,0.1232f,0.1089f,0.1009f,0.0923f,0.0000f};
static const int   ghia_v_n = 17;

static float sample_u_along_y(const float *ux, int nx, int ny, float y_norm) {
    float yf = y_norm * (float)(ny - 1);
    int y0 = (int)yf;
    int y1 = y0 + 1;
    if (y1 >= ny) y1 = ny - 1;
    float t = yf - (float)y0;
    int xc = nx / 2;
    return ux[y0 * nx + xc] + t * (ux[y1 * nx + xc] - ux[y0 * nx + xc]);
}

static float sample_v_along_x(const float *uy, int nx, int ny, float x_norm) {
    float xf = x_norm * (float)(nx - 1);
    int x0 = (int)xf;
    int x1 = x0 + 1;
    if (x1 >= nx) x1 = nx - 1;
    float t = xf - (float)x0;
    int yc = ny / 2;
    return uy[yc * nx + x0] + t * (uy[yc * nx + x1] - uy[yc * nx + x0]);
}

static void print_centerlines(const float *ux, const float *uy, int nx, int ny, float u_lid) {
    printf("\n--- u_x along vertical centerline (x=0.5), Re comparison ---\n");
    printf("%8s %10s %10s %10s\n", "y", "sim", "ghia", "diff");
    for (int i = 0; i < ghia_u_n; i++) {
        float sim = sample_u_along_y(ux, nx, ny, ghia_u_y[i]) / u_lid;
        printf("%8.4f %10.4f %10.4f %10.4f\n", ghia_u_y[i], sim, ghia_u[i], sim - ghia_u[i]);
    }

    printf("\n--- u_y along horizontal centerline (y=0.5) ---\n");
    printf("%8s %10s %10s %10s\n", "x", "sim", "ghia", "diff");
    for (int i = 0; i < ghia_v_n; i++) {
        float sim = sample_v_along_x(uy, nx, ny, ghia_v_x[i]) / u_lid;
        printf("%8.4f %10.4f %10.4f %10.4f\n", ghia_v_x[i], sim, ghia_v[i], sim - ghia_v[i]);
    }
}

int main(int argc, char **argv) {
    int nx = 256;
    int re = 100;
    float u_lid = 0.1f;
    float tol = 1e-7f;   // stop when max |du|/u_lid drops below this
    int max_steps = 0;   // 0 = auto (see below)
    int check_every = 1000;

    if (argc > 1) nx = atoi(argv[1]);
    if (argc > 2) re = atoi(argv[2]);
    if (argc > 3) u_lid = (float)atof(argv[3]);
    if (argc > 4) tol = (float)atof(argv[4]);
    if (argc > 5) max_steps = atoi(argv[5]);
    if (nx < 32 || nx > 4096) die("nx should be between 32 and 4096");
    if (re <= 0) die("Re must be positive");
    if (u_lid <= 0.0f || u_lid > 0.2f) die("lid_u should be in (0, 0.2]");
    if (tol <= 0.0f) die("tol must be positive");

    int ny = nx;
    float nu = u_lid * (float)(nx - 1) / (float)re;
    float tau = 3.0f * nu + 0.5f;
    float omega = 1.0f / tau;

    if (tau <= 0.5f || tau > 2.5f) {
        fprintf(stderr, "warning: tau=%g is outside a comfortable range [~0.55, 2.0]\n", tau);
        fprintf(stderr, "         try lowering lid_u or changing nx/Re\n");
    }

    /* rough steady-state rule; the residual check below usually stops earlier */
    int steps = 40000;
    if (nx >= 512) steps = 80000;
    if (max_steps > 0) steps = max_steps;

    printf("lid-driven cavity (D2Q9 BGK, single precision)\n");
    printf("  grid:  %d x %d\n", nx, ny);
    printf("  Re:    %d\n", re);
    printf("  u_lid: %g (lattice)\n", u_lid);
    printf("  nu:    %g\n", nu);
    printf("  tau:   %g  omega: %g\n", tau, omega);
    printf("  steps: %d (max), tol: %g\n", steps, tol);

    size_t n = (size_t)nx * (size_t)ny;
    size_t bytes_f = (size_t)Q * n * sizeof(float);
    size_t bytes_field = n * sizeof(float);

    float *d_f = NULL, *d_f2 = NULL;
    float *d_rho = NULL, *d_ux = NULL, *d_uy = NULL;

    check_cuda(cudaMalloc(&d_f, bytes_f), "malloc f");
    check_cuda(cudaMalloc(&d_f2, bytes_f), "malloc f2");
    check_cuda(cudaMalloc(&d_rho, bytes_field), "malloc rho");
    check_cuda(cudaMalloc(&d_ux, bytes_field), "malloc ux");
    check_cuda(cudaMalloc(&d_uy, bytes_field), "malloc uy");

    float *h_rho = (float *)malloc(bytes_field);
    float *h_ux = (float *)malloc(bytes_field);
    float *h_uy = (float *)malloc(bytes_field);
    float *h_ux_prev = (float *)malloc(bytes_field);
    float *h_uy_prev = (float *)malloc(bytes_field);
    if (!h_rho || !h_ux || !h_uy || !h_ux_prev || !h_uy_prev) die("host malloc failed");

    dim3 block(TILE, TILE);
    dim3 grid((nx + TILE - 1) / TILE, (ny + TILE - 1) / TILE);

    init_eq<<<grid, block>>>(d_f, nx, ny);
    check_cuda(cudaGetLastError(), "init_eq");
    check_cuda(cudaDeviceSynchronize(), "init_eq sync");

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    int steps_done = 0;
    bool have_prev = false;
    for (int step = 0; step < steps; step++) {
        compute_macro<<<grid, block>>>(d_f, d_rho, d_ux, d_uy, nx, ny);
        collide_stream<<<grid, block>>>(d_f, d_f2, d_rho, d_ux, d_uy, nx, ny, omega);

        int tblock = 128;
        int tgrid = (nx + tblock - 1) / tblock;
        lid_zouhe<<<tgrid, tblock>>>(d_f2, nx, ny, u_lid);

        float *tmp = d_f; d_f = d_f2; d_f2 = tmp;
        steps_done = step + 1;

        if (steps_done % check_every == 0) {
            check_cuda(cudaDeviceSynchronize(), "step sync");
            check_cuda(cudaMemcpy(h_ux, d_ux, bytes_field, cudaMemcpyDeviceToHost), "copy ux");
            check_cuda(cudaMemcpy(h_uy, d_uy, bytes_field, cudaMemcpyDeviceToHost), "copy uy");
            if (have_prev) {
                float maxd = 0.0f;
                for (size_t i = 0; i < n; i++) {
                    float dx = h_ux[i] - h_ux_prev[i];
                    float dy = h_uy[i] - h_uy_prev[i];
                    float d = sqrtf(dx * dx + dy * dy);
                    if (d > maxd) maxd = d;
                }
                float res = maxd / u_lid;
                printf("  step %d/%d  residual %.3e\n", steps_done, steps, res);
                if (res < tol) {
                    printf("  converged at step %d (residual %.3e < tol %g)\n", steps_done, res, tol);
                    break;
                }
            }
            memcpy(h_ux_prev, h_ux, bytes_field);
            memcpy(h_uy_prev, h_uy, bytes_field);
            have_prev = true;
        }
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    compute_macro<<<grid, block>>>(d_f, d_rho, d_ux, d_uy, nx, ny);
    check_cuda(cudaDeviceSynchronize(), "final macro");

    double mlups = ((double)nx * (double)ny * (double)steps_done) / (ms * 1000.0);
    printf("  time: %.2f s  (%.1f MLUPS)  steps done: %d\n", ms / 1000.0, mlups, steps_done);

    check_cuda(cudaMemcpy(h_rho, d_rho, bytes_field, cudaMemcpyDeviceToHost), "copy rho");
    check_cuda(cudaMemcpy(h_ux, d_ux, bytes_field, cudaMemcpyDeviceToHost), "copy ux");
    check_cuda(cudaMemcpy(h_uy, d_uy, bytes_field, cudaMemcpyDeviceToHost), "copy uy");

    mkdir("out", 0755);
    write_vtk("out/velocity.vtk", h_ux, h_uy, h_rho, nx, ny);
    write_bin("out/fields.bin", h_ux, h_uy, h_rho, nx, ny);
    printf("  wrote out/velocity.vtk and out/fields.bin\n");

    print_centerlines(h_ux, h_uy, nx, ny, u_lid);

    free(h_rho); free(h_ux); free(h_uy); free(h_ux_prev); free(h_uy_prev);
    cudaFree(d_f); cudaFree(d_f2);
    cudaFree(d_rho); cudaFree(d_ux); cudaFree(d_uy);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    return 0;
}
