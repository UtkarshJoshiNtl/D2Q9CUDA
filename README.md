# lid-cavity
2D D2Q9 LBM (lattice Boltzmann) solver for the lid-driven cavity, written in CUDA.
It runs lid-driven cavity (Ghia et al. 1982).


- D2Q9, BGK collision, pull streaming 
- single precision
- square cavity only, uniform grid
- bounce-back on the three static walls
- lid velocity should stay small (Ma << 1); default is 0.1
- Zou/He velocity boundary on the moving lid
- dumps a VTK file (`velocity.vtk`) and a raw binary (`fields.bin`) you can load in numpy
- prints u_y along the horizontal centerline and u_x along the vertical centerline at the end

## build

Needs `nvcc` (CUDA toolkit). The Makefile targets `sm_86` by default (RTX 2050); change
`ARCH` if you have something else.

```sh
make
```

## run

```sh
./cavity                 # defaults: 256x256, Re=100
./cavity 256 100         # Nx  Re
./cavity 256 400 0.1     # Nx  Re  lid_u (lattice units, keep <= 0.1)
```

## check the result

```sh
python3 scripts/plot.py out/fields.bin
```

## next

- add a static one-level refined patch (block-structured AMR) around the lid corners
- maybe TRT collision option
- double precision toggle

## references

- Ghia, Ghia, Shin, *High-Re solutions for incompressible flow using the Navier-Stokes
  equations and a multigrid method*, J. Comput. Phys. 48, 387-411 (1982).
- Succi, *The Lattice Boltzmann Equation*, Oxford (2001).
- Zou, He, *On pressure and velocity boundary conditions for the lattice Boltzmann BGK
  model*, Phys. Fluids 9, 1591 (1997).
