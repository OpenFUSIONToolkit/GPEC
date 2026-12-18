# Forcing Terms

`ForcingTerms` specifies the external magnetic perturbation that drives the perturbed equilibrium: the spectrum of the normal field on the control surface at `psilim`, given as a file of (m, n) amplitudes or computed from the geometry of coils, saturated magnetic material, or thin-conductor currents solved by ThinCurr.
The `[ForcingTerms]` section is read when `[PerturbedEquilibrium]` runs. Every source it holds (a `forcing_data_file`, coil sets, magnetic materials, ThinCurr currents) drives the plasma, and their spectra are summed into the `ForcingField` that `perturbed_equilibrium` applies to the plasma response.

## Normalization

Internally every forcing is the unit-norm flux spectrum ``\Phi_x``, the Fourier amplitude of ``2\pi R\,(B_R\,\partial Z/\partial\theta - B_Z\,\partial R/\partial\theta)`` over the unit-norm angles ``\theta, \zeta \in [0, 1]``, the quantity the Fortran GPEC calls `Phi_x`.
A forcing file declares its own normalization by a tag; a coil set needs none, because the Biot–Savart pipeline produces ``\Phi_x`` directly.

| Tag | Quantity | Units | On load |
|---|---|---|---|
| `"normal_field_T"` (default) | Fourier modes of ``B\cdot\hat n`` over ``\theta \in [0, 2\pi]`` | T | weighted by the area element ``J\lvert\nabla\psi\rvert`` and projected onto every harmonic of the run; a poloidally varying weight mixes modes, so the file must cover its sidebands (a warning asks for a wider m range when an edge harmonic carries more than 10% of the flux) |
| `"sfl_flux_Wb"` | the straight-field-line flux ``R\,(B_R\,\partial Z/\partial\theta - B_Z\,\partial R/\partial\theta)`` over ``\theta \in [0, 2\pi]`` | T·m² | multiplied by ``(2\pi)^2`` |
| `"unit_flux"` | ``\Phi_x`` itself, as a run records its forcing for replay | T·m² | loaded as is |

## File formats

ASCII (`forcing_data_format = "ascii"`): an optional `# normalization: <tag>` line, comment lines starting with `#`, and one `n  m  real(amplitude)  imag(amplitude)` row per mode; all four columns are required:

```
# normalization: normal_field_T
1  6  1.0e-4  0.0
1  7  5.0e-5  2.0e-5
```

HDF5 (`forcing_data_format = "hdf5"`): datasets `n`, `m`, `amplitude_real` and `amplitude_imag`, all required, with the optional root attribute `normalization`:

```julia
using HDF5
h5open("forcing.h5", "w") do f
    f["n"] = [1, 1, 1]
    f["m"] = [5, 6, 7]
    f["amplitude_real"] = [1e-4, 2e-4, 1e-4]
    f["amplitude_imag"] = [0.0, 0.0, 0.0]
    HDF5.attrs(f)["normalization"] = "normal_field_T"
end
```

An HDF5 file may instead hold several named sources: a `source_name` dataset listing them in order and one group per source in the layout above, each with its own `normalization`.
Each becomes its own forcing source of the run, under its name; `save_forcing_sources_to_h5` writes the layout and `load_forcing_sources` reads either one.
A replay's `<stem>_forcing.h5` is such a file.

## Coils

Coil sets compute the field from coil geometry: the plasma boundary is sampled on an `mtheta_coil × nzeta_coil` grid, the Biot–Savart field of every coil set is evaluated there, projected onto the normal flux and Fourier decomposed (warning when more than 5% of the toroidal-`n` `B·n̂` lies outside `[mlow, mhigh]`, naming `delta_mlow` or `delta_mhigh` to raise).
The toroidal angle of each observation point includes the straight-field-line offset ``\nu(\psi, \theta)`` and the helicity ``\mathrm{sign}(B_T)\,\mathrm{sign}(I_p)`` of the equilibrium, without which the decomposition would be wrong.
Each `[[ForcingTerms.coil_set]]` block supplies one coil set, selected by `source`; shifts and tilts (`shiftx/y/z`, `tiltx/y/z`, `n_tilt`, …) apply to every source, which is what the [Error Fields](error_fields.md) stage sweeps.
`n_tilt` (default: the lowest n of the run) sets the toroidal shape of the in-plane shifts and tilts: 0 is a rigid shift with no tilt, 1 a rigid tilt with the radial part of a rigid shift, and n ≥ 2 an n-fold distortion.
For n ≥ 2 the shift is a radial displacement ``\delta R = \Delta x \cos n\phi + \Delta y \sin n\phi`` and the tilt a vertical one, ``\delta z = A_y \cos n\phi + A_x \sin n\phi`` on a planar coil, where ``A = R\,\theta`` is the rim displacement of the tilt (`tilt_in_meters = true` gives ``A`` directly): `tilty` and `tiltx` are the two orthogonal phases of a pure harmonic n, and ``A`` is both its amplitude and the peak displacement.
So `tiltx = [2.0]` on the hoop above is a rigid 2° tilt in an n = 1 run and a 63 mm two-fold saddle in an n = 2 run.
`shiftz` and `tiltz` stay a rigid vertical shift and a rigid clocking about the coil's centre at every n, so every n has the same six inputs.
φ is the angle about each conductor's own centre, so these are harmonics of the machine angle only for coils centred on the machine axis; for off-axis conductors such as window panes, set `rotation_center_x = rotation_center_y = 0`.
From `examples/DIIID-like_ideal_example/gpec.toml` (the first block) and the other sources:

```toml
[ForcingTerms]
machine = "d3d"
mtheta_coil = 480

# ASCII .dat file, resolved to {dat_dir}/{machine}_{name}.dat
[[ForcingTerms.coil_set]]
name = "c"
currents = [1000.0, 500.0, -500.0, -1000.0, -500.0, 500.0]

# HDF5 file; `name` selects one set of a multi-set file
[[ForcingTerms.coil_set]]
source = "file"
h5_file = "/path/to/my_coils.h5"
name = "il"
currents = [1e4, 1e4, 1e4, 1e4, 1e4, 1e4]

# Analytic PF hoop; a tilt breaks axisymmetry to give n ≠ 0 forcing
[[ForcingTerms.coil_set]]
source = "pf_hoop"
radius = 1.8
height = 0.9
currents = [5e3]
tiltx = [2.0]

# Analytic window-pane array, by two opposite [R, Z] corners ...
[[ForcingTerms.coil_set]]
source = "window_pane"
n_coils = 8
rz_corners = [[2.2, -0.6], [2.2, 0.6]]
gap_fraction = 0.15
currents = [1e3, -1e3, 1e3, -1e3, 1e3, -1e3, 1e3, -1e3]

# ... or by standoff off the plasma surface at a poloidal angle (degrees)
[[ForcingTerms.coil_set]]
source = "window_pane"
n_coils = 2
standoff = 0.25
poloidal_angle = 0.0
poloidal_length = 1.2
poloidal_tilt = 0.0
gap_fraction = 0.15
currents = [1e4, -1e4]

# Analytic helical array on a circular torus, pitch m_hel/n_hel
[[ForcingTerms.coil_set]]
source = "helical"
R0 = 1.7
a = 0.6
m_hel = 4
n_hel = 1
n_coils = 4
currents = [1e3, 1e3, 1e3, 1e3]
```

A coil HDF5 file stores one subgroup per coil set under a parent group (default `coils`): `<group>/<set>/x`, `y`, `z` as `ncoil × s × nsec` Cartesian metres, an optional `currents` dataset, and the winding multiplier as the attribute `nw`; `convert_coil_dat_to_h5` and `convert_coil_h5_to_dat` translate the ASCII format, `read_coil_h5` and `write_coil_h5` read and write it.

The field is linear in the coils, so a `CoilForcingGrid` built once per equilibrium and n evaluates coil sets one at a time, for comparing coil variants against one plasma without re-sampling the boundary:

```julia
forcing_grid = CoilForcingGrid(equil, cfg, n; psi=ffs.psilim)
spectra = [coil_forcing_modes(cs, forcing_grid, n, m_low, m_high) for cs in coil_sets]
```

Off the control surface, `coil_field_harmonic` evaluates the free-space toroidal harmonic `n` of a coil assembly at arbitrary `(R, Z)` points with adaptive toroidal sampling near conductors.

## Magnetic materials

Each `[[ForcingTerms.magnetic_material]]` block adds a set of ferritic elements, closed triangulated polyhedra read from an HDF5 geometry file (`magnetic_material/<name>/vertices`, `triangles`, `element_offsets`; see `read_magnetic_material_h5`).
Every element is saturated along the equilibrium field at its centroid, ``M = f\,\mu_0 M_s\,\hat B_0/\mu_0``, and its field is the exact field of a uniformly magnetized polyhedron: a surface charge ``M\cdot\hat n`` on each face (Guptasarma & Singh, Geophysics 64, 70 (1999)), each triangle integrated in closed form (Wilton et al., IEEE Trans. Antennas Propag. 32, 276 (1984)).
That field is sampled on the same `mtheta_coil × nzeta_coil` boundary grid as the coils.
B₀ is the [`equilibrium_field`](@ref GeneralizedPerturbedEquilibrium.PerturbedEquilibrium.equilibrium_field) of the run, so the equilibrium must carry its flux map outside the plasma (a g-file, IMAS or a direct analytic equilibrium); every vertex must lie inside a g-file's grid and outside the control surface (the private-flux region below an X-point is allowed), and no control-surface point may lie inside an element.

This is a rough, zeroth-order estimate of a ferritic source, not a magnetostatic calculation:
- Every element is assumed saturated along the equilibrium field. Nothing is solved self-consistently: there is no permeability or demagnetization, and no interaction between elements or with the coil field.
- Temperature is not modelled: the material must be below its Curie point, and `saturation_field` is μ₀M_s at the operating temperature.
- On ITER's ferritic inserts and test blanket modules, the n = 1 dominant-mode overlap agreed with a purpose-built magnetostatic code to about 20% (Amoskov et al. 2022, ITER_D_7DU2E5). Use it to judge whether a source matters, not for tolerances.

A small element close to the control surface needs a fine toroidal grid: for a few-centimetre element a few centimetres from the surface, the n = 1 spectrum can be off by 15% at the default `nzeta_coil`, and the error is not monotonic in `nzeta_coil`, so converge it against a much finer grid. A warning is given when an element is closer to the surface than the toroidal grid spacing.

```toml
[[ForcingTerms.magnetic_material]]
name = "iter_inserts"          # set to read from the geometry file
h5_file = "iter_inserts.h5"    # magnetic_material/<name>/ geometry
saturation_field = 1.7         # μ₀M_s, in tesla
fill_fraction = 1.0            # magnetic fraction of each element's volume
```

## ThinCurr surface currents

Each `[[ForcingTerms.thincurr]]` block adds the currents of a thin conductor, such as a vacuum vessel, solved by ThinCurr and saved as a plot file (`save_current` and `build_XDMF`, or `plot_td` for a transient run).
GPEC reads the mesh and the cell-centred surface current density (in A/m, uniform in each triangle) of the named `tags`, summed, and evaluates their exact field on the same `mtheta_coil × nzeta_coil` boundary grid as the coils: ``B = \frac{\mu_0}{4\pi}\sum_c K_c \times \int_c (r - r')/|r - r'|^3\,dA'``, each triangle in closed form.
`ip_sign` states the sign of the plasma current in the frame the currents were solved in (`-1` for ITER's TGCS); currents driving an equilibrium of the other sign are reversed, as every current in the machine would be, with a warning. Coil sets in the same run are not reversed: give their currents for the equilibrium's sign.
A transient file holds one group per saved step; `time` selects the nearest saved step, in the ThinCurr run's own clock, and is omitted for a static solution.
No control-surface point may lie on a triangle.

```toml
[[ForcingTerms.thincurr]]
name = "vv"                       # source identifier
h5_file = "vv_t30s/oft_xdmf.0001.h5"   # ThinCurr plot file
tags = ["J"]                      # cell-centred current fields, summed
time = 0.4                        # saved step to read [s, run clock]; omit for a static solution
ip_sign = -1                      # plasma-current sign of the frame the currents are in
```

From the API, `ForcingField(read_thincurr(path; tags, time, ip_sign))` builds the same source.

`examples/DIIID-like_ferritic_example` drives a DIII-D-like plasma with three ferritic boxes and a ThinCurr current loop, written by its `make_sources.jl`.

## Forcing sources

Each coil set, forcing file source, spectrum, magnetic material set and ThinCurr source is one forcing source, and the run records each source's contribution beside the total.
Give several `[[ForcingTerms.coil_set]]`, `[[ForcingTerms.magnetic_material]]` or `[[ForcingTerms.thincurr]]` blocks the same `group = "<label>"` to report them as one source named by the label, for example the seven region sets of the test blanket modules as `group = "tbm"`; a block without `group` is its own source, named after the set.
Groups do not span source types: a coil set and a magnetic material set with the same `group` are two sources, the second named `<label>_2`.
From the API, `ForcingField(materials; groups=[...])` and `ForcingField(currents; groups=[...])` take one label per set.

Coil sources are rebuilt from their stored geometry by a replay and displaced by ErrorFields; every other source enters both as its recorded spectrum.

## Outputs

The applied spectrum is written with the response: `PerturbedEquilibrium/ForcingModes/` (`m`, `n`, `amplitude`) and the control-surface spectra `PerturbedEquilibrium/forcing_b`, `forcing_b_root_area` and `forcing_b_area` (see [Perturbed Equilibrium](perturbed_equilibrium.md)).
Each source's root-area-weighted field and its overlap with the dominant modes go to `PerturbedEquilibrium/ForcingSources/` (`source_name`, `forcing_b_root_area` on `(mode, source)`, `dominant_forcing_overlap` on `(rank, source)`); their columns sum to the totals, and the torque response's `T_source` uses the same sources.
A forcing file is captured raw with its tag under `Input/RawInputs/ForcingTerms/`, and the coil geometry as used, after shifts and tilts, under `Input/RawInputs/Coils/`, so that `main(["gpec.h5"])` can replay the run without the original files; see the [Scripting API](api.md).

## API reference

```@autodocs
Modules = [GeneralizedPerturbedEquilibrium.ForcingTerms]
```
